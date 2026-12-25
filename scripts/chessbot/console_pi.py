"""Own sensors and motor authority for a single SSH console session."""
from collections import deque
from dataclasses import asdict, dataclass, replace
import json
import math
import sys
import threading
import time

from .console_wire import write_packet
from . import task_settings
from .drive import STOP
from .imu import Imu
from .motor import Motors

TASK_SECONDS = 120
LEASE_SECONDS = 0.65
SENSOR_RETRY_SECONDS = 2.0
CHASSIS_PERIOD = .020
MANUAL_HEARTBEAT = .250
MAX_EVENTS = 300


@dataclass(frozen=True)
class Motion:
    """Only the camera thread can create a new automatic motion."""
    pwm: tuple
    camera_deadline: float
    steering: object = None
    patrol_guard: object = None
    cruise_percent: float | None = None
    push_deadline: float | None = None
    push_forward: bool = False


@dataclass
class PushHeading:
    """Pi chassis loop only. Angles in radians, integral output in rad/s."""
    correction: float = 0.
    stamp: float | None = None
    aligning: bool = False

    KI = 1.2
    MAX_I = .16
    FULL = math.radians(3)
    ALIGN = math.radians(8)
    RESUME = math.radians(5)

    def adjust(self, target, sample, cruise):
        error = math.remainder(target.heading - sample.yaw_rad, math.tau)
        magnitude = abs(error)
        dt = 0. if self.stamp is None else sample.time - self.stamp
        if self.stamp is None or dt > 0:
            self.stamp = sample.time
        self.aligning = magnitude > (self.RESUME if self.aligning else self.ALIGN)
        if self.aligning:
            self.correction = 0.
            # Use the normal turn mapping, never normalize a spin to cruise PWM.
            return replace(target, forward=0., lateral=0., kp=4.1, limit=min(.95, target.limit)), None
        blend = min(1., max(0., (magnitude-self.FULL)/(self.ALIGN-self.FULL)))
        kp = target.kp * (1. + .3*blend)
        raw = kp*error + target.bias - target.kd*sample.gyro_z_rad_s + self.correction
        if 0. < dt <= .10 and (abs(raw) < target.limit or raw*error < 0.):
            self.correction = max(-self.MAX_I, min(self.MAX_I, self.correction + self.KI*error*dt))
        return replace(target, kp=kp, bias=target.bias+self.correction), cruise*(1.-.45*blend)


class MotorEvents:
    """No control lock or I/O on the motor callback path."""

    def __init__(self):
        self.buffer = deque(maxlen=MAX_EVENTS)
        self.lock = threading.Lock()
        self.dropped = 0

    def append(self, event):
        with self.lock:
            if len(self.buffer) == MAX_EVENTS:
                self.dropped += 1
            self.buffer.append(event)

    def drain(self):
        with self.lock:
            items = list(self.buffer)
            self.buffer.clear()
            if self.dropped:
                items.insert(0, dict(event="motor_log_gap", dropped=self.dropped))
                self.dropped = 0
            return items


class TaskClock:
    """Map Pi monotonic seconds to active task seconds for policy and watchdog."""

    def __init__(self, now):
        self.segment = (now, 0., False)

    @property
    def paused(self):
        return self.segment[2]

    @property
    def active_since(self):
        return self.segment[0]

    def elapsed(self, now):
        at, elapsed, paused = self.segment
        return elapsed if paused else elapsed + max(0., now - at)

    def set_paused(self, now, paused):
        if self.paused != paused:
            self.segment = (now, self.elapsed(now), paused)

    def accepts(self, stamp):
        at, _, paused = self.segment
        return not paused and stamp >= at


class Controls:
    def __init__(self, motors, imu, camera, settings, drive=None, motor_events=None):
        self.motors, self.imu, self.camera, self.settings = motors, imu, camera, settings
        self.motor_events = motor_events or MotorEvents()
        self.motion = None
        self.last_pwm = STOP
        self.push_heading = PushHeading()
        self.manual_until = 0.
        self.web_seq = None
        self.chassis_error = None
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.mode, self.team, self.keys = "idle", "red", ""
        self.generation, self.timeline, self.state = 0, None, None
        self.elapsed, self.lease = 0., 0.
        self.notice = ""
        self.ack = 0
        self.manual_trims = None
        self.settings_path = drive.profile_path.with_name("chessbot_task_settings.json") if drive else None
        self.opening = task_settings.load(self.settings_path) if drive else task_settings.DEFAULTS.copy()
        self.drive = drive
        self.orbit_reading = None
        self.cal_result = None
        self.task_events = []
        self.task_snapshot = None
        self.sensor_retry_since = None

    def task_event(self, event, now, **details):
        self.task_events.append(dict(event=event, task_id=self.generation, pi_monotonic_s=now,
                                     elapsed_s=self.task_elapsed(now), **details))

    def apply_motor_output(self, pwm, *, source=None, deadline=math.inf):
        now = time.monotonic()
        until = min(deadline, self.lease)
        active = not self.closed.is_set() and source == self.mode
        task_allowed = (source == "task" and self.timeline is not None
                        and not self.timeline.paused and self.sensor_retry_since is None)
        if task_allowed:
            until = min(until, now + TASK_SECONDS - self.task_elapsed(now))
        manual_allowed = source == "manual" and bool(self.keys)
        if manual_allowed:
            until = min(until, self.manual_until)
        if not (active and (task_allowed or manual_allowed) and now < until and any(pwm)):
            pwm = STOP
            self.motion = None
        if pwm != self.last_pwm:
            self.motor_events.append(dict(event="motor_target", pi_monotonic_s=now,
                                          source=source or "stop", mode=self.mode, pwm=pwm,
                                          web_seq=self.web_seq, generation=self.generation))
        if pwm == STOP:
            if source != "task" or not task_allowed:
                self.push_heading = PushHeading()
            else:
                self.push_heading.stamp = None  # freeze during observation
            self.motors.apply(STOP)
        else:
            if self.motors.apply(pwm, deadline=until) == STOP:
                # The deadline passed while a bus transaction was in progress.
                self.motion, pwm = None, STOP
        self.last_pwm = pwm
        return pwm

    def _task_drive(self, sample):
        motion = self.motion
        pwm = motion.pwm
        if motion.steering is not None:
            from .console_flow import steering_velocity
            request, cruise = motion.steering, motion.cruise_percent
            if motion.push_forward:
                target, factor = request
                target, cruise = self.push_heading.adjust(target, sample, cruise)
                request = (target, factor)
            pwm = self.drive.command(steering_velocity(request, sample), cruise_percent=cruise)
        deadline = min(motion.camera_deadline, sample.time + self.settings["max_imu_age_s"])
        if motion.push_deadline is not None:
            deadline = min(deadline, motion.push_deadline)
        if motion.patrol_guard is not None:
            guard = motion.patrol_guard
            deadline = min(deadline, guard.deadline)
            now = time.monotonic()
            near = guard.near_mm(now)
            if near is not None or now >= deadline:
                self.motor_events.append(dict(event="patrol_stop", pi_monotonic_s=now, sonar_mm=near,
                                              reason="near_obstacle" if near is not None else "deadline"))
                pwm = STOP
        return self.apply_motor_output(pwm, source="task", deadline=deadline)

    def chassis_tick(self):
        with self.lock:
            now = time.monotonic()
            self.expire(now)
            if self.closed.is_set():
                return
            self.motors.check_health()
            manual = self.mode == "manual" and self.keys
            if not manual and self.motion is None:
                return
            image, sample = self.camera.latest(), self.imu.latest(after=now)
            age = self.sensor_age(now, image, sample)
            if not self.sensor_fresh(age):
                if manual:
                    self.idle(now, "Sensor data expired")
                else:
                    self.retry_sensors(now, age, "chassis")
                return
            if manual:
                self._manual_drive(image, sample)
            elif now >= self.motion.camera_deadline:
                self.apply_motor_output(STOP)
                self.motor_events.append(dict(event="decision_expired", pi_monotonic_s=now))
            else:
                self._task_drive(sample)
            if self.task_snapshot is not None:
                self.task_snapshot["pwm"] = self.last_pwm

    def _manual_drive(self, image, sample):
        pwm = self.drive.command(manual_velocity(self.keys, self.opening), trims=self.manual_trims,
                                 spin_percent=self.opening["spin_percent"])
        self.apply_motor_output(pwm, source="manual",
                                deadline=min(image.time + self.settings["max_camera_age_s"],
                                             sample.time + self.settings["max_imu_age_s"]))

    def run_chassis(self):
        wake = time.monotonic()
        try:
            while not self.closed.is_set():
                self.chassis_tick()
                wake += CHASSIS_PERIOD
                now = time.monotonic()
                if wake < now:
                    wake = now + CHASSIS_PERIOD
                self.closed.wait(wake - now)
        except Exception as error:
            self.close(error)

    def idle(self, now, reason=""):
        try:
            self.apply_motor_output(STOP)
        finally:
            if self.timeline is not None:
                self.timeline.set_paused(now, True)
                self.elapsed = self.task_elapsed(now)
                self.task_event("end", now, state=self.state, reason=reason or "Stopped")
            self.timeline, self.state, self.keys = None, None, ""
            self.manual_trims = None
            self.orbit_reading = None
            self.mode = "idle"
            self.manual_until = 0.
            self.generation += 1
            self.notice = reason
            self.task_snapshot = None
            self.sensor_retry_since = None
            self.web_seq = None

    def close(self, error=None):
        with self.lock:
            if self.chassis_error is None and error is not None:
                self.chassis_error = error
            if not self.closed.is_set():
                self.closed.set()
                try:
                    self.idle(time.monotonic(), str(error) if error else "Connection closed")
                except Exception as stop_error:
                    self.chassis_error = self.chassis_error or stop_error

    def sensor_age(self, now, image, sample):
        return dict(camera_age_s=None if image is None else max(0., now - image.time),
                    imu_age_s=None if sample is None else max(0., now - sample.time))

    def sensor_fresh(self, age):
        return all(age[key + "_age_s"] is not None and age[key + "_age_s"] <= self.settings["max_" + key + "_age_s"]
                   for key in ("camera", "imu"))

    def retry_sensors(self, now, age, stage):
        self.apply_motor_output(STOP)
        if self.task_snapshot is not None:
            self.task_snapshot["pwm"] = STOP
        if self.sensor_retry_since is None:
            self.sensor_retry_since = now
            self.notice = "Sensor delay · stopped, retrying"
        self.task_event("sensor_retry", now, state=self.state, stage=stage, **age)

    def ready(self, now):
        return self.sensor_fresh(self.sensor_age(now, self.camera.latest(), self.imu.latest(after=now)))

    def task_elapsed(self, now):
        return min(TASK_SECONDS, self.timeline.elapsed(now)) if self.timeline is not None else self.elapsed

    def pause_task(self, order, stamp, now):
        self.expire(now)
        if self.timeline is None:
            return
        if order != "pause" and (type(stamp) not in (float, int) or not 0 <= now - stamp < LEASE_SECONDS):
            self.notice = "Waiting for a fresh connection"
            return
        if order == "resume" and not self.ready(now):
            self.notice = "Waiting for camera and IMU"
            return
        paused = order == "pause"
        changed = self.timeline.paused != paused
        if paused:
            self.sensor_retry_since = None
            self.apply_motor_output(STOP)
            if self.task_snapshot is not None:
                self.task_snapshot["pwm"] = STOP
        self.timeline.set_paused(now, paused)
        if changed:
            self.task_event(order, now, state=self.state)
        self.notice = ""

    def tick_task(self, task, token, image, rgb, last_tick):
        # Only the vision thread mutates task. Never block Stop behind inference.
        with self.lock:
            at = time.monotonic()
            self.expire(at)
            timeline = self.timeline
            if self.generation != token or timeline is None or not timeline.accepts(image.time):
                return None
            sample = self.imu.latest(after=max(last_tick, timeline.active_since))
            if sample is not None and sample.time < timeline.active_since:
                return None
            age = self.sensor_age(at, image, sample)
            if not self.sensor_fresh(age):
                self.retry_sensors(at, age, "before_policy")
                task.hold_motion(at)
                return None
            if self.sensor_retry_since is not None:
                if min(image.time, sample.time) < self.sensor_retry_since:
                    return None
                # The chassis loop can discover the gap between policy ticks.
                # Discard any pre-gap steering and samples before resuming Push.
                if (self.task_snapshot or {}).get("push_observation"):
                    task.hold_motion(at)
            segment = timeline.segment
        velocity, phase, reports, recovery_events, detail = task.tick(at, image, sample, rgb)
        with self.lock:
            finished = time.monotonic()
            self.expire(finished)
            if (self.closed.is_set() or self.generation != token or self.timeline is not timeline
                    or timeline.segment is not segment or not timeline.accepts(image.time)
                    or (self.sensor_retry_since is not None
                        and min(image.time, sample.time) < self.sensor_retry_since)):
                task.hold_motion(finished, discard_command=True)
                return None
            for report in reports:
                self.task_event("exception", finished, report=asdict(report))
            for recovery_event in recovery_events:
                self.task_event("recovery", finished, decision=recovery_event)
            age = self.sensor_age(finished, image, sample)
            if not self.sensor_fresh(age):
                self.retry_sensors(finished, age, "after_policy")
                task.hold_motion(finished, discard_command=True)
                return finished, sample.time, reports
            if self.sensor_retry_since is not None:
                self.task_event("sensor_recovered", finished, state=phase,
                                retry_s=finished - self.sensor_retry_since, **age)
                self.sensor_retry_since = None
                self.notice = ""
                self.task_event("resume", finished, state=phase, reason="sensor_recovered")
            cruise = detail.get("cruise_percent")
            boost = detail.get("full_power") and cruise is None
            pwm = self.drive.command(velocity, full_power=bool(boost), cruise_percent=cruise)
            steering = getattr(task, "steering", None)
            if not isinstance(steering, tuple) or not any(pwm) or boost:
                steering = None
            guard = task.patrol_guard if phase == "PATROL_FORWARD" else None
            # Expire the previous motion on the motor clock, even if the camera
            # is busy. Only a fresh post-observation decision can restart it.
            view = detail.get("push_observation")
            push_deadline = None
            if isinstance(view, dict) and "next_s" in view:
                push_deadline = at + view["next_s"] - timeline.elapsed(at)
                previous = (self.task_snapshot or {}).get("push_observation") or {}
                if view.get("result") and previous.get("result") != view["result"]:
                    self.task_event("push_observation", finished, state=phase, **view["result"])
            pushing = (phase in ("PUSH_TOWARD_GOAL", "PUSH_INTO_GOAL")
                       and not detail.get("recovery"))
            forward = bool(pushing and steering and cruise is not None and steering[0].forward > 0.)
            if not forward and not (pushing and view and view.get("observing")):
                self.push_heading = PushHeading()
            self.motion = Motion(pwm, image.time + self.settings["max_camera_age_s"], steering, guard,
                                 cruise, push_deadline, forward)
            latest = self.imu.latest(after=finished) if steering else sample
            if latest is None or latest.time < sample.time:
                latest = sample
            pwm = self._task_drive(latest)
            if phase == "ORBIT_BEHIND_PIECE" and not any(pwm):
                task.policy.orbit_yaw.samples.clear()
            self.task_snapshot = dict(detail, pwm=pwm, camera_sequence=image.sequence)
            if forward:
                self.task_snapshot.update(push_i_rad_s=self.push_heading.correction,
                                          push_aligning=self.push_heading.aligning,
                                          peak_pwm=max(map(abs, pwm)))
            if phase != self.state:
                self.task_event("state", finished, previous=self.state, state=phase,
                                detail=self.task_snapshot.copy())
            self.state = phase
            return finished, sample.time, reports

    def calibrate(self, order, command, now):
        try:
            can_save = not self.keys and ((order == "cal_save" and self.mode == "manual")
                                          or (order == "settings_save" and self.mode == "orbit"))
            if (self.mode != "idle" and not can_save) or self.drive is None:
                raise ValueError("Stop the robot before calibrating")
            stamp = command.get("stamp", 0)
            if type(stamp) not in (float, int) or not 0 <= now - stamp < LEASE_SECONDS:
                raise ValueError("Waiting for a fresh connection")
            params = command.get("calibration")
            if not isinstance(params, dict):
                raise ValueError("Missing calibration")
            if order == "settings_save":
                if self.opening != params["base"] or task_settings.load(self.settings_path) != params["base"]:
                    raise ValueError("Settings changed. Reload saved values.")
                self.opening = task_settings.save(self.settings_path, params["values"])
                message = "Saved on the Pi"
            elif order == "cal_save":
                self.drive.save_trims(params["trims"], params["base"])
                message = "Saved on the Pi"
            else:
                raise ValueError("Use Take over and hold a direction key to test calibration")
            ok = True
        except (KeyError, TypeError, ValueError, OSError) as error:
            ok, message = False, str(error)
        params = command.get("calibration")
        request = params.get("request") if isinstance(params, dict) else None
        self.cal_result = dict(request=request, ok=ok, message=message)

    def command(self, command):
        with self.lock:
            now = time.monotonic()
            if self.closed.is_set():
                return
            order = command.get("command")
            if order in ("stop", "quit"):
                self.idle(now)
                if order == "quit":
                    self.closed.set()
            elif order in ("cal_save", "cal_trial", "settings_save"):
                self.calibrate(order, command, now)
            elif order in ("pause", "resume") and self.mode == "task":
                self.pause_task(order, command.get("stamp", 0), now)
            elif order in ("pause", "manual_off"):
                self.idle(now)
            elif self.mode == "orbit" and order != "ping":
                pass
            elif order == "ping":
                self.expire(now)
                stamp = command.get("stamp", 0)
                fresh = type(stamp) in (float, int) and 0 <= now - stamp < LEASE_SECONDS
                if fresh:
                    self.lease = stamp + LEASE_SECONDS
                if self.mode == "manual":
                    raw = command.get("keys", "")
                    keys = "".join(k for k in "wasdkl" if fresh and isinstance(raw, str) and k in raw)
                    self.web_seq = command.get("web_seq")
                    if keys != self.keys:
                        self.motor_events.append(dict(event="manual_input", pi_monotonic_s=now,
                                                      web_seq=self.web_seq, keys=keys, fresh=fresh))
                    changed = keys != self.keys
                    self.keys = keys
                    if not keys:
                        self.manual_until = 0.
                        self.manual_trims = None
                        self.apply_motor_output(STOP)
                    else:
                        self.manual_until = now + MANUAL_HEARTBEAT
                        trims = command.get("trims")
                        try:
                            self.manual_trims = self.drive.checked_trims(trims) if trims is not None else None
                        except ValueError:
                            self.idle(now, "Invalid wheel calibration")
                            return
                        if changed and self.drive is not None:
                            image, sample = self.camera.latest(), self.imu.latest(after=now)
                            if self.sensor_fresh(self.sensor_age(now, image, sample)):
                                self._manual_drive(image, sample)
                            else:
                                self.idle(now, "Sensor data expired")
            elif order in ("start", "manual_on", "switch", "reset", "orbit_lock"):
                if order == "manual_on":
                    # A failed takeover must not leave the old automatic motion active.
                    self.idle(now)
                stamp = command.get("stamp", 0)
                if not (type(stamp) in (float, int) and 0 <= now - stamp < LEASE_SECONDS):
                    self.notice = "Waiting for a fresh connection"
                elif order == "orbit_lock" and self.mode == "idle" and self.ready(now):
                    self.idle(now)
                    self.mode, self.lease = "orbit", stamp + LEASE_SECONDS
                elif order == "switch" and self.mode == "idle":
                    self.team = "blue" if self.team == "red" else "red"
                    self.notice = ""
                elif order == "reset" and self.mode != "task":
                    self.apply_motor_output(STOP)
                    self.keys = ""
                    self.notice = "" if self.imu.zero_heading() else "IMU warming up"
                elif order in ("switch", "reset") and self.mode == "task":
                    self.notice = "Stop the task before switching or resetting"
                elif order == "start" and self.mode == "idle":
                    if self.ready(now) and self.imu.zero_heading():
                        self.mode, self.timeline, self.state = "task", TaskClock(now), "START_TASK"
                        self.generation += 1
                        self.elapsed, self.lease, self.notice = 0., stamp + LEASE_SECONDS, ""
                        self.task_snapshot = None
                        self.task_event("start", now, state=self.state, team=self.team,
                                        command_id=command.get("id"), settings=self.opening.copy(),
                                        calibration=dict(pwm=self.drive.fast_pwm, trims=self.drive.trims)
                                        if self.drive else None)
                    else:
                        self.notice = "Camera or IMU warming up"
                elif order == "manual_on":
                    if self.ready(now):
                        self.mode, self.lease = "manual", stamp + LEASE_SECONDS
                    else:
                        self.notice = "Waiting for camera and IMU"
            if order != "ping":
                self.ack = command.get("id", self.ack)

    def expire(self, now):
        if self.mode != "idle" and now >= self.lease:
            self.idle(now, "Connection expired")
        elif self.mode == "manual" and self.keys and now >= self.manual_until:
            self.idle(now, "Manual input expired")
        elif self.timeline is not None and self.task_elapsed(now) >= TASK_SECONDS:
            self.idle(now, "120 s complete")
        elif self.sensor_retry_since is not None and now - self.sensor_retry_since >= SENSOR_RETRY_SECONDS:
            self.idle(now, "Sensor retry timed out")


class Telemetry:
    def __init__(self, output, controls):
        self.output, self.controls = output, controls
        self.condition = threading.Condition()
        self.next_packet = None
        self.finishing = False

    def publish(self, meta, image):
        with self.condition:
            # Live images may be replaced by a newer frame. Task events are carried forward.
            if self.next_packet is not None and (queued := self.next_packet[0].get("task_events")):
                meta["task_events"] = queued + meta.get("task_events", [])
            if self.next_packet is not None and (queued := self.next_packet[0].get("motor_events")):
                events = queued + meta.get("motor_events", [])
                if len(events) > MAX_EVENTS:
                    dropped = sum(event.get("dropped", 1) for event in events[:-MAX_EVENTS])
                    events = [dict(event="motor_log_gap", dropped=dropped)] + events[-MAX_EVENTS:]
                meta["motor_events"] = events
            self.next_packet = meta, image
            self.condition.notify()

    def finish(self):
        with self.condition:
            self.finishing = True
            self.condition.notify()

    def send(self):
        import cv2

        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.next_packet is not None
                                            or self.finishing, .15)
                    packet, self.next_packet = self.next_packet, None
                    if packet is None and self.finishing:
                        break
                if packet is None:
                    continue
                meta, image = packet
                jpeg = b""
                if image is not None:
                    if image.jpeg is not None:
                        jpeg = memoryview(image.jpeg)
                    else:
                        ok, encoded = cv2.imencode(".jpg", image.bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ok:
                            jpeg = memoryview(encoded)
                # Diagnostic evidence is heterogeneous. Keep it JSON-safe without letting a
                # diagnostic value stop the camera stream or the control connection.
                for key in ("task_events", "task_snapshot"):
                    if meta.get(key):
                        meta[key] = json.loads(json.dumps(meta[key], default=str),
                                               parse_constant=lambda _: None)
                write_packet(self.output, meta, jpeg)
        except (OSError, ValueError, cv2.error):
            self.controls.close()


def read_commands(stream, controls):
    try:
        while not controls.closed.is_set():
            line = stream.readline(8192)
            if not line or not line.endswith(b"\n"):
                break
            try:
                command = json.loads(line)
            except ValueError:
                continue
            if isinstance(command, dict):
                controls.command(command)
    except Exception as error:
        controls.close(error)
    finally:
        controls.close()


def manual_velocity(keys, settings=None):
    settings = settings or task_settings.DEFAULTS
    axes = [int(pos in keys) - int(neg in keys)
            for pos, neg in (("w", "s"), ("a", "d"), ("k", "l"))]
    forward, left, turn = axes
    return (forward * settings["manual_forward" if forward > 0 else "manual_reverse"],
            left * settings["manual_left" if left > 0 else "manual_right"],
            turn * settings["manual_turn"])


def window_rate(times, now):
    while times and times[0] <= now - 1:
        times.popleft()
    return len(times)


def serve(stack, settings, profile, drive):
    import cv2
    from .camera import Camera
    from .console_flow import FlowTask, sensor_vision
    from .live_orbit import LiveOrbit
    from .ultrasonic import Ultrasonic

    # Keep the transport's stdout binary even when a device/library prints.
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    camera = Camera(settings["camera_device"], settings["camera_fps_requested"], preserve_mjpeg=True)
    imu = Imu(settings["imu_device"], settings["imu_baud"], settings["R_body_imu"])
    vision = sensor_vision(profile)
    camera.start()
    stack.callback(camera.close)
    first = camera.latest(timeout=settings["startup_timeout_s"])
    if first is None:
        raise RuntimeError("No camera frame available during vision warmup")
    vision.inspect(cv2.cvtColor(first.bgr, cv2.COLOR_BGR2RGB), "A", wide_detection=True)
    vision.reset()
    imu.start()
    stack.callback(imu.close)
    motor_events = MotorEvents()
    motors = stack.enter_context(Motors(settings["motor_command_timeout_s"], on_write=motor_events.append))
    sonar = Ultrasonic(motors.bus, motors.lock)
    sonar.start()
    stack.callback(sonar.close)
    controls = Controls(motors, imu, camera, settings, drive, motor_events)
    chassis = threading.Thread(target=controls.run_chassis, name="chassis", daemon=True)
    chassis.start()
    telemetry = Telemetry(output, controls)
    sender = threading.Thread(target=telemetry.send, name="ssh-telemetry", daemon=True)
    sender.start()
    threading.Thread(target=read_commands, args=(sys.stdin.buffer, controls),
                     name="ssh-commands", daemon=True).start()
    task = None
    last_impact = None
    generation = -1
    sequence = last_video = -1
    last_tick, sent = -math.inf, -math.inf
    video_previous = None
    camera_fps = 0.
    processed = deque()
    try:
        while not controls.closed.is_set():
            image = camera.latest(after=sequence, timeout=.02)
            now = time.monotonic()
            with controls.lock:
                controls.expire(now)
                mode, token, team, timeline = controls.mode, controls.generation, controls.team, controls.timeline
                if mode == "orbit" and not controls.ready(now):
                    controls.apply_motor_output(STOP)
                    controls.orbit_reading = {"searching": True, "stale": True}
                    image = None
                elif mode == "task" and not timeline.paused and not controls.ready(now):
                    if controls.sensor_retry_since is None:
                        age = controls.sensor_age(now, camera.latest(), imu.latest(after=now))
                        if not controls.sensor_fresh(age):
                            controls.retry_sensors(now, age, "waiting_for_data")
                            if task is not None and token == generation:
                                task.hold_motion(now)
                elif mode == "manual" and not controls.ready(now):
                    controls.idle(now, "Sensor data expired")
                    mode, token = controls.mode, controls.generation
            if token != generation:
                if task is not None:
                    task.monitor.close()
                task = None
                generation, last_tick = token, timeline.active_since if mode == "task" else now
                if mode == "orbit":
                    tracker = LiveOrbit()
                    vision.reset()
                    vision.detector_confidence = controls.opening["detector_confidence"]
                if mode == "task":
                    vision.reset()
                    last_impact = None
                    vision.detector_confidence = controls.opening["detector_confidence"]
                    task = FlowTask(team, profile, timeline, vision, travel_seconds=drive.travel_seconds,
                                    opening=controls.opening, sonar=sonar)
            if image is not None:
                if video_previous is not None and image.time > video_previous.time:
                    rate = (image.sequence - video_previous.sequence) / (image.time - video_previous.time)
                    camera_fps = .8 * camera_fps + .2 * rate if camera_fps else rate
                video_previous = image
                sequence = image.sequence
                if mode == "orbit":
                    sample = imu.latest(after=now)
                    reading = tracker.observe(vision, image, "A" if team == "red" else "B", sample.yaw_rad) if sample else None
                    at = time.monotonic()
                    with controls.lock:
                        controls.expire(at)
                        if controls.generation == token:
                            if reading is None:
                                controls.idle(at, "目标未检出或跟踪不可靠，请重新锁定")
                            elif at-image.time > settings["max_camera_age_s"] or at-sample.time > settings["max_imu_age_s"]:
                                controls.orbit_reading = {"searching": True, "stale": True}
                            else:
                                controls.orbit_reading = reading
                if mode == "task" and task is not None and timeline.accepts(image.time):
                    rgb = vision.prepare_frame(image.bgr)
                    tick = controls.tick_task(task, token, image, rgb, last_tick)
                    if tick is not None:
                        finished, last_tick, reports = tick
                        last_impact = task.policy.last_impact
                        processed.append(finished)
                        for report in reports:
                            print(report, file=sys.stderr, flush=True)
            now = time.monotonic()
            if now - sent >= .16:
                recent = imu.latest(after=now - 2.)
                peak = max((max(0., -x) for _, x in recent.acceleration), default=None) if recent else None
                latest = video_previous if mode == "orbit" else camera.latest()
                _, heading, imu_fps, _ = imu.heading.snapshot()
                ultrasonic_available, ultrasonic_mm = sonar.observation(now)
                with controls.lock:
                    elapsed = controls.task_elapsed(now)
                    calibration = dict(pwm=drive.fast_pwm, trims=drive.trims, result=controls.cal_result)
                    meta = dict(orbit_lock=controls.generation if controls.mode=="orbit" else None,
                                orbit=task.policy.orbit_reading if task and controls.mode=="task" else controls.orbit_reading,
                                turn_deg_s=math.degrees(recent.gyro_z_rad_s) if recent else None,
                                decel_peak=peak, last_impact=last_impact, opening=controls.opening, calibration=calibration, stamp=now, mode=controls.mode, state=controls.state,
                                team=controls.team, elapsed=elapsed, notice=controls.notice,
                                paused=controls.timeline is not None and controls.timeline.paused,
                                ack=controls.ack, camera_fps=camera_fps,
                                processing_fps=window_rate(processed, now),
                                ready=controls.ready(now),
                                yaw_rad=heading[0] if heading else None,
                                heading_time=heading[1] if heading else None,
                                heading_fps=imu_fps, ultrasonic_mm=ultrasonic_mm,
                                ultrasonic_available=ultrasonic_available,
                                task_id=controls.generation if controls.timeline is not None else None,
                                task_snapshot=controls.task_snapshot.copy() if controls.task_snapshot else None,
                                motor_events=motor_events.drain(),
                                task_events=controls.task_events)
                    controls.task_events = []
                if latest is not None and latest.sequence != last_video:
                    meta.update(sequence=latest.sequence, camera_time=latest.time)
                    last_video = latest.sequence
                else:
                    latest = None
                telemetry.publish(meta, latest)
                sent = now
    finally:
        controls.close()
        chassis.join(timeout=.5)
        # Close shared I²C users in order, before flushing the final wheel events.
        try:
            sonar.close()
            motors.close()
        except Exception as error:
            controls.close(error)
        with controls.lock:
            events, controls.task_events = controls.task_events, []
        writes = motor_events.drain()
        if events or writes:
            telemetry.publish(dict(task_events=events, motor_events=writes), None)
        telemetry.finish()
        sender.join(timeout=.35)
        if task is not None:
            task.monitor.close()
    if controls.chassis_error is not None:
        raise controls.chassis_error
    return 0
