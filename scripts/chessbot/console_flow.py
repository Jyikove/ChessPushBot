"""Adapt the simulation's FlowPolicy to measured Pi sensors and calibrated wheel commands."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import ncnn

SIM = Path(__file__).resolve().parents[2] / "sim"
sys.path[:0] = [str(SIM), str(SIM / "runtime")]
from core import WHEEL, validate_action
from duelbot.execution.drive import motor_action
from duelbot.planning.flow_policy import Policy
from duelbot.planning import patrol
from duelbot.planning.diagnostics import HOME_PUSH_PHASES
from duelbot.perception.home_zone import HomeZoneVision
from shape_runtime import postprocess
from .task_settings import DEFAULTS
from .yolo import suppress_top_fragments

FIELD_MODEL = SIM / "resources/field"
CRUISE_PHASES = HOME_PUSH_PHASES | {"approach_target"}


class Graph:
    def __init__(self, stem, threads, fp16):
        self.net = ncnn.Net()
        opt = self.net.opt
        opt.num_threads = threads
        opt.use_vulkan_compute = False
        opt.use_fp16_storage = opt.use_fp16_arithmetic = opt.use_fp16_packed = fp16
        if self.net.load_param(str(stem) + ".ncnn.param") != 0:
            raise ValueError(f"Cannot load {stem}.ncnn.param")
        if self.net.load_model(str(stem) + ".ncnn.bin") != 0:
            raise ValueError(f"Cannot load {stem}.ncnn.bin")

    def run(self, image, indices):
        with self.net.create_extractor() as ex:
            if ex.input("in0", image) != 0:
                raise ValueError("NCNN input failed")
            results = []
            for index in indices:
                code, tensor = ex.extract(f"out{index}")
                if code != 0:
                    raise ValueError(f"NCNN output {index} failed")
                results.append(np.array(tensor, dtype=np.float32, copy=True))
            return results


class RobotVision(HomeZoneVision):
    def __init__(self, camera, model):
        super().__init__(camera, model)
        self.detector_confidence = DEFAULTS["detector_confidence"]
        self.detector_settings = json.loads((SIM.parent / "scripts/config/policy.json").read_text())

    def _piece_boxes(self, raw, transform, wide_detection, *, confidence=None):
        settings = self.detector_settings
        # The physical camera frequently produces separate boxes for lettering and the rim.
        boxes = postprocess(raw, transform, conf=self.detector_confidence if confidence is None else confidence, iou=.28)
        return suppress_top_fragments(boxes, **settings["detector_top_fragment_filter"])


class CameraVision(RobotVision):
    """Run image-only work before sampling the IMU for steering."""
    prepared_rgb = None
    prediction = None

    def prepare_frame(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.prediction = super()._predict(rgb)
        self.prepared_rgb = rgb
        return rgb

    def _predict(self, image):
        if image is self.prepared_rgb:
            return self.prediction
        return super()._predict(image)


def sensor_vision(camera_profile):
    return CameraVision(camera_profile, FIELD_MODEL)


def body_velocity(action):
    """Undo the simulation wheel mixer in FL, FR, RL, RR order (forward, left, CCW)."""
    wheels = np.asarray(validate_action(action), dtype=float)
    effort = np.sign(wheels) * np.maximum(np.abs(wheels) - 18., 0.)
    forward, left, tangent = (effort @ WHEEL / 4.) * (.32 / 237.)
    return forward, left, tangent / .11


def steering_velocity(request, sample):
    target, factor = request
    turn = target.turn(sample.yaw_rad, sample.gyro_z_rad_s)
    action = motor_action((target.forward, target.lateral), turn)
    return tuple(component * factor for component in body_velocity(action))


@dataclass(frozen=True)
class PatrolGuard:
    """A patrol leg may end between two visual decisions. Pi monotonic seconds."""
    deadline: float
    sonar: object

    def near_mm(self, now):
        if self.sonar is None:
            return None
        available, mm = self.sonar.observation(now)
        distance = patrol.sonar_distance(dict(ultrasonic_available=available, ultrasonic_mm=mm))
        if distance is not None and distance <= patrol.SONAR_STOP_M:
            return mm
        return None


class FlowTask:
    def __init__(self, team, camera_profile, timeline, vision=None, clock=time.monotonic, *, travel_seconds=None, opening=None, sonar=None):
        self.timeline = timeline
        self.sonar = sonar
        self.elapsed = 0.
        self.policy = Policy(dict(side="A" if team == "red" else "B", camera=camera_profile,
                                  opening=opening, solo_collection=True, home_zone_model=FIELD_MODEL, vision=vision, travel_seconds=travel_seconds,
                                  sim_vehicle_deadlock=True, deadlock_escape_experiment=True,
                                  ultrasonic_push_finish=sonar is not None))
        self.monitor = self.policy.start_exception_monitor(lambda: timeline.elapsed(clock()), handle_exceptions=True)
        self.monitor.simulated = False
        self.monitor.__enter__()

    def hold_motion(self, now, *, discard_command=False):
        policy = self.policy
        diagnostics = policy.diagnostics
        if discard_command and diagnostics.command_history:
            diagnostics.command_history.pop()
        diagnostics.record_command(self.timeline.elapsed(now), [0]*4)
        policy._remember_command({"motor_pwm": [0]*4})
        if policy.push_view is not None:
            policy.push_view.invalidate()
        policy.last_motion = False
        policy.still_reference = None

    def tick(self, now, image, sample, rgb=None):
        elapsed = self.timeline.elapsed(now)
        if getattr(self, "_segment", None) != self.timeline.active_since:
            self.policy.orbit_yaw.samples.clear()
            if hasattr(self, "_segment") and self.policy.push_view is not None:
                self.policy.push_view.invalidate()
                self.policy._remember_command({"motor_pwm": [0]*4})
            self._segment = self.timeline.active_since
        interval = elapsed - self.elapsed
        self.elapsed = elapsed
        observation = dict(time_s=elapsed, dt_s=max(.001, interval), reset_id=0,
                           rgb=rgb if rgb is not None else cv2.cvtColor(image.bgr, cv2.COLOR_BGR2RGB),
                           image_time_s=self.timeline.elapsed(image.time), yaw_from_start_rad=sample.yaw_rad,
                           gyro_z_rad_s=sample.gyro_z_rad_s,
                           accel_x_m_s2=[x for t, x in sample.acceleration if t >= self.timeline.active_since])
        if self.policy.phase == "orbit_behind_piece":
            observation["yaw_samples"] = [(self.timeline.elapsed(t), angle)
                                          for t, angle in getattr(sample, "headings", ())
                                          if t >= self.timeline.active_since]
        if self.sonar is not None:
            available, distance = self.sonar.observation(now)
            observation.update(ultrasonic_available=available, ultrasonic_mm=distance)
        action = self.policy.act(observation)
        reports, recovery_events = self.policy.drain_exception_tick()
        phase = self.policy.phase
        factor = self.policy.opening["task_speed_percent"] / 100.
        velocity = tuple(component * factor for component in body_velocity(action))
        recovery = self.policy.recovery.active
        boost = any(velocity) and self.policy.stall_full_power(elapsed)
        cruise_percent = None
        if phase in CRUISE_PHASES and recovery is None and not boost and velocity[0] > 1e-9:
            cruise_percent = self.policy.opening["task_speed_percent"]
        self.steering = None
        request = self.policy.steering_request
        if (isinstance(request, tuple) and request[0] is action and any(velocity)
                and not boost and recovery is None):
            self.steering = (request[1], factor)
        disk = self.policy.lock
        target = None if disk is None else dict(
            pixel=[float(x) for x in disk.pixel], forward_m=float(disk.forward),
            left_m=float(disk.lateral))
        detail = dict(target=target,
                      recovery=recovery.phase if recovery is not None else None,
                      full_power=boost or cruise_percent == 100, cruise_percent=cruise_percent)
        self.patrol_guard = None
        if phase in ("turn_to_patrol", "patrol_forward"):
            target_yaw = self.policy.patrol.heading
            detail["patrol"] = dict(heading_deg=None if target_yaw is None else math.degrees(target_yaw),
                                    sonar_mm=observation.get("ultrasonic_mm"))
            if phase == "patrol_forward" and recovery is None and velocity[0] > 0.:
                remaining = max(0., patrol.LEG_S - (elapsed - self.policy.since))
                self.patrol_guard = PatrolGuard(now + remaining, self.sonar)
                detail["patrol"]["remaining_s"] = remaining
        if phase in ("drive_before_turn", "turn_to_goal_180"):
            detail["orbit_yaw_span_deg"] = self.policy.fallback_span_deg
        if phase in HOME_PUSH_PHASES or phase in ("back_off_wall", "reverse_after_push"):
            goal = self.policy.goals.get(self.policy.team)
            vision = self.policy.vision
            if phase in HOME_PUSH_PHASES and recovery is None and self.policy.push_view is not None:
                detail["push_observation"] = self.policy.push_view.snapshot()
            walls = self.policy._wall_offsets(sample.yaw_rad)
            detail["home"] = dict(searching=self.policy.home_wall_look_since is not None,
                                  confirming=self.policy.home_confirm_since is not None,
                                  confirmation_done=self.policy.home_confirmation_done,
                                  entry_seen=self.policy.goal_entry_seen,
                                  goal_forward_m=goal.forward if goal is not None else None,
                                  goal_left_m=goal.lateral if goal is not None else None,
                                  wall_negative_y_m=walls.get((1, -1)), wall_positive_y_m=walls.get((1, 1)),
                                  center_offset_m=self.policy._home_center_offset(sample.yaw_rad, walls),
                                  end_range_m=vision.own_end_range, occluded_end_range_m=vision.crowded_end_range,
                                  finish_paint=vision.home_finish_paint,
                                  occupancy=vision.push_occupancy, result=self.policy.push_result)
        return velocity, phase.upper(), reports, recovery_events, detail
