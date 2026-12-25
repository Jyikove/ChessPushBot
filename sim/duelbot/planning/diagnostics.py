"""Read-only signals for the diagram strategy's exception monitor.

All spatial evidence is camera-relative, in metres. Heading uses the same
relative IMU yaw as the policy. Nothing in this class produces motor commands.
"""
from collections import deque
import math

import cv2
import numpy as np

from core import WHEEL, wrap
from ..perception.opponent_vehicle import escape_background, observe_sim_vehicle, stationary_background


SEARCH_PHASES = {"leave_goal_area", "scan", "turn_to_patrol", "patrol_forward"}
ORBIT_PHASES = {"orbit_behind_piece"}
HOME_PUSH_PHASES = {"push_toward_goal", "push_into_goal"}
STALL_RETRY_PHASES = HOME_PUSH_PHASES | ORBIT_PHASES
ACTION_STALL_S = .65
STALL_PENDING_S = .18


def inside_goal(disk, goal):
    return (disk is not None and goal is not None and goal.far is not None
            and goal.forward + .05 <= disk.forward <= goal.far - .02
            and abs(disk.lateral - goal.lateral) <= .20)


class FlowDiagnostics:
    def __init__(self, monitor):
        self.monitor = monitor
        self.cfg = monitor.profile["evidence"]
        self.reset()

    def reset(self):
        self.failed_attempts = 0
        self.loop_reported = False
        self.saw_detection = False
        self.command = (0., 0., 0., 0.)
        self.command_history = deque(maxlen=32)
        self.mismatch_elapsed = {}
        self.mismatch_sent = False
        self.last_confirmed_vehicle = None
        self.mismatch_stamp = None
        self.mismatch_evidence = {}
        self.vehicle_sample = None
        self.vehicle_blocked_since = None
        self.vehicle_blocked_reported = False
        self.entered("", "")

    def entered(self, previous, current, *, count_failed_attempt=True):
        if previous in HOME_PUSH_PHASES and current in HOME_PUSH_PHASES:
            return
        self.blocked_frame = None
        self.blocked_anchor = None
        self.blocked_duration = 0.
        self.blocked_turn_duration = 0.
        self.blocked_sent = False
        self.confirmations = {}
        self.turn_sign = self.turn_reversals = 0
        self.turn_in_tolerance = False
        self.turn_departures = 0
        self.zone_contradiction = None
        self.motion_frame = None
        self.motion_time = self.motion_progress = 0.
        self.verified_progress = 0.
        self.pile_frames = 0
        self.opening_time = self.opening_progress = 0.
        self.wall_seen = self.wall_impact = self.wall_image = None
        self.wall_stall = None
        self.wall_approach = self.wall_flow_stall = None
        self.wall_last_tick = None
        self.wall_resume_pending = False
        self.wall_observe_s = 0.
        self.floor_velocity_m_s = None
        if count_failed_attempt and previous in ORBIT_PHASES | {"approach_target"} and current in SEARCH_PHASES:
            self.failed_attempts += 1
        if current in HOME_PUSH_PHASES:
            self.failed_attempts = 0
            self.loop_reported = False
        if current not in SEARCH_PHASES and current != "approach_target":
            self.saw_detection = False
        if current == "approach_target" and self.failed_attempts >= self.cfg["failed_attempts"] and not self.loop_reported:
            self.monitor.signal("TARGET_RELOCK_LOOP", failed_attempts=self.failed_attempts)
            self.loop_reported = True

    def confirm(self, name, condition, **evidence):
        self.confirmations[name] = self.confirmations.get(name, 0) + 1 if condition else 0
        if self.confirmations[name] >= self.cfg["confirm_frames"]:
            self.monitor.signal(name, consecutive_frames=self.confirmations[name], **evidence)

    def turn(self, yaw, target, tolerance_deg):
        error = math.degrees(wrap(target - yaw))
        self.monitor.annotate(target_yaw_deg=math.degrees(target), error_deg=error)
        deadband = self.cfg["turn_reversal_deadband_deg"]
        sign = 1 if error > deadband else -1 if error < -deadband else 0
        if sign:
            if self.turn_sign and sign != self.turn_sign:
                self.turn_reversals += 1
            self.turn_sign = sign
        in_tolerance = abs(error) <= tolerance_deg
        if self.turn_in_tolerance and not in_tolerance:
            self.turn_departures += 1
        self.turn_in_tolerance = in_tolerance
        if max(self.turn_reversals, self.turn_departures) >= self.cfg["turn_reversals"]:
            self.monitor.signal("TURN_OSCILLATION", target_yaw_deg=math.degrees(target),
                                error_deg=error, reversals=self.turn_reversals,
                                tolerance_departures=self.turn_departures)

    def detection_count(self, phase, count):
        if phase in SEARCH_PHASES or phase == "approach_target":
            self.saw_detection |= count > 0
            self.monitor.annotate(detection_count=count)
            self.monitor.annotate(action=True, detection_count=count, saw_detection=self.saw_detection)
        else:
            self.saw_detection = False

    def motion(self, phase, stamp, yaw, image, disks, vision, locked=None):
        self.floor_velocity_m_s = None
        forward_pwm = sum(self.command) / 4
        # Only correlate longitudinal commands against longitudinal floor flow.
        # Large lateral/rotational components and low-texture frames are unknown.
        mixed = max(abs(x - forward_pwm) for x in self.command)
        if abs(forward_pwm) < 25 or mixed > abs(forward_pwm) * .7:
            self.motion_frame = None
            self.motion_time = self.motion_progress = 0.
            return
        frame = vision.approach_frame(image, disks)
        previous = self.motion_frame
        self.motion_frame = (stamp, yaw, frame)
        if previous is None:
            return
        duration = stamp - previous[0]
        advance = (vision.floor_advance(previous[2], frame)
                   if 0 < duration <= .35 and abs(wrap(yaw - previous[1])) <= math.radians(2.5) else None)
        if not isinstance(advance, (int, float)) or not math.isfinite(advance):
            self.motion_time = self.motion_progress = 0.
            return
        signed = advance if forward_pwm > 0 else -advance
        self.floor_velocity_m_s = advance / duration
        self.verified_progress += signed
        if phase == "approach_target":
            near = [d for d in disks if .15 <= d.forward <= .45 and abs(d.lateral) <= .20]
            locked_near = locked is not None and any(
                math.hypot(d.forward - locked.forward, d.lateral - locked.lateral) < .04 for d in near)
            cluster = any(math.hypot(a.forward - b.forward, a.lateral - b.lateral) >= .05
                          for i, a in enumerate(near) for b in near[i + 1:])
            self.pile_frames = self.pile_frames + 1 if signed > .008 and forward_pwm > 0 and locked_near and cluster else 0
            self.monitor.annotate(pile_moves_with_vehicle=self.pile_frames >= 2)
        if phase == "drive_from_start":
            self.opening_time += duration
            self.opening_progress += signed
        if signed / duration > self.cfg["min_progress_m_s"]:
            self.motion_time = self.motion_progress = 0.
            return
        self.motion_time += duration
        self.motion_progress += signed
        if self.motion_time >= self.cfg["no_progress_s"]:
            self.monitor.signal("MOTION_NO_PROGRESS", verified_s=self.motion_time,
                                signed_progress_m=self.motion_progress,
                                commanded_pwm=list(self.command), method="stationary_floor_flow")

    def record_command(self, stamp, pwm):
        """Host simulation seconds; final FL, FR, RL, RR commands held until replaced."""
        self.command = tuple(pwm)
        self.command_history.append((stamp, self.command))

    def compare_motion(self, start, end, yaw_delta, floor_motion):
        """Compare a camera interval in forward/left body axes and positive CCW yaw."""
        dt = end - start
        records = [(t, p) for t, p in self.command_history if t < end]
        evidence = {}
        reasons = set()
        if 0 < dt <= .35 and records and records[0][0] <= start:
            integral = np.zeros(3)
            effort_norm = np.zeros(2)
            for (t, pwm), stop in zip(records, [u for u, _ in records[1:]] + [end]):
                weight = stop - max(start, t)
                if weight > 0:
                    wheels = np.asarray(pwm, dtype=float)
                    effort = np.sign(wheels) * np.maximum(abs(wheels) - 18., 0.)
                    components = effort @ WHEEL / 4.
                    integral += weight * components
                    effort_norm += weight * np.array([math.hypot(*components[:2]), abs(components[2])])
            forward, left, turn = integral / dt
            norm = math.hypot(forward, left)
            steady_xy = norm >= .9 * effort_norm[0] / dt - 1e-8
            steady_turn = abs(turn) >= .9 * effort_norm[1] / dt - 1e-8
            nominal_speed = norm * (.32 / 237.)
            rate = yaw_delta / dt
            evidence = dict(command_forward=float(forward), command_left=float(left), command_turn=float(turn),
                            nominal_speed_m_s=nominal_speed, yaw_rate_rad_s=rate, interval_s=dt, observed_velocity_m_s=None)
            if steady_turn and abs(turn) >= self.cfg["blocked_min_turn_pwm"]:
                if abs(rate) < .10:
                    reasons.add("turn_stalled")
                elif turn * rate < 0 and abs(rate) > .20:
                    reasons.add("turn_reversed")
            elif steady_turn and abs(turn) < 6 and abs(rate) > .45:
                reasons.add("uncommanded_rotation")
            if steady_xy and floor_motion is not None:
                # Ground translation maps the old scene into the new camera frame.
                vx, vy = -floor_motion[0]/dt, -floor_motion[1]/dt
                speed = math.hypot(vx, vy)
                evidence["observed_velocity_m_s"] = [vx, vy]
                if norm >= self.cfg["blocked_min_command_pwm"]:
                    along = (vx*forward + vy*left) / norm
                    evidence["speed_along_command_m_s"] = along
                    if speed < .025:
                        reasons.add("translation_stalled")
                    elif speed >= .05 and along / speed < .5:
                        reasons.add("translation_wrong_direction")
                    elif nominal_speed >= .12 and along < .25 * nominal_speed:
                        reasons.add("translation_too_slow")
                    elif nominal_speed >= .055 and along < .35 * nominal_speed:
                        reasons.add("translation_low_progress")
                elif norm < 6 and speed >= .08:
                    reasons.add("uncommanded_translation")
        self.mismatch_stamp = end
        self.mismatch_evidence = evidence
        self.mismatch_elapsed = {r: self.mismatch_elapsed.get(r, 0.) + dt for r in reasons}
        confirmed = sorted(r for r, elapsed in self.mismatch_elapsed.items()
                           if r != "translation_low_progress" and elapsed + 1e-9 >= self.cfg["no_progress_s"])
        if confirmed and not self.mismatch_sent:
            self.monitor.signal("MOTION_COMMAND_MISMATCH", reasons=confirmed,
                                verified_s=max(self.mismatch_elapsed[r] for r in confirmed), **evidence)
            self.mismatch_sent = True
        elif not reasons:
            self.mismatch_sent = False

    def waiting_for_stall_confirmation(self):
        return not self.blocked_sent and max(self.blocked_duration, self.blocked_turn_duration) >= STALL_PENDING_S

    def check_blocked_motion(self, stamp, yaw, image, *, retry_action=False):
        """Direction-independent fallback. A blocked command cannot identify the obstacle."""
        fl, fr, rl, rr = self.command
        forward = (fl + fr + rl + rr) / 4
        lateral = (-fl + fr + rl - rr) / 4
        turn = (-fl + fr - rl + rr) / 4
        strength = max(math.hypot(forward, lateral), abs(turn))
        if retry_action and strength >= self.cfg["blocked_min_command_pwm"] and not self.blocked_sent:
            measured = {reason: self.mismatch_elapsed.get(reason, 0.)
                        for reason in ("translation_stalled", "translation_too_slow", "translation_low_progress",
                                       "translation_wrong_direction", "turn_stalled")} if self.mismatch_stamp == stamp else {}
            verified = max((*measured.values(), self.motion_time), default=0.)
            if verified + 1e-9 >= ACTION_STALL_S and not self.vehicle_blocked_reported:
                self.monitor.signal("ACTION_STALLED", method="low_progress_under_command", verified_s=verified,
                                    forward_pwm=forward, lateral_pwm=lateral, turn_pwm=turn,
                                    floor_speed_m_s=self.floor_velocity_m_s,
                                    motion_reasons=[name for name, elapsed in measured.items() if elapsed >= ACTION_STALL_S])
                self.blocked_sent = True
                return
        prior = self.blocked_frame
        sample = escape_background(image) if strength >= self.cfg["blocked_min_command_pwm"] else None
        self.blocked_frame = (stamp, yaw, sample, turn) if sample is not None else None
        if prior is not None and sample is not None:
            dt = stamp - prior[0]
            heading_still = 0 < dt <= .35 and abs(wrap(yaw-prior[1])) <= self.cfg["blocked_max_yaw_rate_rad_s"] * dt
            stationary = heading_still and stationary_background(prior[2], sample)
            # A sustained unexecuted turn can be observed from the gyro/heading alone.
            turn_threshold = self.cfg["blocked_min_command_pwm"] if retry_action else self.cfg["blocked_min_turn_pwm"]
            stalled_turn = (heading_still and min(abs(turn), abs(prior[3])) >= turn_threshold
                            and turn * prior[3] > 0)
            if retry_action:
                # Subpixel motion between adjacent frames can still accumulate.
                if not stationary or self.blocked_duration == 0. or self.blocked_anchor is None:
                    self.blocked_anchor = prior[2]
                elif (self.blocked_duration + dt + 1e-9 >= ACTION_STALL_S
                      and not stationary_background(self.blocked_anchor, sample)):
                    stationary = False
            self.blocked_duration = self.blocked_duration + dt if stationary else 0.
            self.blocked_turn_duration = self.blocked_turn_duration + dt if stalled_turn else 0.
            elapsed = max(self.blocked_duration, self.blocked_turn_duration)
            window = ACTION_STALL_S if retry_action else self.cfg["no_progress_s"]
            if elapsed + 1e-9 >= window and not self.blocked_sent:
                if not self.vehicle_blocked_reported:
                    method = ("stationary_background" if self.blocked_duration >= window
                              else "commanded_turn_without_heading_change")
                    name = "ACTION_STALLED" if retry_action else "DRIVE_BLOCKED_UNKNOWN"
                    self.monitor.signal(name, verified_s=elapsed, method=method,
                                        forward_pwm=forward, lateral_pwm=lateral, turn_pwm=turn)
                self.blocked_sent = True
            if elapsed:
                return
        self.blocked_duration = self.blocked_turn_duration = 0.
        self.blocked_anchor = None
        self.blocked_sent = False

    def vehicle_deadlock(self, stamp, yaw, image, *, phase=None, wall_m=None):
        """Check a sustained command against visual motion and a nearby car."""
        cfg = self.cfg
        fl, fr, rl, rr = self.command
        forward = (fl + fr + rl + rr) / 4
        lateral = (-fl + fr + rl - rr) / 4
        turn = (-fl + fr - rl + rr) / 4
        driven = max(math.hypot(forward, lateral), abs(turn)) >= cfg["blocked_min_command_pwm"]
        # Keep encounter history even while the wheels briefly stop between states.
        opponent = observe_sim_vehicle(image)
        previous = self.vehicle_sample
        self.vehicle_sample = (stamp, yaw, opponent) if opponent is not None else None
        method = None
        if previous is not None and opponent is not None:
            last_stamp, last_yaw, last_opponent = previous
            dt = stamp - last_stamp
            x, y, w, h = opponent[0]
            old_x, old_y, old_w, old_h = last_opponent[0]
            shift = math.hypot(x + w / 2 - old_x - old_w / 2, y + h / 2 - old_y - old_h / 2)
            if (0 < dt <= .35 and abs(wrap(yaw - last_yaw)) / dt <= cfg["vehicle_max_yaw_rate_rad_s"]
                    and shift <= 8 and .65 <= w * h / (old_w * old_h) <= 1.55):
                speed = self.floor_velocity_m_s
                if speed is not None and abs(speed) <= cfg["min_progress_m_s"]:
                    method = "stationary_floor_flow"
                elif speed is None and stationary_background(last_opponent, opponent):
                    method = "stationary_background"
        seen = previous is not None and opponent is not None and 0 < stamp - previous[0] <= .35
        if seen:
            self.last_confirmed_vehicle = stamp, yaw, phase
        memory = self.last_confirmed_vehicle
        if memory and phase != memory[2]:
            self.last_confirmed_vehicle = memory = None
        blind = (opponent is None and memory is not None and phase in ORBIT_PHASES
                 and stamp - memory[0] <= cfg["vehicle_encounter_memory_s"]
                 and abs(wrap(yaw - memory[1])) >= math.radians(45)
                 and (wall_m is None or wall_m > cfg["wall_stall_near_m"]))
        fusion_time = cfg["vehicle_visible_mismatch_s"] if seen else cfg["vehicle_blind_mismatch_s"]
        # An isolated slow translation is common while carrying a pile. An unseen
        # opponent needs a sustained turn failure, not just that ambiguous cue.
        eligible = ({"turn_reversed", "turn_stalled", "translation_wrong_direction", "translation_stalled"}
                    if seen else {"turn_reversed", "turn_stalled"})
        mismatches = {key: duration for key, duration in self.mismatch_elapsed.items()
                      if key in eligible and duration + 1e-9 >= fusion_time}
        if driven and (seen or blind) and self.mismatch_stamp == stamp and mismatches:
            if not self.vehicle_blocked_reported:
                evidence = dict(self.mismatch_evidence, reasons=sorted(mismatches),
                                verified_s=max(mismatches.values()), forward_pwm=forward, lateral_pwm=lateral,
                                turn_pwm=turn, method="visible_opponent_mismatch" if seen else "suspected_side_contact",
                                last_seen_s=memory[0], opponent_visible=seen)
                if seen:
                    evidence["opponent_box_xywh"] = list(opponent[0])
                self.monitor.signal("VEHICLE_DEADLOCK", **evidence)
                self.vehicle_blocked_reported = True
            return
        if forward < cfg["vehicle_min_forward_pwm"] or abs(lateral) >= forward:
            method = None
        if method is None:
            self.vehicle_blocked_since = None
            self.vehicle_blocked_reported = False
            return
        if self.vehicle_blocked_since is None:
            self.vehicle_blocked_since = last_stamp
        elapsed = stamp - self.vehicle_blocked_since
        if elapsed + 1e-9 >= cfg["vehicle_deadlock_s"] and not self.vehicle_blocked_reported:
            self.monitor.signal("VEHICLE_DEADLOCK", verified_s=round(elapsed, 6),
                                forward_pwm=forward, opponent_box_xywh=list(opponent[0]),
                                floor_velocity_m_s=self.floor_velocity_m_s, method=method)
            self.vehicle_blocked_reported = True

    def wall_push(self, now, yaw, rate, image, fresh, wall_m, samples, impact, vision, *,
                  push_observing=False):
        """Count forward pressure in seconds, excluding scheduled observation stops.

        push_observing describes the previous command interval. Sensor timestamps,
        impact reports and the delivery deadline stay on the original task clock.
        """
        cfg = self.cfg
        forward_pwm = sum(self.command) / 4
        dt = now - self.wall_last_tick if self.wall_last_tick is not None else 0.
        self.wall_last_tick = now
        if fresh and wall_m is not None:
            if wall_m <= cfg["wall_near_m"]:
                self.wall_seen = now, wall_m, yaw
            else:
                self.wall_seen = self.wall_impact = self.wall_image = None
        if (push_observing and not any(self.command) and abs(rate) < .15
                and 0. <= dt <= cfg["wall_observation_hold_s"]):
            self.wall_observe_s += dt
            self.wall_resume_pending = True
            return
        if forward_pwm < 25 or abs(rate) >= .15:
            self.wall_impact = self.wall_image = None
            self.wall_stall = self.wall_approach = self.wall_flow_stall = None
            self.wall_resume_pending = False
            return
        drive_time = now - self.wall_observe_s
        if fresh:
            # motion() needs two images after a zero command to estimate speed.
            seeding_flow = self.wall_resume_pending and self.floor_velocity_m_s is None
            self.wall_resume_pending = False
            if wall_m is not None and wall_m <= cfg["wall_stall_near_m"]:
                self.wall_approach = now, yaw, wall_m
            if self._wall_stalled(drive_time, yaw, wall_m, forward_pwm):
                return
            if not seeding_flow and self._wall_flow_stalled(now, drive_time, yaw, forward_pwm):
                return
        peak = min((a for a in samples if math.isfinite(a)), default=0.)
        peak = min(peak, getattr(impact, "min_m_s2", 0.))
        recent_wall = (self.wall_seen is not None and now - self.wall_seen[0] <= cfg["wall_observation_hold_s"]
                       and abs(wrap(yaw - self.wall_seen[2])) < .08)
        if impact and peak <= -cfg["wall_impact_min_m_s2"] and recent_wall:
            # Resolve the brief impact cluster to its strongest sample.
            previous = self.wall_impact
            if previous is None or (now - previous[0] <= .35 and peak < previous[2]):
                self.wall_impact = now, yaw, peak, self.wall_seen[1], drive_time
                self.wall_image = None
        if self.wall_impact is None:
            return
        since, yaw_at_impact, impulse_peak, last_wall_m, drive_start = self.wall_impact
        image_moved = False
        if fresh:
            gray = vision.motion_image(image)
            if self.wall_image is not None:
                image_moved = np.mean(cv2.absdiff(self.wall_image, gray) > 12) >= .035
            self.wall_image = gray
        moved = (abs(wrap(yaw - yaw_at_impact)) > .05
                 or (fresh and now - since > .15 and self.floor_velocity_m_s is not None and
                     abs(self.floor_velocity_m_s) > cfg["min_progress_m_s"])
                 or (image_moved and now - since > .35))
        if moved:
            self.wall_impact = self.wall_image = None
            return
        pressure_s = drive_time - drive_start
        if pressure_s + 1e-9 >= cfg["wall_push_s"] and samples and max(map(abs, samples)) < .25:
            self.monitor.signal("WALL_PUSH_BLOCKED", impact_s=since, elapsed_s=round(pressure_s, 6),
                                wall_distance_m=last_wall_m, impact_accel_x_m_s2=impulse_peak,
                                forward_pwm=forward_pwm)

    def _wall_stalled(self, now, yaw, wall_m, forward_pwm):
        """Recognize sustained pressure near the field boundary without a sharp impulse."""
        cfg = self.cfg
        if (wall_m is None or wall_m > cfg["wall_stall_near_m"]
                or (self.floor_velocity_m_s is not None
                    and abs(self.floor_velocity_m_s) > cfg["min_progress_m_s"])):
            self.wall_stall = None
            return False
        if self.wall_stall is not None:
            since, last, initial_yaw, minimum, maximum = self.wall_stall
            minimum, maximum = min(minimum, wall_m), max(maximum, wall_m)
            if (now - last <= cfg["wall_observation_hold_s"]
                    and maximum - minimum <= cfg["wall_stall_range_change_m"]
                    and abs(wrap(yaw - initial_yaw)) <= cfg["wall_stall_yaw_change_rad"]):
                self.wall_stall = since, now, initial_yaw, minimum, maximum
                if now - since + 1e-9 >= cfg["wall_push_s"]:
                    self.monitor.signal(
                        "WALL_PUSH_BLOCKED", method="stationary_wall_range",
                        elapsed_s=round(now - since, 6), wall_distance_m=wall_m,
                        range_change_m=maximum - minimum, forward_pwm=forward_pwm)
                    return True
                return False
        self.wall_stall = now, now, yaw, wall_m, wall_m
        return False

    def _wall_flow_stalled(self, now, drive_time, yaw, forward_pwm):
        """Keep recent near-wall context when the seam leaves the camera's view."""
        cfg = self.cfg
        near = self.wall_approach
        speed = self.floor_velocity_m_s
        if (near is None or now - near[0] > cfg["wall_stall_context_s"]
                or abs(wrap(yaw - near[1])) > cfg["wall_stall_yaw_change_rad"]
                or speed is None or abs(speed) > cfg["min_progress_m_s"]):
            self.wall_flow_stall = None
            return False
        window = self.wall_flow_stall
        since = window[0] if window and drive_time - window[1] <= cfg["wall_observation_hold_s"] else drive_time
        self.wall_flow_stall = since, drive_time
        if drive_time - since + 1e-9 < cfg["wall_push_s"]:
            return False
        self.monitor.signal(
            "WALL_PUSH_BLOCKED", method="near_wall_stationary_floor_flow",
            elapsed_s=round(drive_time - since, 6), wall_distance_m=near[2],
            optical_speed_m_s=speed, forward_pwm=forward_pwm)
        return True

    def opening_complete(self):
        if (self.opening_time >= self.cfg["opening_evidence_s"]
                and self.opening_progress < self.cfg["opening_min_m"]):
            self.monitor.signal("OPENING_ADVANCE_UNCONFIRMED", verified_s=self.opening_time,
                                forward_progress_m=self.opening_progress,
                                method="stationary_floor_flow")

    def target_zone(self, phase, disk, own, opponent, goals, memberships, confirmed):
        near_own = disk in memberships.get(own, ()) and inside_goal(disk, goals.get(own))
        if disk is not None and (disk in confirmed or near_own):
            self.monitor.signal("TARGET_ALREADY_SCORED", team=own,
                                target_body_m=[disk.forward, disk.lateral])

    def score_zone(self, contradiction):
        evidence = contradiction if isinstance(contradiction, dict) else {}
        region = evidence.get("observed_region")
        if region != self.zone_contradiction:
            self.confirmations["SCORE_ZONE_CONFLICT"] = 0
        self.zone_contradiction = region
        self.confirm("SCORE_ZONE_CONFLICT", region is not None, **evidence)

    def delivery(self, elapsed, goal_seen):
        self.monitor.annotate(action=True, entrance_confirmed=bool(goal_seen))
        if elapsed >= self.cfg["score_zone_search_s"] and not goal_seen:
            self.monitor.signal("SCORE_ZONE_SEARCH_TIMEOUT", search_elapsed_s=elapsed,
                                entrance_confirmed=False)

    def push_result(self, disk, goal):
        conflict = (disk is not None and goal is not None
                    and disk.forward <= goal.forward - .07
                    and abs(disk.lateral - goal.lateral) <= .22)
        self.confirm("PUSH_COMPLETION_CONFLICT", conflict, observed_position="before_own_entry")

    def clearance(self, goal, disks):
        minimum = self.cfg["retreat_clearance_m"]
        obstruction = any(0. < d.forward < minimum and abs(d.lateral) <= .19 for d in disks)
        if goal is None or goal.forward < minimum or obstruction:
            self.monitor.signal("RETREAT_CLEARANCE_TIMEOUT",
                                clearance="unconfirmed" if goal is None and not obstruction else "insufficient",
                                forward_m=None if goal is None else goal.forward,
                                required_m=minimum, nearby_piece=obstruction)
