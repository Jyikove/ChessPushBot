"""Read-only signals for the diagram strategy's exception monitor.

All spatial evidence is camera-relative, in metres. Heading uses the same
relative IMU yaw as the policy. Nothing in this class produces motor commands.
"""
import math

import cv2
import numpy as np

from core import wrap


SEARCH_PHASES = {"leave_home", "scan_half", "scan_full", "face_zero", "advance"}
ORBIT_PHASES = {"orbit_home", "orbit_side", "side_extract"}
HOME_PUSH_PHASES = {"push_back", "pick_up", "push_home"}
PUSH_PHASES = HOME_PUSH_PHASES | {"side_push"}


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
        self.side_push_completed = False
        self.command = (0., 0., 0., 0.)
        self.entered("", "")

    def entered(self, previous, current):
        if previous in HOME_PUSH_PHASES and current in HOME_PUSH_PHASES:
            return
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
        self.floor_velocity_m_s = None
        if previous in ORBIT_PHASES | {"approach"} and current in SEARCH_PHASES:
            self.failed_attempts += 1
        if current in PUSH_PHASES:
            self.failed_attempts = 0
            self.loop_reported = False
        if current not in SEARCH_PHASES and current != "approach":
            self.saw_detection = False
        if current == "approach" and self.failed_attempts >= self.cfg["failed_attempts"] and not self.loop_reported:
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
        if phase in SEARCH_PHASES or phase == "approach":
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
        if phase == "approach":
            near = [d for d in disks if .15 <= d.forward <= .45 and abs(d.lateral) <= .20]
            locked_near = locked is not None and any(
                math.hypot(d.forward - locked.forward, d.lateral - locked.lateral) < .04 for d in near)
            cluster = any(math.hypot(a.forward - b.forward, a.lateral - b.lateral) >= .05
                          for i, a in enumerate(near) for b in near[i + 1:])
            self.pile_frames = self.pile_frames + 1 if signed > .008 and forward_pwm > 0 and locked_near and cluster else 0
            self.monitor.annotate(pile_moves_with_vehicle=self.pile_frames >= 2)
        if phase == "opening_forward":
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

    def wall_push(self, now, yaw, rate, image, fresh, wall_m, samples, impact, vision):
        """Use a recent visible wall to arm a stop even if its seam leaves the image."""
        cfg = self.cfg
        forward_pwm = sum(self.command) / 4
        if fresh and wall_m is not None:
            if wall_m <= cfg["wall_near_m"]:
                self.wall_seen = now, wall_m, yaw
            else:
                self.wall_seen = self.wall_impact = self.wall_image = None
        if forward_pwm < 25 or abs(rate) >= .15:
            self.wall_impact = self.wall_image = None
            self.wall_stall = self.wall_approach = self.wall_flow_stall = None
            return
        if fresh:
            if wall_m is not None and wall_m <= cfg["wall_stall_near_m"]:
                self.wall_approach = now, yaw, wall_m
            if self._wall_stalled(now, yaw, wall_m, forward_pwm):
                return
            if self._wall_flow_stalled(now, yaw, forward_pwm):
                return
        peak = min((a for a in samples if math.isfinite(a)), default=0.)
        recent_wall = (self.wall_seen is not None and now - self.wall_seen[0] <= cfg["wall_observation_hold_s"]
                       and abs(wrap(yaw - self.wall_seen[2])) < .08)
        if impact and peak <= -cfg["wall_impact_min_m_s2"] and recent_wall:
            # Resolve the brief impact cluster to its strongest sample.
            previous = self.wall_impact
            if previous is None or (now - previous[0] <= .35 and peak < previous[2]):
                self.wall_impact = now, yaw, peak, self.wall_seen[1]
                self.wall_image = None
        if self.wall_impact is None:
            return
        since, yaw_at_impact, impulse_peak, last_wall_m = self.wall_impact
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
        if now - since + 1e-9 >= cfg["wall_push_s"] and samples and max(map(abs, samples)) < .25:
            self.monitor.signal("WALL_PUSH_BLOCKED", impact_s=since, elapsed_s=round(now - since, 6),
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

    def _wall_flow_stalled(self, now, yaw, forward_pwm):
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
        since = window[0] if window and now - window[1] <= cfg["wall_observation_hold_s"] else now
        self.wall_flow_stall = since, now
        if now - since + 1e-9 < cfg["wall_push_s"]:
            return False
        self.monitor.signal(
            "WALL_PUSH_BLOCKED", method="near_wall_stationary_floor_flow",
            elapsed_s=round(now - since, 6), wall_distance_m=near[2],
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
        if phase == "orbit_home":
            in_opponent = disk in memberships.get(opponent, ()) and inside_goal(disk, goals.get(opponent))
            self.confirm("ORBIT_ROUTE_CONFLICT", in_opponent, observed_zone=opponent,
                         current_route_deg=180, expected_route_abs_deg=90)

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

    def push_result(self, disk, goal, *, side_push):
        if side_push:
            conflict = inside_goal(disk, goal)
        else:
            conflict = (disk is not None and goal is not None
                        and disk.forward <= goal.forward - .07
                        and abs(disk.lateral - goal.lateral) <= .22)
        self.confirm("PUSH_COMPLETION_CONFLICT", conflict,
                     observed_position="inside_opponent_zone" if side_push else "before_own_entry")

    def clearance(self, goal, disks):
        minimum = self.cfg["retreat_clearance_m"]
        obstruction = any(0. < d.forward < minimum and abs(d.lateral) <= .19 for d in disks)
        if goal is None or goal.forward < minimum or obstruction:
            self.monitor.signal("RETREAT_CLEARANCE_TIMEOUT",
                                clearance="unconfirmed" if goal is None and not obstruction else "insufficient",
                                forward_m=None if goal is None else goal.forward,
                                required_m=minimum, nearby_piece=obstruction)
