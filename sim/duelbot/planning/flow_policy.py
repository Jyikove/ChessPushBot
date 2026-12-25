"""The diagram's search, visual approach, orbit, and delivery loop."""
from collections import deque
from dataclasses import replace
import math

import cv2

from core import wrap
from chessbot.task_settings import DEFAULTS as OPENING_DEFAULTS
from chessbot.watchdog import ExceptionMonitor, load_profiles

from ..decision.routes import westernmost_target
from ..decision.timed_routes import CLOSEOUT_FROM, COLLECT_UNTIL, choose, stage
from ..execution.drive import HeadingDrive, motor_action
from ..perception.target_track import TargetImage
from ..perception.opponent_vehicle import box_on_blade, box_on_vehicle, close_vehicle_mask, orange_blade_mask
from ..settings import HOME_HEADING as HOME, MATCH_SECONDS
from .diagnostics import FlowDiagnostics, HOME_PUSH_PHASES, STALL_PENDING_S, STALL_RETRY_PHASES
from .orbit import OrbitPID, OrbitYawWindow, orbit_command
from .orbit_policy import Policy as OrbitPolicy, STOP
from .push_observation import PushObservation
from .recovery import FlowRecovery
from .scan import StepScan
from . import patrol

SEARCH_TURN_RAD_S = 2.70
LEAVE_HOME_ADVANCE_M_S = .25
APPROACH_ORBIT_M = .42
MAX_TARGET_SWITCHES = 2
SOLO_SWITCH_HEADING_RAD = .14
END_LOCK_LOST_S = .60
END_LOCK_RETRY_S = 1.20
FALLBACK_FORWARD_M_S = .18
FALLBACK_FORWARD_S = 1.
ORBIT_TANGENT_M_S = .195
ORBIT_TURN_RAD_S = 1.30
OPENING_LEFT_HEADING = math.pi / 2
OPENING_LEFT_TOLERANCE_DEG = 10.
OPENING_LEFT_KP = 2.8
OPENING_LEFT_KD = .50
OPENING_LEFT_MAX_RAD_S = 1.60
BACK_UP_M_S = .17
HOME_FINISH_END_RANGE_M = .26
HOME_FINISH_ASSISTED_RANGE_M = .29
HOME_FINISH_IMPACT_HOLD_S = .45
HOME_FINISH_APPROACH_RANGE_M = .38
HOME_FINISH_APPROACH_M_S = .15
HOME_FINISH_CENTER_TOLERANCE_M = .14
HOME_CROWD_OCCUPANCY = .58
HOME_CROWD_PIECE_SHARE = .22
HOME_CROWD_END_RANGE_M = .48
HOME_CROWD_UNCONFIRMED_END_RANGE_M = .38
HOME_CROWD_STALL_S = .5
HOME_CROWD_RANGE_CHANGE_M = .018
HOME_PROTECT_GOAL_MEMORY_S = .80
HOME_PROTECT_OFFSET_M = .14
HOME_PROTECT_PIECE_RANGE_M = .34
HOME_FINISH_SETTLE_S = .15
HOME_FINISH_RANGE_DRIFT_M = .035
HOME_CENTER_DEADBAND_M = .025
HOME_CENTER_MAX_M_S = .13
FIELD_HALF_DEPTH_M = 1.
HOME_WALL_LOOK_TIMEOUT_S = 7.
HOME_WALL_HOLD_S = 4.5
HOME_WALL_HINT_S = .75
HOME_UNCONFIRMED_CREEP_M_S = .11
HOME_ENTRY_CONFIRM_RANGE_M = .50
HOME_UNCONFIRMED_PUSH_M_S = .15
HOME_LOOK_MIN_TURN_RAD_S = .55
RETURN_CENTER_MAX_M_S = .10
RETURN_CENTER_GAIN = .62
RETURN_CENTER_FORWARD_M_S = .25

ACTION_BY_PHASE = {
    **dict.fromkeys(("drive_from_start", "turn_left_90"), "opening"),
    **dict.fromkeys(("leave_goal_area", "scan", "turn_to_patrol", "patrol_forward", "approach_target"),
                    "seek_and_approach_piece"),
    "orbit_behind_piece": "orbit_piece",
    **dict.fromkeys(HOME_PUSH_PHASES | {"back_off_wall", "reverse_after_push"}, "deliver_home"),
}


class Policy(OrbitPolicy):
    IN_PLACE_TURN_RAD_S = SEARCH_TURN_RAD_S
    HOME_PUSH_PHASES = HOME_PUSH_PHASES
    FIRST_HOME_PUSH_PHASE = "push_toward_goal"
    # A uniquely close geometric match can survive a noisy face classification.
    CLOSE_TRACK_MATCH_M = .085

    @staticmethod
    def travel_seconds(seconds, forward, left=0.):
        return seconds

    def __init__(self, setup):
        self.opening = {**OPENING_DEFAULTS, **(setup.get("opening") or {})}
        self.orbit_pid = OrbitPID(self.opening)
        self.orbit_yaw = OrbitYawWindow()
        self.fallback_span_deg = None
        self.orbit_radius = self.opening["orbit_radius"]
        self.orbit_reading = None
        self.last_impact = None
        super().__init__(setup)
        if setup.get("travel_seconds") is not None:
            self.travel_seconds = setup["travel_seconds"]
        self.solo_collection = setup.get("solo_collection", False)
        self.ultrasonic_push_finish = setup.get("ultrasonic_push_finish", False)
        self.approach_handoffs = 0
        self.image_motion_lock = setup.get("image_motion_lock", self.solo_collection)
        self.target_image_association = setup.get("target_image_association", self.solo_collection)
        self.end_lock_recovery = setup.get("end_lock_recovery", self.solo_collection)
        self.sim_vehicle_deadlock = setup.get("sim_vehicle_deadlock", False)
        self.deadlock_escape_experiment = self.sim_vehicle_deadlock and setup.get("deadlock_escape_experiment", False)
        self.target_image = None
        self.target_gray = None
        self.target_occluded = False
        self.home_protect_seen = None
        self.home_protect_pending = False
        self.protected_retreat_heading = None
        self.vehicle_rejected = 0
        self.blade_rejected = 0
        self.delivery_track = None
        self.escape_rgb = None
        self.lock_floor_frame = None
        self.lock_floor_steps = deque(maxlen=8)
        self.vision.allow_partial_home = self.solo_collection
        self.orbit_tangent_m_s = self.opening["orbit_tangent"] if self.solo_collection else ORBIT_TANGENT_M_S
        self.orbit_turn_rad_s = self.opening["orbit_turn"] if self.solo_collection else ORBIT_TURN_RAD_S
        self.timed_strategy = setup.get("timed_strategy", False)
        self.intent = None
        self.exception_monitor = None
        self.exception_profile = load_profiles()["flow"]
        self.push_timeout_s = self.opening["timing_push_timeout"]
        self.push_view = None
        self.orbit_timeout_s = self.opening["timing_orbit_timeout"]
        self.scan_dwell_s = self.opening["timing_scan_dwell"]
        self.state_timeouts = self.exception_profile["states"]
        state_limits = {
            "leave_goal_area": self.opening["timing_leave_home_timeout"],
            "approach_target": self.opening["timing_approach_timeout"],
            "orbit_behind_piece": self.orbit_timeout_s,
            "scan": self.opening["timing_scan_full_timeout"],
            "back_off_wall": max(1.1, self.opening["timing_backup"] + .45),
            "reverse_after_push": max(2.5, self.opening["timing_retreat"] + 1.1),
            **dict.fromkeys(self.HOME_PUSH_PHASES, self.push_timeout_s),
        }
        for phase, seconds in state_limits.items():
            self.state_timeouts[phase] = (seconds, self.state_timeouts[phase][1])
        actions = self.exception_profile["actions"]
        actions["orbit_piece"] = (self.orbit_timeout_s, actions["orbit_piece"][1])
        actions["deliver_home"] = (self.push_timeout_s + 4., actions["deliver_home"][1])
        self.exception_profile["recovery"]["stall_backoff_s"] = self.opening["timing_stall_backoff"]
        self.stall_boost_until = 0.
        self.stall_boost_phase = None
        self.diagnostics = None
        self.recovery = None
        self.still_reference = None
        self.exception_reports = []
        self.lock = None
        self.target_switches = 0
        self.approach_image_heading = None
        self.home_finish_range = None
        self.home_wall_look_since = None
        self.home_wall_hint = None
        self.home_wall_hint_until = 0.
        self.home_wall_look_after = 0.
        self.home_confirm_since = None
        self.home_confirmation_done = False
        self.opening_collection = False
        self.control_interval_s = .10
        self.patrol = patrol.Patrol()
        self.failed_end_lock = None

    def start_exception_monitor(self, clock, *, handle_exceptions=False):
        monitor = ExceptionMonitor(self.exception_profile, clock=clock, simulated=True)
        self.exception_monitor = monitor
        self.diagnostics = FlowDiagnostics(monitor)
        self.diagnostics.cfg = dict(self.diagnostics.cfg, wall_impact_min_m_s2=self.opening["impact_peak"])
        if handle_exceptions:
            self.recovery = FlowRecovery(monitor.profile)
            self.recovery.enabled |= {"ACTION_STALLED"}
            if self.deadlock_escape_experiment:
                self.recovery.enabled |= {"VEHICLE_DEADLOCK", "DRIVE_BLOCKED_UNKNOWN"}
        return monitor

    def _enter(self, phase, now, *, reset_monitor=False, action_override=None, count_failed_attempt=True):
        self.orbit_pid.history.clear()
        previous = self.phase
        if phase not in HOME_PUSH_PHASES:
            self.push_view = None
        elif previous not in HOME_PUSH_PHASES:
            self.push_view = PushObservation(now)
        if previous == "orbit_behind_piece" or phase == "orbit_behind_piece":
            self.orbit_yaw.samples.clear()
        if phase != previous:
            self.stall_boost_phase = None
        super()._enter(phase, now)
        if phase == "scan":
            self.search_scan = None
        if phase == "drive_from_start":
            self.opening_integral = 0.
            self.opening_pid_time = now
        if phase != "approach_target":
            self.approach_image_heading = None
        if phase.startswith("orbit") and not previous.startswith("orbit"):
            self.orbit_started_s = now
            self.orbit_forward = 0.
            self.reversed_orbit = False
        if self.exception_monitor is not None:
            action = action_override or ACTION_BY_PHASE.get(phase)
            self.exception_monitor.transition(phase, action,
                                              reset=reset_monitor)
            self.diagnostics.entered(previous, phase, count_failed_attempt=count_failed_attempt)

    def _start_search(self, now, yaw, *, leaving_home=False, reset_monitor=False,
                      count_failed_attempt=True):
        self.lock = None
        self.target_switches = 0
        self.scan_lock = False
        self.raiding = False
        self.intent = None
        self.patrol = patrol.Patrol()
        self.search_direction = self.rng.choice((-1, 1))
        if leaving_home:
            self.leave_home_advance_since = None
            self._enter("leave_goal_area", now, reset_monitor=reset_monitor,
                        count_failed_attempt=count_failed_attempt)
        else:
            self._enter("scan", now, reset_monitor=reset_monitor,
                        count_failed_attempt=count_failed_attempt)

    def _begin_relock_search(self, now, yaw, rate=0.):
        direction = self.search_direction
        if abs(rate) > .12:
            direction = 1 if rate > 0. else -1
        self._start_search(now, yaw)
        self.search_direction = direction
        return STOP

    def _home_excluded(self):
        excluded = self.in_goals.get(self.team, ())
        if not self.solo_collection:
            return excluded
        home = self.vision.end_geometry[-1]
        if home.end is None or home.center_y is None:
            return excluded
        established = []
        for disk in self.disks:
            if disk in excluded:
                continue
            x, y = self._start_axes(*self.vision._piece_center(disk), self.current_yaw)
            if .015 < home.end + x < .365 and abs(y - home.center_y) < .25:
                established.append(disk)
        return (*excluded, *established)

    def _candidate(self, yaw):
        if self.solo_collection:
            return self._collection_candidate(self._search_excluded(yaw), yaw)
        own_goal = self._search_excluded(yaw)
        candidates = [d for d in self.disks if d not in own_goal and d.forward >= .22]
        if self.timed_strategy and self.now>=COLLECT_UNTIL:
            choice = choose(candidates, self.team, self.in_goals.get(self.opponent, ()),
                            self.goals.get(self.team), self.now, MATCH_SECONDS-self.now, self.lock)
            if choice is not None and (choice.intent=="DENY" or self.now>=CLOSEOUT_FROM):
                self.intent = choice
                return choice.disk
            if self.now>=CLOSEOUT_FROM:
                return None
            if choice is None and self.intent is not None and self.intent.intent=="DENY":
                return None
            self.intent = None
        return westernmost_target(candidates, yaw)

    def _search_excluded(self, yaw):
        scored = self._home_excluded()
        if self.failed_end_lock is None:
            return scored
        disk, observed_yaw, until = self.failed_end_lock
        if self.now >= until:
            self.failed_end_lock = None
            return scored
        x, y = self._start_axes(disk.forward, disk.lateral, observed_yaw - yaw)
        suspects = tuple(d for d in self.disks
                         if (disk.team is None or d.team in (None, disk.team))
                         and math.hypot(d.forward - x, d.lateral - y) < .16)
        return (*scored, *suspects)

    def _collection_candidate(self, scored, yaw):
        candidates = [disk for disk in self.disks if disk not in scored and .22 <= disk.forward <= 1.45]
        return westernmost_target(candidates, yaw)

    def _set_approach_target(self, disk, now, yaw):
        self.approach_image_heading = None
        self.lock, self.last_seen, self.lock_yaw = disk, now, yaw
        self.target_team, self.target_points = disk.team, disk.points

    def _observe_lock_motion(self, image, stamp, now, yaw):
        frame = self.vision.approach_frame(image, self.disks)
        previous = self.lock_floor_frame
        self.lock_floor_frame = (stamp, now, yaw, frame)
        if previous is None:
            return
        old_stamp, old_now, old_yaw, old_frame = previous
        elapsed = stamp - old_stamp
        tracking = self.lock is not None and self.phase in ("approach_target", "orbit_behind_piece")
        compare = self.sim_vehicle_deadlock and self.diagnostics is not None
        angle = wrap(yaw - old_yaw)
        motion = (self.vision.floor_motion(old_frame, frame, angle, elapsed)
                  if (tracking or compare) and 0. < elapsed <= .35 else None)
        if compare:
            self.diagnostics.compare_motion(old_stamp, stamp, angle, motion)
        if tracking and motion is not None:
            self.lock_floor_steps.append((old_now, now, motion))
            return
        self.lock_floor_steps.clear()

    def _match_locked(self, yaw, *, reference=None):
        if reference is not None:
            return super()._match_locked(yaw, reference=reference)
        floor_frame = self.lock_floor_frame
        if (reference is None and self.image_motion_lock and self.lock is not None
                and floor_frame is not None
                and self.phase in ("approach_target", "orbit_behind_piece")):
            _, frame_time, frame_yaw, _ = floor_frame
            time = self.last_seen
            x, y = self.lock.forward, self.lock.lateral
            for old_time, new_time, (dx, dy, angle) in self.lock_floor_steps:
                if time == old_time:
                    x, y = self._start_axes(x, y, angle)
                    x, y, time = x + dx, y + dy, new_time
            if time == frame_time and time > self.last_seen:
                reference = self._start_axes(x, y, frame_yaw - yaw)
        if reference is not None:
            match = self._match_target_image(yaw, reference)
            if match is not None:
                return match
        match = self._match_target_image(yaw, None)
        if match is not None or self.phase != "approach_target" or not self.target_image_association:
            return match
        track = self.target_image
        if self.lock is None or track is None or track.disk is not self.lock or self.target_gray is None:
            return None
        age = self.stamp - track.stamp
        if not 0. < age <= .41:
            return None
        if track.box[0] <= 2. or track.box[2] >= self.target_gray.shape[1] - 2.:
            return None
        # A first, distant team classification can flip as the piece grows.
        # Recover only a spatially isolated detection along the predicted ray.
        x, y = self._start_axes(self.lock.forward, self.lock.lateral, self.lock_yaw - yaw)
        if reference is not None:
            x, y = reference
        elif self.forward_commanded:
            x -= .18 * age
        ranked = sorted(((math.hypot(d.forward - x, d.lateral - y), d) for d in self.disks),
                        key=lambda item: item[0])
        if not ranked or ranked[0][0] > .055 + .10 * age:
            return None
        error, best = ranked[0]
        for other_error, other in ranked[1:]:
            if other_error - error >= .035:
                break
            if math.hypot(best.forward - other.forward, best.lateral - other.lateral) > .032:
                return None
        return best

    def _match_target_image(self, yaw, reference):
        match = super()._match_locked(yaw, reference=reference)
        track = self.target_image
        if (not self.target_image_association or track is None
                or track.disk is not self.lock or self.target_gray is None
                or self.stamp <= track.stamp):
            return match
        old_bearing = self.lock_yaw + math.atan2(self.lock.lateral, self.lock.forward)
        if reference is not None:
            old_bearing = yaw + math.atan2(reference[1], reference[0])
        tolerance = .065 + .10 * max(0., .85 - self.lock.forward)
        left, _, right, _ = track.box
        focal, optical_center = self.vision.intrinsics[0, (0, 2)]
        old_column = (left + right) / 2
        delta_yaw = wrap(yaw - self.lock_yaw)
        image_bearing = math.atan2(old_column - optical_center, focal) + delta_yaw
        expected_column = optical_center + focal * math.tan(max(-1.5, min(1.5, image_bearing)))
        pixel_shift = expected_column - old_column
        width = self.target_gray.shape[1]
        if match is not None and (left <= 2. or right >= self.target_gray.shape[1] - 2.):
            # Once a partial target leaves the camera, its projected range is
            # a weak identity cue. Reject a jump across the image.
            visible_column = min(width, max(0., expected_column))
            if abs(match.pixel[0] - visible_column) > max(.10 * width, .75 * (right - left)):
                match = None
        if (self.stamp - track.stamp > END_LOCK_LOST_S
                or self.phase not in ("approach_target", "orbit_behind_piece")):
            return match

        def bearing_error(disk):
            return abs(wrap(yaw + math.atan2(disk.lateral, disk.forward) - old_bearing))

        if match is not None and bearing_error(match) <= tolerance:
            return match
        boxes = self.vision.disk_boxes
        candidates = [(d, boxes[d]) for d in self.disks if d in boxes and
                      bearing_error(d) < (.22 if self.target_team is None
                                          or d.team in (None, self.target_team) else .04)]
        observed = track.match(self.target_gray, candidates, pixel_shift=pixel_shift, team=self.target_team)
        return observed if observed is not None else match

    @staticmethod
    def _start_axes(forward, lateral, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return c * forward - s * lateral, s * forward + c * lateral

    def _wall_offsets(self, yaw):
        planes = self.vision.wall_offsets(yaw)
        return planes if isinstance(planes, dict) else {}

    @staticmethod
    def _center_home(error):
        speed = min(HOME_CENTER_MAX_M_S, 1.25 * max(0., abs(error) - HOME_CENTER_DEADBAND_M))
        return math.copysign(speed, error)

    def _home_alignment(self, lateral):
        goal = self.goals.get(self.team)
        if self.phase == "push_into_goal" and goal is not None:
            return self._center_home(goal.lateral)
        return lateral

    def _home_speed(self, forward, lateral):
        if self.solo_collection and forward >= .27 and abs(lateral) < .05:
            forward = .315
        if self.phase == "push_into_goal" and self.goals.get(self.team) is not None:
            forward *= 1. - .5 * abs(lateral) / HOME_CENTER_MAX_M_S
        if (self.phase == "push_into_goal" and self.home_finish_range is not None
                and self.home_finish_range <= HOME_FINISH_APPROACH_RANGE_M):
            return min(forward, HOME_FINISH_APPROACH_M_S)
        return forward

    def _start_home_push(self, now):
        super()._start_home_push(now)
        self.opening_collection = False
        self.home_protect_seen = None
        self.home_protect_pending = False
        self.protected_retreat_heading = None
        self.home_finish_observation = None
        self.home_crowd = None
        self.home_finish_impact = None
        self.home_finish_range = None
        self.delivery_track = None
        if self.target_image_association and self.solo_collection and self.lock is not None:
            self.delivery_track = (self.lock, self.lock_yaw, self.target_team, self.target_points, self.last_seen)
        self.home_wall_look_since = None
        self.home_wall_hint = None
        self.home_wall_hint_until = now
        self.home_wall_look_after = now
        self.home_confirm_since = None
        self.home_confirmation_done = False

    def _home_look_turn(self, heading, yaw, rate):
        error = wrap(heading - yaw)
        if self.solo_collection and abs(error) > .07 and abs(rate) < .20:
            turn = math.copysign(max(HOME_LOOK_MIN_TURN_RAD_S, min(.95, 4.1 * abs(error))), error)
            return motor_action((0., 0.), turn)
        return self._drive(0., 0., heading, yaw, rate)

    def _look_for_home_wall(self, now, yaw, rate, fresh):
        """A bounded, in-place look inside Push Back when both sides are out of view."""
        walls = self._wall_offsets(yaw)
        side_walls = [(distance, sign) for (axis, sign), distance in walls.items()
                      if axis == 1 and distance < .80]
        since = self.home_wall_look_since
        if since is None:
            end = walls.get((0, -1))
            if (now < self.home_wall_look_after or abs(wrap(HOME - yaw)) > .20
                    or self._home_center_offset(yaw, walls) is not None
                    or end is None or end > .72):
                return None
            self.home_wall_look_since = since = now
            self.home_wall_hint = None
            self.home_wall_scan = StepScan(HOME, (0, 1, 0, -1, 0), dwell_s=self.scan_dwell_s)
        elapsed = now - since
        if elapsed >= HOME_WALL_LOOK_TIMEOUT_S:
            self.home_wall_look_since = None
            self.home_wall_look_after = now + HOME_WALL_HOLD_S
            return None
        scan = self.home_wall_scan
        if not scan.stopped(now, yaw, rate):
            return self._home_look_turn(scan.heading, yaw, rate)
        if fresh and side_walls and self.home_wall_hint is None:
            self.home_wall_hint = min(side_walls)
        if not fresh or not scan.ready(now):
            return STOP
        found = self.home_wall_hint is not None
        if found and scan.index:
            self.home_wall_scan = StepScan(HOME, (0,), dwell_s=self.scan_dwell_s)
            return self._home_look_turn(HOME, yaw, rate)
        if not found and scan.advance():
            return self._home_look_turn(scan.heading, yaw, rate)
        self.home_wall_look_since = None
        self.home_wall_look_after = now + HOME_WALL_HOLD_S
        self.home_wall_hint_until = now + HOME_WALL_HINT_S
        return None

    def _home_center_offset(self, yaw, walls, *, wall_only=False):
        """Lateral offset to the home centerline in the team's starting axes."""
        south = -1 if self.team == "A" else 1
        paint_offsets = [
            sign * (distance - .30)
            for sign, distance in ((south, self.vision.own_goal_far_range),
                                   (-south, self.vision.own_lower_goal_far_range))
            if isinstance(distance, (int, float))
        ]
        wall_offsets = [
            sign * (distance - FIELD_HALF_DEPTH_M)
            for (axis, sign), distance in walls.items()
            if axis == 1 and .07 <= distance <= 1.40
        ]
        wall_center = (sum(wall_offsets) / len(wall_offsets)
                       if wall_offsets and max(wall_offsets) - min(wall_offsets) <= .12 else None)
        if wall_only:
            return wall_center
        if paint_offsets and max(paint_offsets) - min(paint_offsets) <= .12:
            center = sum(paint_offsets) / len(paint_offsets)
            if abs(center) <= FIELD_HALF_DEPTH_M and (wall_center is None or abs(center-wall_center) <= .16):
                return center
        if wall_center is not None:
            return wall_center
        goal = self.goals.get(self.team)
        if goal is not None and not isinstance(self.vision.goal_contradiction, dict):
            return self._start_axes(goal.forward, goal.lateral, yaw)[1]
        if self.home_wall_hint is not None and self.now < self.home_wall_hint_until:
            distance, sign = self.home_wall_hint
            return sign * (distance - FIELD_HALF_DEPTH_M)
        return None

    def _home_entry_motion(self, yaw, *, wall_only=False):
        if abs(wrap(HOME-yaw)) > .20:
            return None
        walls = self._wall_offsets(yaw)
        error = self._home_center_offset(yaw, walls, wall_only=wall_only)
        if error is None or abs(error) <= HOME_CENTER_DEADBAND_M:
            return None
        lateral = math.cos(yaw) * math.copysign(
            min(RETURN_CENTER_MAX_M_S, RETURN_CENTER_GAIN * (abs(error) - HOME_CENTER_DEADBAND_M)), error)
        if abs(lateral) < .025:
            return None
        end_distance = walls.get((0, -1), self.vision.own_end_range)
        if isinstance(end_distance, (int, float)) and end_distance <= .27:
            return 0., lateral
        goal = None if wall_only else self.goals.get(self.team)
        forward = RETURN_CENTER_FORWARD_M_S
        if goal is not None and goal.forward <= .42 and abs(error) > .12:
            forward = .12
        return forward, lateral

    def _confirm_home_entrance_once(self, yaw):
        if self.home_confirmation_done or self.stamp is None:
            return None
        walls = self._wall_offsets(yaw)
        end = walls.get((0, -1), self.vision.own_end_range)
        if end is None:
            end = self.vision.crowded_end_range
        if self.home_confirm_since is None:
            if not (abs(wrap(yaw - HOME)) <= .20 and isinstance(end, (int, float))
                    and 0. < end <= HOME_ENTRY_CONFIRM_RANGE_M):
                return None
            self.home_confirm_since = self.stamp
        if self.stamp - self.home_confirm_since < self.opening["timing_home_confirmation"]:
            return STOP
        self.home_confirmation_done = True
        self.home_confirm_since = None
        return None

    def _push_back_toward_home(self, now, yaw, rate):
        if self.phase != "push_toward_goal":
            self._enter("push_toward_goal", now)
        walls = self._wall_offsets(yaw)
        end = walls.get((0, -1), self.vision.own_end_range)
        if abs(wrap(yaw - HOME)) > .20:
            return self._home_look_turn(HOME, yaw, rate)
        speed = RETURN_CENTER_FORWARD_M_S
        if self.home_confirmation_done:
            speed = (HOME_UNCONFIRMED_CREEP_M_S if isinstance(end, (int, float))
                     and end <= HOME_FINISH_APPROACH_RANGE_M else HOME_UNCONFIRMED_PUSH_M_S)
        motion = self._home_entry_motion(yaw, wall_only=not self.home_confirmation_done)
        return self._drive(speed, 0. if motion is None else motion[1], HOME, yaw, rate)

    def _approach_handoff(self, now, yaw):
        """Keep advancing on a visible piece in the same lane after a missed match."""
        if self.lock is None or not .18 <= now - self.last_seen <= .45:
            return None
        x, y = self._start_axes(self.lock.forward, self.lock.lateral, self.lock_yaw - yaw)
        previous = math.atan2(y, x)
        excluded = self._search_excluded(yaw)
        ranked = []
        for disk in self.disks:
            if disk in excluded or not .22 <= disk.forward <= 1.45:
                continue
            bearing = math.atan2(disk.lateral, disk.forward)
            turn = abs(wrap(bearing - previous))
            if turn > .23 or abs(bearing) > .60 or not x - .48 <= disk.forward <= x + .25:
                continue
            ranked.append((turn + .45 * abs(disk.forward - x), disk))
        if not ranked:
            return None
        target = min(ranked, key=lambda pair: pair[0])[1]
        self._set_approach_target(target, now, yaw)
        self.approach_handoffs += 1
        return target

    def _approach(self, now, yaw, rate, *, fresh=False):
        if self.approach_image_heading is not None:
            if fresh:
                candidate = self._scan_candidate(yaw)
                if candidate is not None:
                    self._set_approach_target(candidate, now, yaw)
                else:
                    self._aim_at_detected_box(now, yaw)
            if self.approach_image_heading is not None:
                if now - self.last_seen > .45 or self._state_timed_out(now):
                    return self._begin_relock_search(now, yaw, rate)
                # A box without a ground intersection can steer, but gives no drive distance.
                return self._drive(0., 0., self.approach_image_heading, yaw, rate)
        if self.target_occluded:
            if self.lock is None or now - self.last_seen > .45:
                return self._begin_relock_search(now, yaw, rate)
            return STOP
        current = self._reassociate(now, yaw) if fresh else None
        handed_off = False
        if self.solo_collection and not self.opening_collection and fresh and current is None:
            current = self._approach_handoff(now, yaw)
            handed_off = current is not None
        if self.solo_collection and current is not None and current in self._home_excluded():
            self.failed_end_lock = (current, yaw, now + END_LOCK_RETRY_S)
            self._start_search(now, yaw, count_failed_attempt=False)
            return STOP
        if (self.solo_collection and not self.opening_collection and current is not None and abs(wrap(yaw - HOME)) < .22
                and .23 < current.forward < .42 and abs(current.lateral) < .068):
            self.push_yaw = HOME
            self._start_home_push(now)
            return STOP
        if current is not None:
            if self.diagnostics is not None:
                self._observe_target_zone(current)
            if current.points is not None and (not self.target_image_association
                                               or current.team in (None, self.target_team)):
                self.target_points = current.points
            if not self.opening_collection and not handed_off and self.target_switches < MAX_TARGET_SWITCHES:
                previous_intent = self.intent
                candidate = self._candidate(yaw)
                if candidate is None:
                    self.intent = previous_intent
                elif candidate is not current and (
                        not self.solo_collection
                        or abs(wrap(math.atan2(candidate.lateral, candidate.forward)
                                    - math.atan2(current.lateral, current.forward))) <= SOLO_SWITCH_HEADING_RAD):
                    self.target_switches += 1
                    self._set_approach_target(candidate, now, yaw)
            if self.intent is not None and self.intent.disk is not self.lock:
                self.intent = replace(self.intent, disk=self.lock)
        target_lost = self.lock is None or now - self.last_seen > .45
        if target_lost or self._state_timed_out(now):
            if target_lost and self.lock is not None and self.exception_monitor is not None:
                self.exception_monitor.signal("TARGET_LOST", missing_s=now - self.last_seen)
                if (command := self._respond(now, yaw)) is not None:
                    return command
            if self.solo_collection and target_lost:
                return self._begin_relock_search(now, yaw, rate)
            self._start_search(now, yaw)
            return STOP
        disk = self.lock
        bearing = math.atan2(disk.lateral, disk.forward)
        if self.solo_collection and self.last_seen < self.stamp:
            # Hold the last measured bearing while association is unresolved.
            return self._drive(0., 0., wrap(self.lock_yaw + bearing), yaw, rate)
        if math.hypot(disk.forward, disk.lateral) <= APPROACH_ORBIT_M and abs(bearing) < .18:
            self._lock(disk, now, scan_target=True, yaw=yaw)
            self.reversed_orbit = False
            return self._place(now, yaw, rate, False, False)
        heading = wrap(self.lock_yaw + bearing)
        speed = .20 if abs(bearing) < .27 else 0.
        if self.solo_collection and speed:
            distance = math.hypot(disk.forward, disk.lateral)
            speed = min(.18, max(.08, .32 * (distance - .15)))
            speed *= max(0., 1. - abs(wrap(heading - yaw)) / .30)
        return self._drive(speed, 0., heading, yaw, rate)

    def _leave_home(self, now, yaw, rate):
        if self._state_timed_out(now):
            self._enter("turn_to_patrol", now)
            return STOP
        if self.leave_home_advance_since is None:
            if abs(wrap(yaw)) > .09 or abs(rate) > .25:
                return self._drive(0., 0., 0., yaw, rate)
            self.leave_home_advance_since = now
        if now - self.leave_home_advance_since < self.travel_seconds(self.opening["timing_leave_home"], LEAVE_HOME_ADVANCE_M_S):
            return self._drive(LEAVE_HOME_ADVANCE_M_S, 0., 0., yaw, rate)
        self._enter("scan", now)
        return STOP

    def _search(self, now, yaw, rate, candidate, *, observation=False, sonar_m=None):
        if self.phase == "leave_goal_area":
            return self._leave_home(now, yaw, rate)
        if candidate is None and self.phase == "scan" and self._state_timed_out(now):
            self._enter("turn_to_patrol", now)
            return STOP
        if candidate is not None:
            self._set_approach_target(candidate, now, yaw)
            self._enter("approach_target", now)
            return STOP
        if self.phase == "scan":
            scan = self._search_scan(yaw)
            if not scan.stopped(now, yaw, rate):
                return self._drive(0., 0., scan.heading, yaw, rate)
            self.last_motion = False
            if not observation or not scan.ready(now):
                return STOP
            if scan.advance():
                return self._drive(0., 0., scan.heading, yaw, rate)
            self._enter("turn_to_patrol", now)
            return STOP
        return self._patrol_step(now, yaw, rate, observation, sonar_m)

    def _patrol_step(self, now, yaw, rate, fresh, sonar_m=None):
        starting = self.phase == "turn_to_patrol"
        if self._state_timed_out(now) or (not starting and now - self.since + 1e-9 >= patrol.LEG_S):
            return self._resume_patrol_scan(now)
        route = self.patrol
        walls = self._wall_offsets(yaw)
        if starting:
            if route.heading is None:
                if not fresh:
                    return STOP
                route.walls.update(walls)
                if not route.choose(yaw):
                    return self._resume_patrol_scan(now)
                return STOP
            if self.diagnostics is not None:
                self.diagnostics.turn(yaw, route.heading, math.degrees(.09))
            if not route.settled(now, yaw, rate):
                return self._drive(0., 0., route.heading, yaw, rate)
            self.last_motion = False
            if not fresh or not route.observed_long_enough(now):
                return STOP
            route.observe(walls, yaw, sonar_m)

        # Use live evidence even on an IMU/sonar tick with no new camera frame.
        obstruction = (getattr(self.vision, "home_wall_fills_view", False) is True
                       or any(.11 < d.forward < .40 and abs(d.lateral) < .17 for d in self.disks))
        clear = patrol.clear_to_drive(sonar_m, walls.get(route.direction), self.wall,
                                      getattr(self.vision, "patrol_floor_clear", False) is True,
                                      starting=starting)
        if obstruction or not clear:
            route.blocked()
            if not starting:
                self._enter("turn_to_patrol", now)
            return STOP
        if starting:
            if route.direction in patrol.SIDES:
                route.preferred_side = route.direction
            # The first forward command starts the one-second clock.
            self._enter("patrol_forward", now)
        return self._drive(patrol.SPEED_M_S, 0., route.heading, yaw, rate)

    def _resume_patrol_scan(self, now):
        self.patrol.next_scan()
        self._enter("scan", now)
        return STOP

    def _state_timed_out(self, now):
        return now - self.since >= self.state_timeouts[self.phase][0]

    def stall_retry_deadline(self):
        if self.phase in HOME_PUSH_PHASES:
            return self.push_started_at + self.push_timeout_s
        return self.orbit_started_s + self.orbit_timeout_s

    def resume_stalled_action(self, now, backoff_s):
        self.stall_boost_phase = self.phase
        self.stall_boost_until = min(now + self.opening["timing_stall_boost"], self.stall_retry_deadline())
        self.still_reference = None
        if self.phase in HOME_PUSH_PHASES:
            self.home_crowd = self.home_finish_observation = self.home_finish_impact = None

    def _retry_stalled_action(self, now, yaw, method):
        if self.recovery is not None:
            self.exception_monitor.signal("ACTION_STALLED", method=method)
            return self._respond(now, yaw)

    def stall_full_power(self, now):
        active = self.recovery.active if self.recovery is not None else None
        if active is not None:
            return active.phase == "reverse_to_retry" and now < min(active.end, active.deadline)
        return self.phase == self.stall_boost_phase and now < self.stall_boost_until

    def _orbit_readout(self, target):
        self.orbit_reading = dict(distance=math.hypot(target.forward, target.lateral),
                                  bearing=math.degrees(math.atan2(target.lateral, target.forward)))

    def _place(self, now, yaw, rate, fresh, contact, *, wall_blocked=False):
        timed_out = now >= self.orbit_started_s + self.orbit_timeout_s
        lost = now - self.last_seen > .65
        if lost and self.exception_monitor is not None:
            self.exception_monitor.signal("TARGET_LOST", missing_s=now - self.last_seen)
            if (command := self._respond(now, yaw)) is not None:
                return command
        if (contact and wall_blocked and self.phase == "orbit_behind_piece"
                and not self.reversed_orbit and not lost and not timed_out):
            bearing = math.atan2(self.lock.lateral, self.lock.forward)
            short_arc_error = wrap(yaw + bearing - self.push_yaw)
            self.orbit_direction = 1 if short_arc_error >= 0 else -1
            self.reversed_orbit = True
            self._enter("orbit_behind_piece", now)
        elif lost or contact or timed_out:
            self._start_search(now, yaw)
            return self._search(now, yaw, rate, None)
        if now - self.last_seen > .26:
            self.last_motion = False
            self.orbit_forward = 0.
            return STOP
        command, aligned = orbit_command(
            self.lock, yaw, self.push_yaw,
            direction=self.orbit_direction if self.reversed_orbit else None,
            reference_radius=self.orbit_radius, pid=self.orbit_pid, now=now, tangent_limit=self.orbit_tangent_m_s,
            turn_limit=self.orbit_turn_rad_s, require_radius=False)
        self._orbit_readout(self.lock)
        if fresh:
            self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        if self.aligned_frames >= 2:
            self._start_home_push(now)
            return STOP
        forward, lateral, turn = command
        self.orbit_forward = forward
        self.last_motion = math.hypot(forward, lateral) > .04 or abs(turn) > .25
        return motor_action((forward, lateral), turn)

    def _observe_delivery(self, now, yaw):
        if self.phase in HOME_PUSH_PHASES and self.delivery_track is not None:
            disk, last_yaw, team, points, _ = self.delivery_track
            current = self._match_observation(disk, last_yaw, team, points, yaw)
            if current is not None:
                self.delivery_track = (current, yaw, current.team if team is None else team, points, now)

    def _delivery_reference(self):
        if self.delivery_track is not None:
            return self.delivery_track[0], self.delivery_track[4]
        return super()._delivery_reference()

    def _push_home(self, now, yaw, rate, impact=None, *, search_motion=None):
        elapsed = now - self.push_started_at
        if self.solo_collection and elapsed >= self.push_timeout_s:
            self.push_result = dict(reason="timeout", time_s=now)
            self._enter("reverse_after_push", now)
            return self._drive(-.17, 0., HOME, yaw, rate)
        if self.solo_collection and self.phase == "push_into_goal":
            goal = self.goals.get(self.team)
            if goal is None or isinstance(self.vision.goal_contradiction, dict):
                return self._push_back_toward_home(now, yaw, rate)
            lateral = self._home_alignment(0.)
            near_back = goal.far is not None and goal.far < .35 and abs(goal.lateral) < .12
            return self._drive(self._home_speed(.16 if near_back else .28, lateral), lateral, HOME, yaw, rate)
        if not self.solo_collection and self.phase == "push_into_goal" and self.goal_entry_seen and .6 <= elapsed < self.push_timeout_s:
            command = self._confirm_home_end(now, yaw, rate, impact)
            if command is not None:
                return command
        return super()._push_home(now, yaw, rate, search_motion=search_motion)

    def _confirm_home_end(self, now, yaw, rate, impact):
        walls = self._wall_offsets(yaw)
        end = walls.get((0, -1))
        if end is None and self.solo_collection and isinstance(self.vision.own_end_range, (int, float)):
            end = self.vision.own_end_range
        source = "wall_seam"
        paint = getattr(self.vision, "home_finish_paint", False) is True
        geometry = self.vision.end_geometry[-1]
        contradiction = isinstance(self.vision.goal_contradiction, dict)
        confirmed_zone = (self.goal_entry_seen or paint or geometry.goal_seen is True) and not contradiction
        wall_only = (self.solo_collection and self.home_confirmation_done and not confirmed_zone
                     and end is not None and 0. < end <= HOME_FINISH_END_RANGE_M)
        if not confirmed_zone and not wall_only:
            self.home_finish_observation = self.home_finish_impact = None
            return None
        # The rear edge of the fitted goal is another visual depth cue.
        if end is None:
            if geometry.goal_seen is True:
                end, source = geometry.end, "goal_geometry"
        self.home_finish_range = end

        center = self._home_center_offset(yaw, walls)
        aligned = abs(wrap(yaw - HOME)) <= .18 and abs(rate) <= .25
        if not aligned or not isinstance(end, (int, float)) or not 0. < end <= HOME_FINISH_ASSISTED_RANGE_M:
            self.home_finish_observation = None
            self.home_finish_impact = None
            return None
        if not wall_only and center is not None and abs(center) > HOME_FINISH_CENTER_TOLERANCE_M:
            self.home_finish_observation = None
            self.home_finish_impact = None
            return self._drive(0., math.cos(yaw) * self._center_home(center), HOME, yaw, rate)

        if impact is not None and self.forward_commanded:
            self.home_finish_impact = now, impact
        assisted = (self.home_finish_impact is not None
                    and now - self.home_finish_impact[0] <= HOME_FINISH_IMPACT_HOLD_S)
        limit = HOME_FINISH_ASSISTED_RANGE_M if assisted else HOME_FINISH_END_RANGE_M
        if end > limit or self.stamp is None:
            self.home_finish_observation = None
            return None
        previous = self.home_finish_observation
        if previous is None or abs(end - previous[1]) > HOME_FINISH_RANGE_DRIFT_M:
            self.home_finish_observation = (self.stamp, end)
            return STOP
        if self.stamp - previous[0] < HOME_FINISH_SETTLE_S:
            return STOP

        result = dict(reason="wall_end_goal_unconfirmed" if wall_only else "visual_end_reached",
                      time_s=now, end_range_m=end,
                      center_offset_m=center, depth_source=source, near_goal_paint=paint)
        if assisted:
            result["impact_min_m_s2"] = self.home_finish_impact[1].min_m_s2
        self.push_result = result
        self._enter("reverse_after_push", now)
        return self._drive(-.22, 0., HOME, yaw, rate)

    def _ultrasonic_home_end(self, now, obs):
        occupancy = getattr(self.vision, "push_occupancy", None)
        distance = obs.get("ultrasonic_mm")
        if (not self._pushing_or_observing() or not obs.get("ultrasonic_available")
                or not isinstance(occupancy, dict) or occupancy["combined"] <= .50
                or occupancy["pieces"] > .40
                or (distance is not None and not 0. < distance <= 170)):
            return None
        self.push_result = dict(reason="ultrasonic_and_occupancy", time_s=now,
                                ultrasonic_mm=distance, entry_confirmed=self.goal_entry_seen, **occupancy)
        self._enter("reverse_after_push", now)
        return STOP

    def _pushing_or_observing(self):
        # A planned stop preserves only the context of an ongoing forward push.
        # The motor log, accelerometer and stall detector still see a real stop.
        return self.forward_commanded or (self.push_view is not None and self.push_view.from_forward)

    def _confirm_crowded_home(self, now, yaw, rate):
        """Recognize an obstructed delivery from occupancy and visual motion."""
        occupancy = getattr(self.vision, "push_occupancy", None)
        end = self._wall_offsets(yaw).get((0, -1))
        near_seam = getattr(self.vision, "crowded_end_range", None)
        depth_source = "wall_seam" if end is not None else "floor_flow"
        if isinstance(near_seam, float) and (end is None or end > near_seam + .06):
            end, depth_source = near_seam, "occluded_wall_seam"
        gap_range = getattr(self.vision, "crowded_gap_range", None)
        if isinstance(gap_range, float) and (end is None or end > gap_range + .06):
            end, depth_source = gap_range, "crowded_wall_gap"
        unconfirmed_limit = (HOME_CROWD_END_RANGE_M if depth_source == "crowded_wall_gap"
                             else HOME_CROWD_UNCONFIRMED_END_RANGE_M)
        entry_confirmed = self.goal_entry_seen
        if (not isinstance(occupancy, dict) or not self._pushing_or_observing()
                or abs(wrap(yaw-HOME)) > .32 or abs(rate) > .20
                or isinstance(self.vision.goal_contradiction, dict)
                or occupancy["pieces"] < HOME_CROWD_PIECE_SHARE
                or occupancy["combined"] < HOME_CROWD_OCCUPANCY
                or (end is not None and end > HOME_CROWD_END_RANGE_M)
                or (not entry_confirmed and (end is None or end > unconfirmed_limit))):
            self.home_crowd = None
            return None
        prior = self.home_crowd
        if prior is not None and self.stamp == prior[1]:
            return None
        flow = self.diagnostics.floor_velocity_m_s if self.diagnostics is not None else None
        if flow is not None and abs(flow) > .035:
            self.home_crowd = None
            return None
        # Wall range is independent of chess pieces sliding with the blade.
        # When the seam is hidden, require measured floor flow instead.
        if end is None and flow is None:
            self.home_crowd = None
            return None
        if (prior is None or self.stamp - prior[1] > .35 or abs(wrap(yaw-prior[2])) > .07
                or (end is None) != (prior[3] is None)
                or (end is not None and (abs(end-prior[3]) > HOME_CROWD_RANGE_CHANGE_M
                                         or abs(end-prior[4]) > HOME_CROWD_RANGE_CHANGE_M))):
            self.home_crowd = (self.stamp, self.stamp, yaw, end, end)
            return None
        self.home_crowd = (prior[0], self.stamp, prior[2], prior[3], end)
        if self.stamp - prior[0] + 1e-9 < HOME_CROWD_STALL_S:
            return None
        if self.solo_collection:
            geometry = self.vision.end_geometry[-1]
            goal_evidence = (getattr(self.vision, "home_finish_paint", False) is True or geometry.goal_seen is True
                             or (entry_confirmed and end is None))
            near_unconfirmed_end = ((self.home_confirmation_done or depth_source == "crowded_wall_gap")
                                    and end is not None and 0. < end <= unconfirmed_limit)
            if goal_evidence or near_unconfirmed_end:
                reason = "visual_crowded_end" if goal_evidence else "crowded_end_goal_unconfirmed"
                self.push_result = dict(reason=reason, time_s=now, end_range_m=end,
                                        entry_confirmed=entry_confirmed, depth_source=depth_source, **occupancy)
                self._enter("reverse_after_push", now)
                return self._drive(-.22, 0., HOME, yaw, rate)
        if (command := self._retry_stalled_action(now, yaw, "crowded_goal_no_motion")) is not None:
            return command
        self.push_result = dict(reason="crowded_goal_blocked", time_s=now, end_range_m=end,
                                entry_confirmed=entry_confirmed, depth_source=depth_source, **occupancy)
        if entry_confirmed:
            self._enter("reverse_after_push", now)
            return self._drive(-.22, 0., HOME, yaw, rate)
        self._enter("back_off_wall", now)
        return self._drive(-BACK_UP_M_S, 0., HOME, yaw, rate)

    def _protect_home_pile(self, now, yaw, fresh):
        if not fresh:
            return STOP if self.home_protect_pending else None
        walls = self._wall_offsets(yaw)
        end = walls.get((0, -1))
        goal = self.goals.get(self.team)
        offset = None
        if (goal is not None and -.07 <= goal.forward <= .15
                and end is not None and end <= HOME_CROWD_END_RANGE_M
                and not isinstance(self.vision.goal_contradiction, dict)):
            self.home_protect_seen = now
            offset = self._home_center_offset(yaw, walls)
        scored_close = sum(.10 <= d.forward <= HOME_PROTECT_PIECE_RANGE_M
                           and abs(d.lateral) <= .17 for d in self._home_excluded())
        occupancy = getattr(self.vision, "push_occupancy", None)
        crowded = (isinstance(occupancy, dict) and occupancy["pieces"] >= HOME_CROWD_PIECE_SHARE
                   and occupancy["combined"] >= HOME_CROWD_OCCUPANCY)
        recent = self.home_protect_seen is not None and now - self.home_protect_seen <= HOME_PROTECT_GOAL_MEMORY_S
        side_pressure = offset is not None and abs(offset) >= HOME_PROTECT_OFFSET_M and scored_close >= 2
        crowded_near_end = end is not None and end <= HOME_FINISH_APPROACH_RANGE_M and crowded
        threatened = recent and (side_pressure or crowded_near_end)
        if not threatened:
            self.home_protect_pending = False
            return None
        if not self.home_protect_pending:
            self.home_protect_pending = True
            return STOP
        self.home_protect_pending = False
        self.protected_retreat_heading = yaw
        self.push_result = dict(reason="protect_scored_pile", time_s=now, end_range_m=end,
                                center_offset_m=offset, scored_nearby=scored_close)
        if self.recovery is not None and self.recovery.active is not None:
            self.recovery.finish(self, now, "interrupted", "protect_scored_pile")
        self._enter("reverse_after_push", now)
        return STOP

    def _begin_scan(self, now):
        # Deep delivery uses this when it loses the target before establishing possession.
        if self.phase in self.HOME_PUSH_PHASES and self.exception_monitor is not None:
            self.exception_monitor.signal("TARGET_LOST", missing_s=now - self.last_seen)
        self._start_search(now, self.current_yaw)

    def _observe_target_zone(self, disk):
        confirmed = getattr(self.vision, "confirmed", ())
        self.diagnostics.target_zone(self.phase, disk, self.team, self.opponent,
                                     self.goals, self.in_goals,
                                     confirmed if isinstance(confirmed, tuple) else ())

    def _observe_scene(self, stamp, yaw, image):
        diagnostic = self.diagnostics
        count = getattr(self.vision, "detection_count", None)
        diagnostic.detection_count(self.phase, count if type(count) is int else len(self.disks))
        diagnostic.motion(self.phase, stamp, yaw, image, self.disks, self.vision, self.lock)
        if self.sim_vehicle_deadlock:
            diagnostic.vehicle_deadlock(stamp, yaw, image, phase=self.phase, wall_m=self.wall)
        near_end = diagnostic.wall_approach
        checking_wall_stop = (self.phase in HOME_PUSH_PHASES and near_end is not None
                              and stamp - near_end[0] <= diagnostic.cfg["wall_stall_context_s"]
                              and abs(wrap(yaw - near_end[1])) <= diagnostic.cfg["wall_stall_yaw_change_rad"])
        if not checking_wall_stop and (self.sim_vehicle_deadlock or self.phase in STALL_RETRY_PHASES):
            if self.recovery is None or self.recovery.active is None:
                diagnostic.check_blocked_motion(stamp, yaw, image, retry_action=self.phase in STALL_RETRY_PHASES)
        if self.phase in self.HOME_PUSH_PHASES:
            diagnostic.score_zone(getattr(self.vision, "goal_contradiction", None))
        if self.phase == "reverse_after_push" and self.push_result and self.push_result["reason"] == "visual_end_reached":
            diagnostic.push_result(self._match_locked(yaw), self.goals.get(self.team))

    def _search_scan(self, yaw):
        if self.search_scan is None:
            turns = 12  # Start at the current heading, then take twelve 30-degree steps.
            self.search_scan = StepScan(yaw, (self.search_direction * step for step in range(turns + 1)),
                                        dwell_s=self.scan_dwell_s)
        return self.search_scan

    def _scan_candidate(self, yaw):
        candidate = self._candidate(yaw)
        if candidate is not None:
            return candidate
        # A valid projected box can start Approach outside the usual ranking range.
        scored = self._search_excluded(yaw)
        return westernmost_target([disk for disk in self.disks if disk not in scored], yaw)

    def _aim_at_detected_box(self, now, yaw):
        boxes = getattr(self.vision, "unprojected_boxes", None)
        if not isinstance(boxes, list) or not boxes:
            return False
        bearings = (self.vision.box_bearing(box) for box in boxes)
        reference = self.approach_image_heading
        bearing = min(bearings, key=abs if reference is None else lambda b: abs(wrap(yaw + b - reference)))
        self.approach_image_heading = wrap(yaw + bearing)
        self.last_seen = now
        return True

    def _seek_target(self, now, yaw, rate, fresh, *, sonar_m=None):
        if self.phase == "leave_goal_area":
            return self._leave_home(now, yaw, rate)
        target = None
        if fresh:
            target = self._scan_candidate(yaw)
            if target is None and self._aim_at_detected_box(now, yaw):
                self.lock = None
                self._enter("approach_target", now)
                return STOP
            if self.phase == "scan" and target is None:
                scan = self._search_scan(yaw)
                if scan.stopped(now, yaw, rate) and scan.ready(now):
                    self.patrol.observe(self._wall_offsets(yaw), yaw, sonar_m)
        return self._search(now, yaw, rate, target, observation=fresh, sonar_m=sonar_m)

    def video_overlay(self):
        overlay = super().video_overlay()
        if self.phase in self.exception_profile["recovery"]["durations_s"] and self.lock is not None and self.stamp - self.last_seen <= .26:
            overlay["target"] = dict(pixel=self.lock.pixel)
        overlay["flowchart"] = True
        active = self.recovery.active if self.recovery is not None else None
        if active is not None:
            overlay["recovery_phase"] = active.phase.upper()
        overlay["clock_stage"] = stage(self.now) if self.timed_strategy else "STANDARD"
        if self.intent is not None:
            overlay["intent"] = self.intent.intent
            overlay["target_eta_s"] = round(self.intent.seconds,1)
        if self.stamp is not None:
            overlay["home_goal_excluded"] = len(self.in_goals.get(self.team, ()))
        if self.target_occluded and self.phase in ("approach_target", "orbit_behind_piece") and self.last_seen < self.stamp:
            overlay.pop("target", None)
        if self.vehicle_rejected:
            overlay["vehicle_rejected_boxes"] = self.vehicle_rejected
        if self.blade_rejected:
            overlay["blade_rejected_boxes"] = self.blade_rejected
        if (self.phase == "approach_target" and not self.target_occluded
                and self.lock is not None and self.stamp - self.last_seen <= .26):
            overlay["target"] = dict(pixel=self.lock.pixel)
        if self.phase == "orbit_behind_piece" and self.reversed_orbit:
            overlay["orbit_retry"] = True
        if self.phase in ("turn_to_patrol", "patrol_forward"):
            overlay["patrol"] = dict(heading_deg=None if self.patrol.heading is None else math.degrees(self.patrol.heading),
                                     driving_s=self.now - self.since if self.phase == "patrol_forward" else 0.)
        return overlay

    def _remember_command(self, action):
        if (self.phase != "orbit_behind_piece" or not any(action["motor_pwm"])
                or (self.recovery is not None and self.recovery.active is not None)):
            self.orbit_yaw.samples.clear()
        elif not self.orbit_yaw.samples:
            self.orbit_yaw.add(self.now, self.current_yaw)
        return super()._remember_command(action)

    def _finish_blocked_orbit(self, now, yaw, rate):
        if self.phase == "drive_before_turn":
            if now - self.since < FALLBACK_FORWARD_S - 1e-9:
                return self._drive(FALLBACK_FORWARD_M_S, 0., self.fallback_heading, yaw, rate)
            self._enter("turn_to_goal_180", now)
        if abs(wrap(HOME - yaw)) <= math.radians(5.) + 1e-9 and abs(rate) <= .25:
            self._start_home_push(now)
            # The original target is usually outside the image after the turn.
            self.home_near = True
            return STOP
        if self._state_timed_out(now):
            self._start_search(now, yaw)
            return STOP
        return self._drive(0., 0., HOME, yaw, rate)

    def _observe_push(self, obs, action):
        view = self.push_view
        now = obs["time_s"]
        if not self._valid_recovery_frame:
            view.invalidate()
            return action
        if (now - self.push_started_at >= self.push_timeout_s
                or (self.recovery is not None and self.recovery.active is not None)):
            view.clear()
            return action
        yaw = obs["yaw_from_start_rad"]
        view.update(now, obs["image_time_s"], self.forward_commanded, yaw,
                    self.goals.get(self.team), self.vision, obs["rgb"], self.team)
        if view.observing:
            self.steering_request = None
            self.last_motion = False
            return STOP
        request = self.steering_request
        if (view.slope is None or request is None or request[0] is not action
                or request[1].forward <= 0. or abs(wrap(HOME - yaw)) > .20):
            return action
        # Change the direction of translation, leaving the IMU heading loop intact.
        target = request[1]
        lateral = max(-RETURN_CENTER_MAX_M_S, min(RETURN_CENTER_MAX_M_S, target.forward * view.slope))
        return self._steer(replace(target, lateral=lateral), yaw, obs["gyro_z_rad_s"])

    def act(self, obs):
        self.steering_request = None
        self.orbit_reading = None
        action = self._act(obs)
        if self.recovery is not None:
            replacement = self._respond(obs["time_s"], obs["yaw_from_start_rad"],
                                        allow_action=self._valid_recovery_frame)
            if replacement is not None:
                action = replacement
        if self.push_view is not None:
            action = self._observe_push(obs, action)
        if self.diagnostics is not None:
            self.diagnostics.record_command(obs["time_s"], action["motor_pwm"])
        if (self.target_image_association and self._valid_recovery_frame and self.lock is not None
                and self.target_gray is not None and self.last_seen == obs["time_s"]
                and (box := self.vision.disk_boxes.get(self.lock)) is not None):
            self.target_image = TargetImage.capture(self.lock, self.stamp, self.target_gray, box)
        return self._remember_command(action)

    def _reject_vehicle_targets(self, image, yaw):
        chassis = close_vehicle_mask(image)
        blade = orange_blade_mask(image)
        boxes = self.vision.disk_boxes
        chassis_boxes = {d for d in self.disks if d in boxes and box_on_vehicle(chassis, boxes[d], image.shape)}
        blade_boxes = {d for d in self.disks if d in boxes and box_on_blade(blade, boxes[d], image.shape)}
        rejected = chassis_boxes | blade_boxes
        pending = getattr(self.vision, "unprojected_boxes", None)
        if isinstance(pending, list):
            pending[:] = [box for box in pending if not box_on_vehicle(chassis, box, image.shape)
                          and not box_on_blade(blade, box, image.shape)]
        self.vehicle_rejected = len(rejected)
        self.blade_rejected = len(blade_boxes)
        if rejected:
            self.disks = tuple(d for d in self.disks if d not in rejected)
            self.in_goals = {side: tuple(d for d in pieces if d not in rejected)
                             for side, pieces in self.in_goals.items()}
        self.target_occluded = False
        if self.phase not in ("approach_target", "orbit_behind_piece") or self.lock is None:
            return
        if self.lock in rejected:
            self.target_occluded = True
        elif self.target_image is not None and self.target_image.disk is self.lock:
            track = self.target_image
            focal, center = self.vision.intrinsics[0, (0, 2)]
            x0, y0, x1, y1 = track.box
            old_center = (x0 + x1) / 2
            angle = math.atan2(old_center - center, focal) + wrap(yaw - self.lock_yaw)
            if abs(angle) < 1.5:
                shift = center + focal * math.tan(angle) - old_center
                expected = (x0 + shift, y0, x1 + shift, y1)
                self.target_occluded = (box_on_vehicle(chassis, expected, image.shape)
                                        or box_on_blade(blade, expected, image.shape))

    def _respond(self, now, yaw, *, allow_action=True):
        if self.recovery is None:
            return None
        self.exception_monitor.synchronize()
        reports = self.exception_monitor.drain()
        self.exception_reports.extend(reports)
        return self.recovery.process(self, reports, now, yaw, allow_action=allow_action)

    def drain_exception_tick(self):
        reports, self.exception_reports = self.exception_reports, []
        return reports, self.recovery.logs()

    def _act(self, obs):
        now, yaw, rate = obs["time_s"], obs["yaw_from_start_rad"], obs["gyro_z_rad_s"]
        self.now = now
        self.control_interval_s = obs.get("dt_s", .10)
        self.current_yaw = yaw
        self._valid_recovery_frame = False
        if self.reset_id != obs["reset_id"]:
            first_start = self.reset_id is None
            self.reset_id = obs["reset_id"]
            self.forward_commanded = False
            self.vision.reset()
            self.stamp = None
            self.lock_floor_frame = None
            self.lock_floor_steps.clear()
            self.target_image = self.target_gray = None
            self.target_occluded = False
            self.vehicle_rejected = 0
            self.blade_rejected = 0
            self.delivery_track = None
            self.impact_samples.clear()
            self.impact_startup_samples = 0
            self.failed_end_lock = None
            self.home_protect_seen = None
            self.home_protect_pending = False
            self.protected_retreat_heading = None
            self.still_reference, self.last_motion = None, False
            if self.recovery is not None:
                self.recovery.reset(self, now)
            if self.diagnostics is not None:
                self.diagnostics.reset()
            if first_start:
                self.opening_collection = self.solo_collection
                self.lock = None
                self._enter("drive_from_start", now, reset_monitor=True)
            else:
                self._start_search(now, yaw, reset_monitor=True)
        stamp = obs["image_time_s"]
        if now >= MATCH_SECONDS or stamp is None or obs["rgb"] is None or now - stamp > .35:
            self.last_motion, self.still_reference = False, None
            return STOP
        self._valid_recovery_frame = True
        if self.phase == "orbit_behind_piece" and self.orbit_yaw.samples:
            for stamp_s, angle in obs.get("yaw_samples", ()):
                if stamp_s <= now:
                    self.orbit_yaw.add(stamp_s, angle)
            self.orbit_yaw.add(now, yaw)
        fresh = stamp != self.stamp
        if fresh:
            if self.deadlock_escape_experiment:
                self.escape_rgb = obs["rgb"]
            self.stamp = stamp
            if self.target_image_association:
                self.target_gray = cv2.cvtColor(obs["rgb"], cv2.COLOR_RGB2GRAY)
            self.disks, self.goals, self.in_goals, _, self.wall = self.vision.inspect(
                obs["rgb"], self.team, debug=self.video_debug, wide_detection=True, fill_own_goal=True,
                start_yaw=yaw)
            if self.sim_vehicle_deadlock and self.phase != "drive_from_start":
                self._reject_vehicle_targets(obs["rgb"], yaw)
            else:
                self.target_occluded = False
                self.vehicle_rejected = 0
                self.blade_rejected = 0
            if self.image_motion_lock or self.sim_vehicle_deadlock:
                self._observe_lock_motion(obs["rgb"], stamp, now, yaw)
            if self.video_debug:
                self.vision.paint_lines["field_boundary"] = self.vision.wall_lines(yaw)
            if self.diagnostics is not None:
                self._observe_scene(stamp, yaw, obs["rgb"])
            self._observe_delivery(now, yaw)
            if self.phase in self.HOME_PUSH_PHASES or self.phase == "orbit_behind_piece":
                tracked = self._reassociate(now, yaw)
                if self.diagnostics is not None and self.phase.startswith("orbit"):
                    self._observe_target_zone(tracked)
        samples = obs.get("accel_x_m_s2", ())
        braking_pulse = self._braking_pulse(samples)
        impact = braking_pulse is not None
        if impact:
            self.last_impact = dict(time=now, phase=self.phase, peak=-braking_pulse.min_m_s2,
                                    mean=-braking_pulse.mean_m_s2, median=-braking_pulse.median_m_s2)
        entrance_hold = None
        if self.phase in self.HOME_PUSH_PHASES:
            if self.ultrasonic_push_finish and fresh:
                if (finish := self._ultrasonic_home_end(now, obs)) is not None:
                    return finish
            if (not self.ultrasonic_push_finish and fresh and self._pushing_or_observing()
                    and getattr(self.vision, "home_wall_fills_view", False) is True
                    and abs(wrap(yaw - HOME)) <= .18 and abs(rate) <= .25
                    and not isinstance(self.vision.goal_contradiction, dict)
                    and (self.recovery is None or self.recovery.active is None)):
                self.push_result = dict(reason="wall_fills_view", time_s=now,
                                        entry_confirmed=self.goal_entry_seen)
                self._enter("reverse_after_push", now)
                return STOP
            protection = self._protect_home_pile(now, yaw, fresh)
            if protection is not None:
                return protection
            if (self.solo_collection
                    and (self.recovery is None or self.recovery.active is None)
                    and now - self.push_started_at < self.push_timeout_s):
                gap_visible = (not self.ultrasonic_push_finish
                               and isinstance(getattr(self.vision, "crowded_gap_range", None), float))
                if gap_visible and fresh and now - self.push_started_at >= .6:
                    if (finish := self._confirm_crowded_home(now, yaw, rate)) is not None:
                        return finish
                if not gap_visible or self.home_crowd is None:
                    entrance_hold = self._confirm_home_entrance_once(yaw)
                if not self.ultrasonic_push_finish and self.home_confirmation_done and now - self.push_started_at >= .6:
                    if (finish := self._confirm_home_end(now, yaw, rate, braking_pulse)) is not None:
                        return finish
                    if fresh and not gap_visible and (finish := self._confirm_crowded_home(now, yaw, rate)) is not None:
                        return finish
        if self.phase in self.HOME_PUSH_PHASES and self.diagnostics is not None:
            self.diagnostics.wall_push(now, yaw, rate, obs["rgb"], fresh, self.wall,
                                       samples, braking_pulse, self.vision,
                                       push_observing=self.push_view is not None and self.push_view.observing)
        if entrance_hold is not None:
            return entrance_hold
        if self.phase.startswith("orbit") and now >= self.orbit_started_s + self.orbit_timeout_s:
            if self.recovery is not None and self.recovery.active is not None:
                self.recovery.finish(self, now, "abandoned", "original_deadline_expired")
            self._start_search(now, yaw)
            return STOP
        if self.recovery is not None:
            if (command := self._respond(now, yaw)) is not None:
                return command
            if self.recovery.active is not None:
                return self.recovery.step(self, now, yaw, rate, fresh)
        if (fresh and self.phase.startswith("orbit")
                and self.lock in self.in_goals.get(self.team, ())):
            self._start_search(now, yaw)
        if self.phase in ("drive_before_turn", "turn_to_goal_180"):
            return self._finish_blocked_orbit(now, yaw, rate)
        if self.phase == "drive_from_start":
            if now - self.since < self.opening["seconds"]:
                error = wrap(-yaw)
                dt = min(.20, max(0., now - self.opening_pid_time))
                self.opening_pid_time = now
                integral = max(-.5, min(.5, self.opening_integral + error * dt))
                turn = self.opening["kp"] * error + self.opening["ki"] * integral - self.opening["kd"] * rate
                if abs(turn) < 1.6 or turn * error < 0:
                    self.opening_integral = integral
                target = HeadingDrive(self.opening["speed"], 0., 0., self.opening["kp"],
                                      self.opening["kd"], bias=self.opening["ki"] * integral)
                action = self._steer(target, yaw, rate)
                self.last_motion = True
                return action
            if self.diagnostics is not None:
                self.diagnostics.opening_complete()
                if (command := self._respond(now, yaw)) is not None:
                    return command
            self._enter("turn_left_90", now)
        if self.phase == "turn_left_90":
            if self.diagnostics is not None:
                self.diagnostics.turn(yaw, OPENING_LEFT_HEADING, OPENING_LEFT_TOLERANCE_DEG)
            error = wrap(OPENING_LEFT_HEADING - yaw)
            if (abs(error) <= math.radians(OPENING_LEFT_TOLERANCE_DEG) + 1e-9
                    or self._state_timed_out(now)):
                self.last_motion = False
                self._start_search(now, yaw)
                return STOP
            target = HeadingDrive(0., 0., OPENING_LEFT_HEADING, OPENING_LEFT_KP,
                                  OPENING_LEFT_KD, OPENING_LEFT_MAX_RAD_S,
                                  brake_band=math.radians(OPENING_LEFT_TOLERANCE_DEG))
            return self._steer(target, yaw, rate)
        if self.phase in ("leave_goal_area", "scan", "turn_to_patrol", "patrol_forward"):
            return self._seek_target(now, yaw, rate, fresh, sonar_m=patrol.sonar_distance(obs))
        if self.phase == "approach_target":
            return self._approach(now, yaw, rate, fresh=fresh)
        if self.phase.startswith("orbit"):
            if self.target_occluded and self.last_seen < self.stamp:
                if now - self.last_seen > .45:
                    return self._begin_relock_search(now, yaw, rate)
                return STOP
            near_wall = self.wall is not None and self.wall < .28
            stalled = fresh and self._stalled(now, yaw, obs["rgb"])
            if stalled and (command := self._retry_stalled_action(now, yaw, "orbit_no_motion")) is not None:
                return command
            if self.orbit_yaw.triggered:
                self.fallback_heading = yaw
                self.fallback_span_deg = math.degrees(self.orbit_yaw.span)
                self._enter("drive_before_turn", now)
                return self._finish_blocked_orbit(now, yaw, rate)
            wall_impact = near_wall and impact and self.last_motion
            contact = now - self.since >= .45 and (stalled or wall_impact)
            wall_blocked = near_wall and self.orbit_forward > .025 and (wall_impact or stalled)
            return self._place(now, yaw, rate, fresh, contact, wall_blocked=wall_blocked)
        if self.phase == "back_off_wall":
            if now - self.since < self.travel_seconds(self.opening["timing_backup"], -BACK_UP_M_S):
                return self._drive(-BACK_UP_M_S, 0., HOME, yaw, rate)
            self._start_search(now, yaw, leaving_home=True)
            return self._search(now, yaw, rate, None)
        if self.phase in self.HOME_PUSH_PHASES:
            elapsed = now - self.push_started_at
            if (not self.solo_collection and self.home_wall_look_since is not None and self.phase == "push_toward_goal"
                    and elapsed < self.push_timeout_s):
                if (look := self._look_for_home_wall(now, yaw, rate, fresh)) is not None:
                    return look
            goal = self.goals.get(self.team)
            goal_unconfirmed = goal is None or isinstance(self.vision.goal_contradiction, dict)
            aligned_goal = not self.solo_collection or (
                self.home_confirmation_done and not goal_unconfirmed and abs(wrap(yaw - HOME)) <= .20)
            entrance_confirmed = self.goal_entry_seen or (aligned_goal and self._at_home_entry(goal))
            if (self.phase != "push_into_goal" and entrance_confirmed and aligned_goal
                    and elapsed < self.push_timeout_s):
                self.goal_entry_seen = True
                self._enter("push_into_goal", now)
            if (not self.solo_collection and fresh and self.home_finish_observation is None
                    and .6 <= elapsed < self.push_timeout_s):
                if (command := self._confirm_crowded_home(now, yaw, rate)) is not None:
                    return command
            if self.diagnostics is not None:
                self.diagnostics.delivery(elapsed, entrance_confirmed)
                if self.since > self.push_started_at and elapsed >= self.push_timeout_s:
                    self.exception_monitor.signal("PUSH_TIMEOUT", delivery_elapsed_s=elapsed)
                if (command := self._respond(now, yaw)) is not None:
                    return command
            search_motion = None
            if self.phase != "push_into_goal" and elapsed < self.push_timeout_s:
                if self.solo_collection:
                    return self._push_back_toward_home(now, yaw, rate)
                search_motion = self._home_entry_motion(yaw)
                if not self.solo_collection and self.phase == "push_toward_goal" and search_motion is None:
                    if (look := self._look_for_home_wall(now, yaw, rate, fresh)) is not None:
                        return look
            return self._push_home(now, yaw, rate, braking_pulse, search_motion=search_motion)
        if self.phase == "reverse_after_push":
            if now - self.since < self.travel_seconds(self.opening["timing_retreat"], -.20):
                heading = self.protected_retreat_heading
                return self._drive(-.20, 0., HOME if heading is None else heading, yaw, rate)
            if self.diagnostics is not None:
                self.diagnostics.clearance(self.goals.get(self.team), self.disks)
                if (command := self._respond(now, yaw)) is not None:
                    return command
            self._start_search(now, yaw, leaving_home=True)
            return self._search(now, yaw, rate, None)
        raise RuntimeError(f"Unknown diagram phase {self.phase}")
