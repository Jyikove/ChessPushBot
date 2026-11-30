"""The diagram's search, visual approach, side push or orbit, and delivery loop."""
from dataclasses import replace
import math

from core import wrap
from chessbot.watchdog import ExceptionMonitor, load_profiles

from ..decision.routes import easternmost_target, opening_target, return_pickup
from ..decision.timed_routes import CLOSEOUT_FROM, COLLECT_UNTIL, choose, stage
from ..execution.drive import motor_action
from ..perception.orbit_vision import OPPONENT_REVIEW_RANGE_M
from ..settings import HOME_HEADING as HOME, MATCH_SECONDS, PUSH_TIMEOUT_S
from .diagnostics import FlowDiagnostics, HOME_PUSH_PHASES
from .orbit import orbit_command
from .orbit_policy import Policy as OrbitPolicy, SIDE, STOP
from .recovery import FlowRecovery

SEARCH_ADVANCE_S = 2.
SEARCH_TURN_RAD_S = 2.70
APPROACH_ORBIT_M = .42
MAX_TARGET_SWITCHES = 2
ORBIT_RADIUS_M = .30
ORBIT_TANGENT_M_S = .195
ORBIT_TURN_RAD_S = 1.30
ORBIT_TIMEOUT_S = 16.
OPENING_ADVANCE_S = 5.
OPENING_LEFT_HEADING = math.pi / 2
PICK_UP_ENTRY_PRIORITY_M = .55
BACK_UP_S = .65
BACK_UP_M_S = .17
# Simulation collision footprint from assets/robot/simulation.json.
REAR_OVERHANG_M = .1125
PUSHER_HALF_WIDTH_M = .145
PIECE_RADIUS_M = .0335
WALL_MARGIN_M = .02
EXTRACT_OFFSET_M = .085
EXTRACT_TIMEOUT_S = 10.
START_STRIP_EXTRACT_TIMEOUT_S = 15.
OWN_START_ROUTES = ("own_upper_start", "own_lower_start")
OPPONENT_START_LOOK_ROUTES = ("opponent_start_unknown", "opponent_end_unknown")
START_LOOK_ROUTES = ("own_start_unknown", *OPPONENT_START_LOOK_ROUTES)
START_STRIP_EXTRACT_ROUTES = (*OWN_START_ROUTES, "own_start_unknown")
EXTRACT_PUSH_S = 3.6
EXTRACT_CONTACT_FORWARD_M = .18
EXTRACT_CONTACT_ADVANCE_S = 1.2
EXTRACT_INWARD_TURN_RAD = .55
GOAL_SWEEP_M_S = .18
GOAL_SWEEP_TURN_RAD_S = .90
GOAL_SWEEP_MIN_S = 1.85
GOAL_SWEEP_STRAIGHT_LIMIT_S = 5.2
GOAL_SWEEP_CLEAR_CONFIRM_GRACE_S = .35
GOAL_SWEEP_TURN_LIMIT_S = 2.6
GOAL_SWEEP_LINE_MARGIN_M = .018
GOAL_SIDE_WALL_GAP_M = .70
EDGE_EXTRACT_ROUTES = ("upper_boundary", "lower_boundary")
OPPONENT_START_ARC_ROUTES = ("opponent_upper_start", "opponent_lower_start")
ARC_EXTRACT_ROUTES = (*EDGE_EXTRACT_ROUTES, *OPPONENT_START_ARC_ROUTES)
LONG_EXTRACT_ROUTES = (*START_STRIP_EXTRACT_ROUTES, *OPPONENT_START_ARC_ROUTES,
                       *OPPONENT_START_LOOK_ROUTES, "opponent_goal")
END_ARC_STAGE_DISTANCE_M = .36
END_ARC_RELEASE_DISTANCE_M = .48
EDGE_STANCE_WALL_MIN_M = .153
EDGE_STANCE_DISK_SIDE_M = .092
EDGE_APPROACH_M_S = .20
EDGE_TURN_RAD_S = 1.55
EDGE_CREEP_START_M = .31
EDGE_CREEP_STOP_M = .168
EDGE_TIGHT_CREEP_STOP_M = .145
EDGE_CREEP_M_S = .13
EDGE_CLEAR_PUSH_M_S = .16
EDGE_CLEAR_PUSH_S = 1.0
EDGE_RELOCK_REVERSE_M_S = .22
EDGE_RELOCK_REVERSE_S = .95
EDGE_OBSERVATION_WAIT_S = .75
EDGE_CAPTURE_RIM_M = .11
EDGE_CAPTURE_LATERAL_M = .087
UPPER_START_STOP_M = .010
UPPER_START_RANGE_MARGIN_M = .016
# Half of the mounted blade centerline from assets/robot/simulation.json.
UPPER_START_BLADE_PROFILE = ((.100, 0.), (.102, .047), (.107, .084), (.113, .111),
                             (.119, .126), (.132, .138), (.149, .143), (.169, .136))
UPPER_START_BLADE_HALF_THICKNESS_M = .0022
UPPER_START_BLADE_GAP_M = .07
UPPER_START_SHIFT_M_S = .18
UPPER_START_RECOVER_S = .65
UPPER_START_RELOCK_S = .60
UPPER_START_SWEEP_REMAINING_M = .065
UPPER_START_SWEEP_REFERENCE_S = .50
# Stance for sweeping the curved end of the blade across a corner piece.
UPPER_START_HOOK_END_CLEARANCE_M = .225
# Shorten the forward offset and allow the blade-width side clearance so a
# rail-side piece starts inside the sweep of the curved tip.
UPPER_START_HOOK_FORWARD_M = .160
UPPER_START_HOOK_LATERAL_M = .085
UPPER_START_HOOK_SIDE_CLEARANCE_M = .145
UPPER_START_HOOK_SHIFT_M_S = .10
UPPER_START_HOOK_CORNER_END_M = .11
UPPER_START_HOOK_NORTH_OFFSET_M = .12
LOWER_START_HOOK_CORNER_END_M = .16
LOWER_START_UNOBSERVED_HOOK_FORWARD_M = .145
LOWER_START_HOOK_APPROACH_M_S = .19
LOWER_START_APPROACH_M_S = .20
LOWER_START_TURN_RAD_S = 1.55
UPPER_START_PUSH_S = 4.8
START_PUSH_VIEW_WAIT_S = .80
UPPER_START_SETTLE_S = .20
UPPER_START_BACKOFF_S = .85
UPPER_START_BACKOFF_SETTLE_S = .20
UPPER_START_GOAL_CENTER_M = .20
UPPER_START_GOAL_CENTER_TOLERANCE_M = .015
# 300 mm from the far edge to the centerline, plus the loaded blade reach.
UPPER_START_GOAL_MIDPOINT_RANGE_M = .46
START_LOOK_ANGLE_RAD = 1.05
START_LOOK_FIRST_S = 1.45
START_LOOK_BOTH_S = 3.50
START_LOOK_NEAR_SIDE_M = .15
START_LOOK_RETURN_S = .90
START_REVIEW_RANGE_M = .44
START_REVIEW_ADVANCE_S = .90
START_REVIEW_SETTLE_S = .40
START_REVIEW_BACKOFF_S = .55
END_CHECK_SPEED_M_S = .19
END_CHECK_TIMEOUT_S = 4.2
END_CHECK_UNSEEN_FRONT_M = .49
HOME_CENTER_DEADBAND_M = .025
HOME_CENTER_MAX_M_S = .13
FIELD_HALF_DEPTH_M = 1.
HOME_WALL_LOOK_RAD = .58
HOME_WALL_LOOK_S = .9
HOME_WALL_HOLD_S = 4.5
HOME_WALL_HINT_S = .75
RETURN_CENTER_MAX_M_S = .10
RETURN_CENTER_GAIN = .62
RETURN_CENTER_FORWARD_M_S = .25

ACTION_BY_PHASE = {
    **dict.fromkeys(("opening_forward", "opening_left"), "opening"),
    **dict.fromkeys(("leave_home", "scan_half", "scan_full", "face_zero", "advance", "approach"),
                    "seek_and_approach_piece"),
    **dict.fromkeys(("orbit_home", "orbit_side", "side_extract"), "orbit_piece"),
    **dict.fromkeys(HOME_PUSH_PHASES | {"face_home", "back_up", "retreat"}, "deliver_home"),
    **dict.fromkeys(("side_push", "side_retreat"), "side_delivery"),
}


class Policy(OrbitPolicy):
    IN_PLACE_TURN_RAD_S = SEARCH_TURN_RAD_S
    HOME_PUSH_PHASES = HOME_PUSH_PHASES
    FIRST_HOME_PUSH_PHASE = "push_back"
    # A uniquely close geometric match can survive a noisy face classification.
    CLOSE_TRACK_MATCH_M = .085

    def __init__(self, setup):
        super().__init__(setup)
        self.start_field_yaw = setup.get("starting_yaw_rad", 0. if self.team == "A" else math.pi)
        self.departing_home = False
        self.timed_strategy = setup.get("timed_strategy", False)
        self.intent = None
        self.denial_exit_frames = 0
        self.exception_monitor = None
        self.state_timeouts = load_profiles()["flow"]["states"]
        self.diagnostics = None
        self.recovery = None
        self.exception_reports = []
        self.lock = None
        self.target_switches = 0
        self.home_wall_look_since = None
        self.home_wall_hint = None
        self.home_wall_hint_until = 0.
        self.home_wall_look_after = 0.
        self.control_interval_s = .10
        self.end_check_retry_at = 0.

    def start_exception_monitor(self, clock, *, handle_exceptions=False):
        monitor = ExceptionMonitor(load_profiles()["flow"], clock=clock, simulated=True)
        self.exception_monitor = monitor
        self.diagnostics = FlowDiagnostics(monitor)
        if handle_exceptions:
            self.recovery = FlowRecovery(monitor.profile)
        return monitor

    def _enter(self, phase, now, *, reset_monitor=False, action_override=None):
        previous = self.phase
        super()._enter(phase, now)
        if phase.startswith("orbit") and not previous.startswith("orbit"):
            self.orbit_started_s = now
            self.orbit_forward = 0.
            self.reversed_orbit = False
            self.orbit_boundary_reason = None
            self.orbit_boundary_frames = 0
            self.orbit_blocked_frames = 0
        if self.exception_monitor is not None:
            state_timeout = (max(.001, self.extract_deadline - now) if phase == "side_extract" else None)
            self.exception_monitor.transition(phase, action_override or ACTION_BY_PHASE.get(phase),
                                              reset=reset_monitor, state_timeout_s=state_timeout)
            self.diagnostics.entered(previous, phase)

    def _start_search(self, now, yaw, *, full=False, leaving_home=False, reset_monitor=False):
        self.lock = None
        self.target_switches = 0
        self.scan_lock = False
        self.raiding = False
        self.intent = None
        self.search_direction = self.rng.choice((-1, 1))
        self.search_yaw = yaw
        self.swept = 0.
        if leaving_home:
            self.departing_home = True
            self._enter("leave_home", now, reset_monitor=reset_monitor)
        else:
            self._enter("scan_full" if full else "scan_half", now, reset_monitor=reset_monitor)

    def _home_excluded(self):
        return self.in_goals.get(self.team, ())

    def _candidate(self, yaw):
        own_goal = self._home_excluded()
        candidates = [d for d in self.disks if d not in own_goal and d.forward >= .22
                      and (not self.departing_home
                           or math.cos(yaw + math.atan2(d.lateral, d.forward)) >= 0.
                           or d in self.vision.start_strip_disks)]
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
        own = opening_target(candidates, self.team)
        if own is not None and own.points in (10, 5):
            return own
        return easternmost_target(candidates, yaw)

    def _set_approach_target(self, disk, now, yaw):
        self.lock, self.last_seen, self.lock_yaw = disk, now, yaw
        self.target_team, self.target_points = disk.team, disk.points

    @staticmethod
    def _start_axes(forward, lateral, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return c * forward - s * lateral, s * forward + c * lateral

    def _wall_offsets(self, yaw):
        planes = self.vision.wall_offsets(yaw)
        return planes if isinstance(planes, dict) else {}

    def _start_half(self, disk, yaw, team, walls):
        north_sign = 1 if math.cos(self.start_field_yaw) >= 0. else -1
        if team == self.team:
            box = self.vision.start_box_evidence(disk, yaw, team)
            if box is True or box is False:
                return "upper" if box == (team == "B") else "lower"
            half = self.vision.start_half_from_goal(disk, yaw, yaw, north_sign)
            if half in ("upper", "lower"):
                return half
        else:
            box = self.vision.start_box_evidence(disk, yaw, team, opponent=True)
            half = self.vision.start_half_from_goal(disk, yaw, yaw, north_sign, opponent=True)
            # A visible box pins the half. A missing box can result from
            # clipping or a registration error and does not decide the half.
            if box is True:
                box_half = "upper" if team == "B" else "lower"
                return None if half in ("upper", "lower") and half != box_half else box_half
            if half in ("upper", "lower"):
                return half
        field_yaw = self.start_field_yaw + yaw
        _, upper_offset = self._start_axes(disk.forward, disk.lateral, field_yaw)
        for direction, half in ((1, "upper"), (-1, "lower")):
            if team == self.team and half == "lower":
                continue
            wall = walls.get((1, direction * north_sign))
            if wall is not None and 0. <= wall - direction * upper_offset < .68:
                return half
        return None

    def _boundary_reason(self, disk, yaw, walls):
        if self.vision.opponent_zone_by_disk.get(disk) == "end_far":
            return "opponent_near_check"
        if disk in self.in_goals.get(self.opponent, ()):
            return "opponent_goal"
        for team, kind, strip in ((self.team, "own", self.vision.start_strip_disks),
                                  (self.opponent, "opponent", self.vision.opponent_start_disks)):
            if disk in strip:
                half = self._start_half(disk, yaw, team, walls)
                return f"{kind}_{half}_start" if half else f"{kind}_start_unknown"
        if self.vision.opponent_zone_by_disk.get(disk) == "end_unknown":
            return "opponent_end_unknown"
        wall = self.vision.piece_side_wall(disk, yaw, PUSHER_HALF_WIDTH_M + WALL_MARGIN_M)
        if wall in (-1, 1):
            return "upper_boundary" if wall * math.cos(self.start_field_yaw) > 0. else "lower_boundary"
        return None

    def _route_side_extract(self, disk, now, yaw, walls, reason, *, raid=False):
        if reason == "opponent_near_check":
            self._begin_opponent_near_check(disk, now, yaw)
        elif reason in OWN_START_ROUTES:
            self._begin_start_strip_extract(disk, now, yaw, reason)
        else:
            self._begin_side_extract(disk, now, yaw, walls, reason, raid=raid)

    def _rear_space(self, disk, yaw, walls):
        # A projected bottom-center observes the near rim. Use the center for
        # wall clearance, then add the rim allowance in the planned rear pose.
        scale = 1 + PIECE_RADIUS_M / max(.05, math.hypot(disk.forward, disk.lateral))
        x, y = self._start_axes(scale * disk.forward, scale * disk.lateral, yaw)
        end = walls.get((0, 1))
        margins = [end - x - ORBIT_RADIUS_M - PIECE_RADIUS_M - REAR_OVERHANG_M - WALL_MARGIN_M
                   ] if end is not None else []
        margins.extend(distance - sign*y - PUSHER_HALF_WIDTH_M - WALL_MARGIN_M
                       for (axis, sign), distance in walls.items() if axis == 1)
        return min(margins) if margins else None

    def _begin_side_extract(self, disk, now, yaw, walls, reason, *, raid=False, deadline=None):
        self.extract_reason = reason
        timeout = (START_STRIP_EXTRACT_TIMEOUT_S
                   if reason in LONG_EXTRACT_ROUTES
                   else EXTRACT_TIMEOUT_S)
        self.extract_deadline = deadline if deadline is not None else now + timeout
        if self.phase.startswith("orbit"):
            self.extract_deadline = min(self.extract_deadline, self.orbit_started_s + ORBIT_TIMEOUT_S)
        self._lock(disk, now, side_only=True, scan_target=True, yaw=yaw, raid=raid,
                   phase="side_extract")
        _, target_y = self._start_axes(disk.forward, disk.lateral, yaw)
        goal = self.goals.get(self.opponent)
        goal_y = (self._start_axes(goal.forward, goal.lateral, yaw)[1]
                  if goal is not None else target_y)

        goal_group = (self.in_goals.get(self.opponent, ()) if reason == "opponent_goal" else ())
        self.extract_group_retargeted = False
        self.extract_inward_since = None
        self.extract_goal_line_m = None
        self.extract_goal_line_s = None
        self.extract_aim_offset = EXTRACT_OFFSET_M
        target_x, _ = self._start_axes(*self.vision._piece_center(disk), yaw) if goal_group else (0., 0.)
        if goal_group:
            end = walls.get((0, 1), self.vision.opponent_end_range)
            if isinstance(end, (int, float)):
                self.extract_aim_offset = max(.025, min(EXTRACT_OFFSET_M, .165 - (end - target_x)))
        group_offsets = [(candidate, self._start_axes(*self.vision._piece_center(candidate), yaw))
                         for candidate in goal_group]

        def rank(sign):
            stance_room = walls.get((1, -sign), math.inf) + sign*target_y
            push_room = walls.get((1, sign), math.inf) - sign*target_y
            away = sign * (target_y-goal_y) if abs(target_y-goal_y) > .07 else 0.
            bearing = yaw + math.atan2(disk.lateral, disk.forward)
            swept_points = sum(
                candidate.points if candidate.points is not None else 1
                for candidate, (x, y) in group_offsets if candidate.team == self.opponent
                and abs(x - (target_x - self.extract_aim_offset)) <= PUSHER_HALF_WIDTH_M
                and -.035 <= sign * (y - target_y) <= .31
            )
            return (stance_room >= .38 and push_room >= .17, swept_points, away,
                    -abs(wrap(bearing-sign*SIDE)))

        self.push_yaw = max((-1, 1), key=rank) * SIDE
        self.extract_push_since = None
        self.extract_turning_inward = False
        self.extract_backoff_since = None
        self.extract_clear_frames = 0
        self.departing_home = False
        self.reversed_orbit = False
        self.still_reference = None
        if reason in ARC_EXTRACT_ROUTES:
            self.extract_step = "end_arc_stage" if reason in OPPONENT_START_ARC_ROUTES else "edge_approach"
            self.edge_heading = None
            self.edge_wall_missing_since = None
        if reason in START_LOOK_ROUTES:
            self.extract_scan_started = now
            self.extract_scan_disk = disk
            self.extract_scan_yaw = yaw
            self.extract_scan_bearing = wrap(yaw + math.atan2(disk.lateral, disk.forward))
            self.extract_scan_half = None
            self.extract_scan_vote = None
            self.extract_scan_votes = 0
            self.extract_scan_hints = set()
            self.extract_review_since = None
            self.extract_review_stopped = None
            self.extract_review_backoff = None
            # A nearby side wall only chooses which way to look first. It
            # does not vote on the strip identity.
            self.extract_scan_direction = 1
            side_range = walls.get((1, -1))
            if side_range is not None and 0 <= side_range + target_y <= START_LOOK_NEAR_SIDE_M:
                self.extract_scan_direction = -1

    def _side_extract(self, now, yaw, rate, fresh, impact, image):
        if self.extract_reason == "opponent_near_check":
            return self._opponent_near_check(now, yaw, rate, fresh)
        if self.extract_reason in OWN_START_ROUTES:
            return self._extract_own_start_strip(now, yaw, rate, fresh)
        if self.extract_reason in START_LOOK_ROUTES:
            return self._look_for_start_half(now, yaw, rate, fresh)
        if self.extract_reason in ARC_EXTRACT_ROUTES:
            return self._extract_edge(now, yaw, rate, fresh)
        goal_sweep = self.extract_reason == "opponent_goal"
        target_lost = (self.extract_push_since is None and now - self.last_seen > .65)
        if (goal_sweep and target_lost and fresh and now < self.extract_deadline
                and not self.extract_group_retargeted):
            candidate = min(self.in_goals.get(self.opponent, ()),
                            key=lambda disk: math.hypot(disk.forward, disk.lateral), default=None)
            if candidate is not None:
                self._begin_side_extract(candidate, now, yaw, self._wall_offsets(yaw), "opponent_goal",
                                         raid=self.raiding, deadline=self.extract_deadline)
                self.extract_group_retargeted = True
                return STOP
        if goal_sweep and self.extract_push_since is not None:
            return self._sweep_opponent_goal(now, yaw, rate, fresh)
        if now + 1e-9 >= self.extract_deadline or target_lost:
            if target_lost and self.exception_monitor is not None:
                self.exception_monitor.signal("TARGET_LOST", missing_s=now - self.last_seen)
            self._start_search(now, yaw)
            return self._search(now, yaw, rate, None)
        if self.extract_backoff_since is not None:
            if now - self.extract_backoff_since < BACK_UP_S:
                return self._drive(-.16, 0., self.extract_backoff_yaw, yaw, rate)
            self._enter("face_home", now)
            return self._drive(0., 0., HOME, yaw, rate)
        disk = self.lock
        if self.extract_push_since is None:
            if now - self.last_seen > .26:
                return STOP
            # Aim slightly inboard of the disk. The wall-side curved end
            # makes contact while the body stays further from the wall.
            aim = replace(disk, forward=disk.forward-self.extract_aim_offset*math.cos(yaw),
                          lateral=disk.lateral+self.extract_aim_offset*math.sin(yaw))
            command, aligned = orbit_command(
                aim, yaw, self.push_yaw, reference_radius=ORBIT_RADIUS_M,
                tangent_limit=ORBIT_TANGENT_M_S, turn_limit=ORBIT_TURN_RAD_S)
            if fresh:
                self.aligned_frames = self.aligned_frames + 1 if aligned else 0
                if self._stalled(now, yaw, image):
                    self._start_search(now, yaw)
                    return self._search(now, yaw, rate, None)
            if self.aligned_frames >= 2:
                self.extract_push_since = now
                if goal_sweep:
                    return self._sweep_opponent_goal(now, yaw, rate, fresh)
            else:
                forward, lateral, turn = command
                self.last_motion = math.hypot(forward, lateral) > .04 or abs(turn) > .25
                return motor_action((forward, lateral), turn)

        elapsed = now - self.extract_push_since
        tracked = now - self.last_seen <= .26
        if not self.extract_turning_inward and (
                (elapsed >= .35 and (impact or (tracked and disk.forward <= EXTRACT_CONTACT_FORWARD_M)))
                or elapsed >= EXTRACT_CONTACT_ADVANCE_S):
            self.extract_turning_inward = True
        if fresh:
            goal = self.goals.get(self.opponent)
            outside = self.last_seen == now and disk not in self.in_goals.get(self.opponent, ())
            walls = self._wall_offsets(yaw)
            room = self._rear_space(disk, yaw, walls) if (0, 1) in walls else None
            clear = outside and ((self.raiding and goal is not None)
                                 or (room is not None and room >= .035))
            self.extract_clear_frames = self.extract_clear_frames + 1 if clear else 0
            if self.extract_clear_frames >= 2:
                self._enter("face_home", now)
                return self._drive(0., 0., HOME, yaw, rate)
        if elapsed >= EXTRACT_PUSH_S:
            self.extract_backoff_since = now
            self.extract_backoff_yaw = yaw
            return self._drive(-.16, 0., yaw, yaw, rate)
        if not self.extract_turning_inward:
            return self._drive(.15, 0., self.push_yaw, yaw, rate)
        heading = wrap(self.push_yaw + math.copysign(EXTRACT_INWARD_TURN_RAD, self.push_yaw))
        return self._drive(.18, math.copysign(.04, self.push_yaw), heading, yaw, rate)

    def _goal_sweep_blade_clear(self, now, yaw):
        """Compare the trailing edge of the pusher against the selected exit line."""
        direction = 1 if self.push_yaw > 0. else -1
        _, low, high = self.vision.opponent_paint_bounds
        edge = low if direction > 0 else high
        line = -direction * edge if edge is not None else None
        walls = self._wall_offsets(yaw)
        wall = walls.get((1, direction))
        opposite = walls.get((1, -direction))
        if wall is not None:
            wall_line = wall - GOAL_SIDE_WALL_GAP_M
        elif opposite is not None:
            wall_line = 2 * FIELD_HALF_DEPTH_M - GOAL_SIDE_WALL_GAP_M - opposite
        else:
            wall_line = None
        if wall_line is not None:
            line = max(line, wall_line) if line is not None and abs(line - wall_line) <= .08 else wall_line
        previous = self.extract_goal_line_s
        self.extract_goal_line_s = now
        if line is not None:
            self.extract_goal_line_m = line
        elif (self.diagnostics is not None and previous is not None and 0. < now - previous <= .35
              and self.extract_goal_line_m is not None
              and (speed := self.diagnostics.floor_velocity_m_s) is not None):
            self.extract_goal_line_m -= speed * (now - previous) * math.cos(yaw - self.push_yaw)
        else:
            return False
        trailing = min(direction * math.sin(yaw) * forward - abs(math.cos(yaw) * lateral)
                       for forward, lateral in UPPER_START_BLADE_PROFILE)
        return self.extract_goal_line_m <= trailing - UPPER_START_BLADE_HALF_THICKNESS_M - GOAL_SWEEP_LINE_MARGIN_M

    def _sweep_opponent_goal(self, now, yaw, rate, fresh):
        """Push straight across the line before bending the same push toward home."""
        elapsed = now - self.extract_push_since
        if self.extract_inward_since is None:
            if self.extract_backoff_since is not None:
                if now - self.extract_backoff_since < BACK_UP_S:
                    return self._drive(-.16, 0., self.push_yaw, yaw, rate)
                self._start_search(now, yaw)
                return self._search(now, yaw, rate, None)
            if fresh:
                clear = self._goal_sweep_blade_clear(now, yaw) and abs(wrap(self.push_yaw - yaw)) < .12
                self.extract_clear_frames = self.extract_clear_frames + 1 if clear else 0
            # A first clear frame can arrive on the final straight-push tick.
            # Give it one frame interval to be confirmed before backing away.
            straight_limit = GOAL_SWEEP_STRAIGHT_LIMIT_S
            if self.extract_clear_frames == 1:
                straight_limit += GOAL_SWEEP_CLEAR_CONFIRM_GRACE_S
            if self.extract_clear_frames >= 2:
                self.extract_inward_since = now
            elif now >= self.extract_deadline - BACK_UP_S or elapsed >= straight_limit:
                self.extract_backoff_since = now
                return self._drive(-.16, 0., self.push_yaw, yaw, rate)
            else:
                return self._drive(GOAL_SWEEP_M_S, 0., self.push_yaw, yaw, rate)
        sweeping = now - self.extract_inward_since
        home_aligned = sweeping >= GOAL_SWEEP_MIN_S and abs(wrap(HOME - yaw)) < .12
        if home_aligned or now >= self.extract_deadline or sweeping >= GOAL_SWEEP_TURN_LIMIT_S:
            self.lock = None
            self._start_home_push(now)
            self.home_near = True
            return self._push_home(now, yaw, rate)
        extra = min(SIDE, .28 + GOAL_SWEEP_TURN_RAD_S * sweeping)
        heading = wrap(self.push_yaw + math.copysign(extra, self.push_yaw))
        return self._drive(GOAL_SWEEP_M_S, 0., heading, yaw, rate)

    def _extract_edge(self, now, yaw, rate, fresh):
        """Collect with the wall-side tip and hand off to the return route."""
        if now >= self.extract_deadline:
            self._start_search(now, yaw)
            return STOP
        field_north = 1 if math.cos(self.start_field_yaw) >= 0 else -1
        opponent_end = self.extract_reason in OPPONENT_START_ARC_ROUTES
        end_direction = -field_north if self.extract_reason == "opponent_lower_start" else field_north
        wall_side = field_north if self.extract_reason == "upper_boundary" else -field_north
        if self.extract_step in ("end_arc_stage", "edge_approach"):
            if self.lock is None or now - self.last_seen > .30:
                if self.lock is None or now - self.last_seen >= EDGE_OBSERVATION_WAIT_S:
                    self._start_search(now, yaw)
                    return self._search(now, yaw, rate, None)
                return STOP
            walls = self._wall_offsets(yaw)
            x, y = self._start_axes(*self.vision._piece_center(self.lock), self.lock_yaw)
            if opponent_end:
                wall = walls.get((0, 1), self.vision.opponent_end_range)
                distance, toward_wall = end_direction * y, x
            else:
                wall = walls.get((1, wall_side))
                toward_wall = wall_side * y
                distance = x
            if self.edge_heading is None:
                if wall is None:
                    if self.edge_wall_missing_since is None:
                        self.edge_wall_missing_since = now
                    if now - self.edge_wall_missing_since >= EDGE_OBSERVATION_WAIT_S:
                        self._start_search(now, yaw)
                        return self._search(now, yaw, rate, None)
                    return STOP
                self.edge_wall_missing_since = None
                self.edge_heading = end_direction * SIDE if opponent_end else (0. if x >= 0 else HOME)
                self.edge_piece_wall = wall - toward_wall
                self.edge_target_wall = max(EDGE_STANCE_WALL_MIN_M,
                                            self.edge_piece_wall + EDGE_STANCE_DISK_SIDE_M)
                self.push_yaw = HOME if opponent_end else -wall_side * SIDE
                self.edge_stop = EDGE_TIGHT_CREEP_STOP_M if self.edge_piece_wall < .045 else EDGE_CREEP_STOP_M
                if opponent_end:
                    outer_wall = walls.get((1, end_direction))
                    if outer_wall is not None:
                        clearance = outer_wall - distance
                        sweep = max(math.hypot(*point) for point in UPPER_START_BLADE_PROFILE)
                        self.edge_stop = max(self.edge_stop, sweep + WALL_MARGIN_M - clearance)
            heading = self.edge_heading
            if self.extract_step == "end_arc_stage":
                # Stage on the middle side of the disk, then approach along the end wall.
                depth_error = (wall if wall is not None else self.edge_piece_wall+toward_wall) - self.edge_target_wall
                along_error = distance - END_ARC_STAGE_DISTANCE_M
                if abs(along_error) > .04 or abs(depth_error) > .04:
                    fwd, lat = self._start_axes(
                        max(-.14, min(.14, depth_error * 1.4)),
                        end_direction * max(-.16, min(.16, along_error * 1.5)), -yaw)
                    aim = wrap(self.lock_yaw + math.atan2(self.lock.lateral, self.lock.forward))
                    return self._drive(fwd, lat, aim, yaw, rate)
                self.extract_step = "edge_approach"
                return STOP
            if abs(wrap(heading - yaw)) > .055 or abs(rate) > .26:
                return self._drive(0., 0., heading, yaw, rate)
            if wall is None:
                # The matched piece has not yet been contacted. Its previous
                # wall offset supports the along-wall approach from this view.
                wall = self.edge_piece_wall + toward_wall
            if not opponent_end:
                distance = x * math.cos(heading)
            side_error = wall - self.edge_target_wall
            if distance <= EDGE_CREEP_START_M and abs(side_error) <= .018:
                # The near field clips the disk. Finish only this short
                # approach segment under a bounded straight command.
                self.extract_step = "edge_creep"
                self.edge_since = now
                self.edge_creep_s = max(0., distance - self.edge_stop) / EDGE_CREEP_M_S
            else:
                correction = max(-.09, min(.09, 1.7 * side_error))
                fwd, lat = (self._start_axes(correction, 0., -yaw) if opponent_end
                            else self._start_axes(0., wall_side * correction, -yaw))
                speed = (min(EDGE_APPROACH_M_S, max(.08, 1.15 * (distance - EDGE_CREEP_START_M)))
                         if distance > EDGE_CREEP_START_M else 0.)
                return self._drive(speed + fwd, lat, heading, yaw, rate)

        if self.extract_step == "edge_creep":
            if now - self.edge_since < self.edge_creep_s:
                return self._drive(EDGE_CREEP_M_S, 0., self.edge_heading, yaw, rate)
            self.extract_step = "edge_turn"
            self.edge_since = now

        if self.extract_step == "edge_turn":
            if now - self.edge_since < .20:
                return STOP
            direction = math.copysign(1., wrap(self.push_yaw - self.edge_heading))
            error = direction * wrap(self.push_yaw - yaw)
            if error > .045 or abs(rate) > .22:
                speed = max(0., min(EDGE_TURN_RAD_S, 4.1 * error - .24 * direction * rate))
                return motor_action((0., 0.), direction * speed)
            self.extract_step = "edge_push"
            self.edge_since = now

        if self.extract_step == "edge_push":
            push_s = (max(EDGE_CLEAR_PUSH_S, (END_ARC_RELEASE_DISTANCE_M-self.edge_piece_wall-.12)
                          / EDGE_CLEAR_PUSH_M_S) if opponent_end else EDGE_CLEAR_PUSH_S)
            if now - self.edge_since < push_s:
                return self._drive(EDGE_CLEAR_PUSH_M_S, 0., self.push_yaw, yaw, rate)
            if opponent_end:
                self._start_home_push(now)
                self.home_near = True
                return self._push_home(now, yaw, rate)
            self.extract_step = "edge_relock"
            self.edge_since = now
            return STOP

        elapsed = now - self.edge_since
        if elapsed >= EDGE_RELOCK_REVERSE_S:
            # The piece leaves the camera near the blade during the sweep.
            # Reuse the locked identity and association gate around the
            # expected near rim after the bounded reverse.
            forward = EDGE_CAPTURE_RIM_M + EDGE_RELOCK_REVERSE_S * EDGE_RELOCK_REVERSE_M_S
            lateral = math.cos(self.edge_heading) * wall_side * EDGE_CAPTURE_LATERAL_M
            reference = self._start_axes(forward, lateral, self.push_yaw - yaw)
            if fresh and (matched := self._match_locked(yaw, reference=reference)) is not None:
                team, points = self.target_team, self.target_points
                self._lock(matched, now, yaw=yaw)
                self.target_team = team if team is not None else self.target_team
                self.target_points = points if points is not None else self.target_points
            elif elapsed >= EDGE_RELOCK_REVERSE_S + EDGE_OBSERVATION_WAIT_S:
                self._start_search(now, yaw)
                return self._search(now, yaw, rate, None)
            return STOP
        return self._drive(-EDGE_RELOCK_REVERSE_M_S, 0., self.push_yaw, yaw, rate)

    def _begin_opponent_near_check(self, disk, now, yaw):
        if disk is not None:
            self._set_approach_target(disk, now, yaw)
        self.end_check_heading = yaw
        self.end_check_stopped_at = None
        self.end_check_candidate = None
        self.end_check_retry_at = now + END_CHECK_TIMEOUT_S + 4.
        self.extract_deadline = now + END_CHECK_TIMEOUT_S
        self.extract_reason = "opponent_near_check"
        self._enter("side_extract", now)

    def _opponent_near_check(self, now, yaw, rate, fresh):
        if now >= self.extract_deadline:
            self._start_search(now, yaw)
            return STOP
        if fresh and self.lock is None:
            disk = min((d for d in self.disks if abs(d.lateral) < .18
                        and d.forward > .22 and d not in self._home_excluded()),
                       key=lambda d: abs(d.lateral), default=None)
            previous = self.end_check_candidate
            self.end_check_candidate = disk
            if (disk is not None and previous is not None
                    and math.hypot(disk.forward - previous.forward, disk.lateral - previous.lateral) <= .085):
                self._set_approach_target(disk, now, yaw)
        if self.lock is not None and now - self.last_seen <= .26:
            disk = self.lock
            bearing = math.atan2(disk.lateral, disk.forward)
            if (self.end_check_stopped_at is not None
                    or math.hypot(*self.vision._piece_center(disk)) <= OPPONENT_REVIEW_RANGE_M):
                if self.end_check_stopped_at is None:
                    self.end_check_stopped_at = now
                if not fresh or self.last_seen != now or now - self.end_check_stopped_at < .19:
                    return STOP
                walls = self._wall_offsets(yaw)
                reason = self._boundary_reason(disk, yaw, walls)
                if reason in ("opponent_upper_start", "opponent_lower_start", "opponent_goal",
                              "opponent_start_unknown", "opponent_end_unknown"):
                    self._begin_side_extract(disk, now, yaw, walls, reason)
                elif self.vision.opponent_zone_by_disk.get(disk) == "outside":
                    self._enter("approach", now)
                else:
                    self._begin_side_extract(disk, now, yaw, walls, "opponent_end_unknown")
                return STOP
            self.end_check_heading = wrap(yaw + bearing)
            return self._drive(END_CHECK_SPEED_M_S if abs(bearing) < .22 else 0.,
                               0., self.end_check_heading, yaw, rate)
        if self.end_check_stopped_at is not None:
            if now - self.last_seen >= EDGE_OBSERVATION_WAIT_S:
                self._start_search(now, yaw)
                return self._search(now, yaw, rate, None)
            return STOP
        front = self.vision.opponent_front_range
        forward = (END_CHECK_SPEED_M_S if front is not None and front > END_CHECK_UNSEEN_FRONT_M
                   and self.vision.opponent_front_ahead and abs(wrap(self.end_check_heading-yaw)) < .20 else 0.)
        return self._drive(forward, 0., self.end_check_heading, yaw, rate)

    def _look_for_start_half(self, now, yaw, rate, fresh):
        opponent = self.extract_reason in OPPONENT_START_LOOK_ROUTES
        unknown_region = self.extract_reason == "opponent_end_unknown"
        strip = self.vision.opponent_start_disks if opponent else self.vision.start_strip_disks
        team = self.opponent if opponent else self.team
        if now >= self.extract_deadline:
            self._start_search(now, yaw, leaving_home=not opponent)
            return STOP
        if self.extract_review_since is not None:
            return self._review_start_half(now, yaw, rate, fresh, opponent, team)
        if fresh and self.extract_scan_half is None:
            north = 1 if math.cos(self.start_field_yaw) >= 0 else -1
            observed_region = (self.vision.opponent_zone_by_disk.get(self.lock)
                               if unknown_region and self.last_seen == now else None)
            if self.last_seen == now and self.lock in strip:
                label = self._start_half(self.lock, yaw, team, self._wall_offsets(yaw))
            elif observed_region == "goal":
                label = "goal"
            elif unknown_region:
                label = self.vision.opponent_region_after_look(
                    self.extract_scan_disk, self.extract_scan_yaw, north)
            else:
                # The two camera observations share the pivot of the in-place look.
                args = (self.extract_scan_disk, self.extract_scan_yaw, yaw, north)
                label = (self.vision.start_half_from_goal(*args, opponent=True) if opponent
                         else self.vision.start_half_from_goal(*args))
            valid = label in ("upper", "lower") or unknown_region and label in ("goal", "outside")
            if valid:
                self.extract_scan_hints.add(label)
            self.extract_scan_votes = (self.extract_scan_votes + 1 if label == self.extract_scan_vote else 1
                                       ) if valid else 0
            self.extract_scan_vote = label
            if self.extract_scan_votes >= 2:
                self.extract_scan_half = label
        elapsed = now - self.extract_scan_started
        center = self.extract_scan_bearing
        if self.extract_scan_half is not None or elapsed >= START_LOOK_BOTH_S:
            aligned = abs(wrap(center - yaw)) <= .09 and abs(rate) <= .28
            if aligned and now - self.last_seen <= .26:
                label = self.extract_scan_half
                zone = self.vision.opponent_zone_by_disk.get(self.lock) if opponent else None
                if unknown_region and label == "outside" and zone in ("outside", "unknown", "end_unknown"):
                    self._start_search(now, yaw)
                elif unknown_region and label == "goal" and zone in ("goal", "unknown", "end_unknown"):
                    self._begin_side_extract(self.lock, now, yaw, self._wall_offsets(yaw),
                                             "opponent_goal", deadline=self.extract_deadline)
                elif label in ("upper", "lower"):
                    if opponent and (self.lock in strip or unknown_region and zone == "end_unknown"):
                        self._resume_start_route(now, yaw, opponent, label)
                    elif not opponent and self.lock in strip:
                        self._resume_start_route(now, yaw, opponent, label)
                if self.extract_reason not in START_LOOK_ROUTES or self.phase != "side_extract":
                    return STOP
                if elapsed >= START_LOOK_BOTH_S:
                    self.extract_review_since = now
                    return self._review_start_half(now, yaw, rate, fresh, opponent, team)
            if elapsed >= START_LOOK_BOTH_S + START_LOOK_RETURN_S:
                self.extract_review_since = now
                return self._review_start_half(now, yaw, rate, fresh, opponent, team)
            return self._drive(0., 0., center, yaw, rate)
        offset = START_LOOK_ANGLE_RAD if elapsed < START_LOOK_FIRST_S else -START_LOOK_ANGLE_RAD
        return self._drive(0., 0., wrap(center + self.extract_scan_direction * offset), yaw, rate)

    def _resume_start_route(self, now, yaw, opponent, half):
        if opponent:
            self._begin_side_extract(self.lock, now, yaw, self._wall_offsets(yaw),
                                     f"opponent_{half}_start", deadline=self.extract_deadline)
        else:
            self._configure_start_strip(f"own_{half}_start")

    def _review_start_half(self, now, yaw, rate, fresh, opponent, team):
        if self.extract_review_backoff is not None:
            if now - self.extract_review_backoff < START_REVIEW_BACKOFF_S:
                return self._drive(-.14, 0., self.extract_scan_bearing, yaw, rate)
            self._start_search(now, yaw, leaving_home=True)
            return self._search(now, yaw, rate, None)
        tracked = self.lock is not None and now - self.last_seen <= .26
        elapsed = now - self.extract_review_since
        if tracked:
            heading = wrap(self.lock_yaw + math.atan2(self.lock.lateral, self.lock.forward))
            close = math.hypot(*self.vision._piece_center(self.lock)) <= START_REVIEW_RANGE_M
        else:
            heading, close = self.extract_scan_bearing, False
        if self.extract_review_stopped is None:
            if not close and elapsed < START_REVIEW_ADVANCE_S:
                speed = END_CHECK_SPEED_M_S if tracked and abs(wrap(heading - yaw)) < .20 else 0.
                return self._drive(speed, 0., heading, yaw, rate)
            self.extract_review_stopped = now
            self.extract_scan_vote, self.extract_scan_votes = None, 0
        if tracked and fresh and self.last_seen == now:
            if opponent:
                region = self.vision.opponent_zone_by_disk.get(self.lock)
            else:
                region = "start" if self.lock in self.vision.start_strip_disks else None
            label = (self._start_half(self.lock, yaw, team, self._wall_offsets(yaw))
                     if region == "start" else region if region in ("goal", "outside") else None)
            self.extract_scan_votes = (self.extract_scan_votes + 1 if label == self.extract_scan_vote else 1
                                       ) if label is not None else 0
            self.extract_scan_vote = label
            if label is not None:
                self.extract_scan_hints.add(label)
            if self.extract_scan_votes >= 2:
                if label in ("upper", "lower"):
                    self._resume_start_route(now, yaw, opponent, label)
                elif label == "goal":
                    self._begin_side_extract(self.lock, now, yaw, self._wall_offsets(yaw),
                                             "opponent_goal", deadline=self.extract_deadline)
                else:
                    self._start_search(now, yaw)
                return STOP
        if now - self.extract_review_stopped < START_REVIEW_SETTLE_S:
            return STOP
        if tracked and len(self.extract_scan_hints) == 1:
            label, = self.extract_scan_hints
            if label in ("upper", "lower"):
                self._resume_start_route(now, yaw, opponent, label)
                return STOP
            if label == "outside":
                self._start_search(now, yaw)
                return self._search(now, yaw, rate, None)
            if label == "goal":
                self._begin_side_extract(self.lock, now, yaw, self._wall_offsets(yaw),
                                         "opponent_goal", deadline=self.extract_deadline)
                return STOP
        if opponent:
            if not tracked:
                self._start_search(now, yaw)
                return self._search(now, yaw, rate, None)
            # The end is nearby, but the side is unresolved. Use the existing
            # clearance-based side approach without assigning a field region.
            self._begin_side_extract(self.lock, now, yaw, self._wall_offsets(yaw), "rear_space",
                                     deadline=self.extract_deadline)
            return STOP
        self.extract_review_backoff = now
        return self._drive(-.14, 0., self.extract_scan_bearing, yaw, rate)

    def _begin_start_strip_extract(self, disk, now, yaw, reason):
        self._begin_side_extract(disk, now, yaw, {}, reason)
        self._configure_start_strip(reason)

    def _configure_start_strip(self, reason):
        self.extract_reason = reason
        field_side = 1 if reason == "own_upper_start" else -1
        field_north = 1 if math.cos(self.start_field_yaw) >= 0 else -1
        self.extract_turn_sign = field_side * field_north
        self.push_yaw = wrap(-field_side * SIDE - self.start_field_yaw)
        self.extract_step = "stage"
        self.extract_line = None
        self.extract_approach_heading = None
        self.extract_side_target = None
        self.extract_reaim_until = None
        self.extract_at_midpoint = False
        self.extract_strip_wait_since = None
        self.extract_push_view_missing_since = None
        self.extract_retried = False

    def _start_strip_inward_shift(self, center, yaw, side_range, wall_side, stop_distance):
        """Find a stance whose straight approach and in-place turn clear the adjacent side wall."""
        x, y = self._start_axes(*center, self.lock_yaw)
        footprint = ((-REAR_OVERHANG_M, -.090), (-REAR_OVERHANG_M, .090),
                     (.078, -.090), (.078, .090)) + tuple(
                         (fwd, side * lat) for fwd, lat in UPPER_START_BLADE_PROFILE
                         for side in (-1, 1))

        def reach(heading):
            return max(wall_side * self._start_axes(*point, heading)[1] for point in footprint)

        for i in range(13):
            shift = i * .04
            heading = math.atan2(y + wall_side * shift, x)
            wall = side_range + shift
            finish = y + wall_side * shift - stop_distance * math.sin(heading)
            turn = wrap(self.push_yaw - heading)
            if self.extract_turn_sign * turn < -.09:
                continue
            if (wall - max(reach(yaw), reach(heading)) >= WALL_MARGIN_M
                    and wall - wall_side * finish
                    - max(reach(heading + turn * j / 24) for j in range(25)) >= WALL_MARGIN_M):
                return shift
        return None

    def _start_strip_target_valid(self, now):
        if self.lock is None or now - self.last_seen > .26:
            return False
        return (self.lock in self.vision.start_strip_disks
                or (self.extract_retried
                    and self.vision.start_zone_by_disk.get(self.lock) == "unknown"))

    def _start_strip_evidence_expired(self, now, missing):
        if not missing:
            self.extract_strip_wait_since = None
            return False
        if self.extract_strip_wait_since is None:
            self.extract_strip_wait_since = now
        return now - self.extract_strip_wait_since >= EDGE_OBSERVATION_WAIT_S

    def _start_strip_recover(self, now, yaw, rate):
        elapsed = now - self.extract_substep_since
        if elapsed < UPPER_START_RECOVER_S:
            return self._drive(-.15, 0., self.extract_substep_heading, yaw, rate)
        if self._start_strip_target_valid(now):
            self.extract_step = "stage"
            self.extract_strip_wait_since = None
            self.extract_line = self.extract_approach_heading = None
            self.extract_side_target = self.extract_reaim_until = None
        elif elapsed >= UPPER_START_RECOVER_S + UPPER_START_RELOCK_S:
            self._start_search(now, yaw, leaving_home=True)
        return STOP

    def _retry_start_strip(self, now, yaw, rate, heading):
        if self.extract_retried:
            self._start_search(now, yaw, leaving_home=True)
            return STOP
        self.extract_retried = True
        self.extract_step = "reacquire"
        self.extract_substep_since = now
        self.extract_substep_heading = heading
        return self._start_strip_recover(now, yaw, rate)

    def _begin_start_strip_hook(self, now, yaw, rate, center, wall_side, side_wall, end_wall):
        """Keep the lock and stage beside the piece for a curved-blade sweep."""
        if end_wall is None:
            if self._start_strip_evidence_expired(now, True):
                return self._retry_start_strip(now, yaw, rate, yaw)
            return STOP
        self.extract_strip_wait_since = None
        x, y = self._start_axes(*center, self.lock_yaw)
        forward_offset = (LOWER_START_UNOBSERVED_HOOK_FORWARD_M
                          if self.extract_reason == "own_lower_start" and side_wall is None
                          else UPPER_START_HOOK_FORWARD_M)
        self.extract_hook_wall = max(UPPER_START_HOOK_END_CLEARANCE_M,
                                     end_wall + x + forward_offset)
        if side_wall is None:
            # The piece's radius gives a lower bound on the distance to the
            # adjacent rail even when it lies outside the camera view.
            side_wall = wall_side * y + PIECE_RADIUS_M
        shift = min(wall_side * y - UPPER_START_HOOK_LATERAL_M,
                    side_wall - UPPER_START_HOOK_SIDE_CLEARANCE_M)
        self.extract_hook_shift_s = abs(shift) / UPPER_START_HOOK_SHIFT_M_S
        self.extract_hook_shift = math.copysign(UPPER_START_HOOK_SHIFT_M_S, shift * wall_side)
        self.extract_substep_since = now
        self.extract_step = "hook_approach"
        return self._start_strip_hook(now, yaw, rate)

    def _start_strip_hook(self, now, yaw, rate):
        if now - self.extract_substep_since < self.extract_hook_shift_s:
            forward, lateral = self._start_axes(0., self.extract_hook_shift, -yaw)
            return self._drive(forward, lateral, HOME, yaw, rate)
        if abs(wrap(HOME - yaw)) > .045 or abs(rate) > .24:
            return self._drive(0., 0., HOME, yaw, rate)
        wall = self._wall_offsets(yaw).get((0, -1), self.vision.own_end_range)
        if not isinstance(wall, (int, float)):
            if now - self.last_seen > .50 or self._start_strip_evidence_expired(now, True):
                return self._retry_start_strip(now, yaw, rate, HOME)
            return STOP
        self.extract_strip_wait_since = None
        remaining = wall - self.extract_hook_wall
        if remaining <= UPPER_START_STOP_M:
            self.extract_step = "turn"
            self.extract_turn_since = now
            return STOP
        speed_limit = LOWER_START_HOOK_APPROACH_M_S if self.extract_reason == "own_lower_start" else .16
        return self._drive(min(speed_limit, max(.045, 1.1 * remaining)), 0., HOME, yaw, rate)

    @staticmethod
    def _start_strip_blade_gap(center):
        x, y = float(center[0]), abs(float(center[1]))
        distance = math.inf
        for (a, b), (c, d) in zip(UPPER_START_BLADE_PROFILE, UPPER_START_BLADE_PROFILE[1:]):
            dx, dy = c-a, d-b
            along = max(0., min(1., ((x-a)*dx + (y-b)*dy) / (dx*dx + dy*dy)))
            distance = min(distance, math.hypot(x-a-along*dx, y-b-along*dy))
        return distance - PIECE_RADIUS_M - UPPER_START_BLADE_HALF_THICKNESS_M

    def _start_strip_straight_approach(self, now, yaw, rate, fresh):
        walls = self._wall_offsets(yaw)
        wall_side = self.extract_turn_sign
        side_wall = walls.get((1, wall_side))
        wall = walls.get((0, -1), self.vision.own_end_range)
        if not isinstance(wall, (int, float)):
            wall = None
        if self.extract_line is None:
            missing = not self._start_strip_target_valid(now)
            if missing:
                if self.extract_reaim_until is not None and now < self.extract_reaim_until:
                    return self._drive(0., 0., self.extract_approach_heading, yaw, rate)
                if now - self.last_seen > .65 or self._start_strip_evidence_expired(now, True):
                    return self._retry_start_strip(now, yaw, rate, yaw)
                return STOP
            center = self.vision._piece_center(self.lock)
            blade_reach = UPPER_START_BLADE_PROFILE[0][0] + UPPER_START_BLADE_HALF_THICKNESS_M
            stop_distance = blade_reach + PIECE_RADIUS_M + UPPER_START_BLADE_GAP_M - UPPER_START_RANGE_MARGIN_M
            if self.extract_approach_heading is None:
                x, y = self._start_axes(*center, self.lock_yaw)
                corner_end = (LOWER_START_HOOK_CORNER_END_M
                              if self.extract_reason == "own_lower_start" and side_wall is None
                              else UPPER_START_HOOK_CORNER_END_M)
                if (wall is not None and wall + x <= corner_end
                        and wall_side * y >= UPPER_START_HOOK_NORTH_OFFSET_M):
                    return self._begin_start_strip_hook(now, yaw, rate, center, wall_side, side_wall, wall)
                if side_wall is not None:
                    shift = self._start_strip_inward_shift(center, yaw, side_wall, wall_side,
                                                           stop_distance + UPPER_START_STOP_M)
                    if shift is None:
                        return self._begin_start_strip_hook(now, yaw, rate, center, wall_side, side_wall, wall)
                    if shift > 0:
                        self.extract_step = "inward"
                        self.extract_substep_since = now
                        self.extract_substep_heading = yaw
                        self.extract_shift = wall_side, side_wall + shift, shift
                        return self._start_strip_shift(now, yaw, rate)
                self.extract_approach_heading = wrap(self.lock_yaw + math.atan2(center[1], center[0]))
            self.extract_strip_wait_since = None
            heading = self.extract_approach_heading
            if abs(wrap(heading - yaw)) > .035 or abs(rate) > .22:
                return self._drive(0., 0., heading, yaw, rate)
            along_x, along_y = math.cos(heading), math.sin(heading)
            travel = max(0., math.hypot(*center) - stop_distance)
            target_wall = wall + travel * along_x if wall is not None and along_x < -.45 else None
            self.extract_line = (heading, along_x, along_y, target_wall)
            self.extract_line_wall = wall
            self.extract_line_seen = now
        heading, along_x, along_y, target_wall = self.extract_line
        if fresh and wall is not None:
            self.extract_line_wall = wall
            self.extract_line_seen = now
        remaining = None
        if target_wall is not None and now - self.extract_line_seen <= .30:
            remaining = (target_wall - self.extract_line_wall) / along_x
            if fresh and wall is not None and side_wall is not None and wall_side * along_y >= .45:
                self.extract_side_target = side_wall - wall_side * along_y * remaining
        elif self.extract_side_target is not None and side_wall is not None:
            # Both walls previously located the same fixed stop along the approach.
            remaining = (side_wall - self.extract_side_target) / (wall_side * along_y)
        if now - self.last_seen <= .26:
            gap = self._start_strip_blade_gap(self.vision._piece_center(self.lock))
            visible_remaining = gap - (UPPER_START_BLADE_GAP_M - UPPER_START_RANGE_MARGIN_M)
            if target_wall is None and wall is not None and self.last_seen == now and along_x < -.45:
                self.extract_line = (*self.extract_line[:3], wall + visible_remaining * along_x)
            remaining = visible_remaining if remaining is None else max(visible_remaining, remaining)
        if remaining is None:
            if now - self.last_seen > .50:
                # The recovered approach reached the near end of its anchored
                # line. Stop translating and sweep toward the goal while the
                # piece is still beside the blade.
                sweep_ready = (
                    self.extract_retried and target_wall is not None
                    and now - self.extract_line_seen <= UPPER_START_SWEEP_REFERENCE_S
                    and (target_wall - self.extract_line_wall) / along_x <= UPPER_START_SWEEP_REMAINING_M
                    and abs(wrap(heading - yaw)) <= .08
                )
                if not sweep_ready:
                    return self._retry_start_strip(now, yaw, rate, heading)
                remaining = 0.
            else:
                return STOP
        if remaining <= UPPER_START_STOP_M:
            self.extract_step = "turn"
            self.extract_turn_since = now
            return STOP
        room_to_brake = target_wall is not None and target_wall >= UPPER_START_HOOK_END_CLEARANCE_M
        speed_limit = (LOWER_START_APPROACH_M_S
                       if self.extract_reason == "own_lower_start" and room_to_brake else .18)
        speed = min(speed_limit, max(.045, 1.2 * remaining))
        return self._drive(speed, 0., heading, yaw, rate)

    def _start_strip_shift(self, now, yaw, rate):
        wall_side, target, distance = self.extract_shift
        wall = self._wall_offsets(yaw).get((1, wall_side))
        elapsed = now - self.extract_substep_since
        time_limit = distance / UPPER_START_SHIFT_M_S + .15
        if (wall is not None and wall >= target - .008) or elapsed >= time_limit:
            self.extract_step = "stage"
            if now - self.last_seen <= .45:
                center = self.vision._piece_center(self.lock)
                self.extract_approach_heading = wrap(self.lock_yaw + math.atan2(center[1], center[0]))
                self.extract_reaim_until = now + 1.1
            return STOP
        forward, lateral = self._start_axes(0., -wall_side * UPPER_START_SHIFT_M_S, -yaw)
        return self._drive(forward, lateral, self.extract_substep_heading, yaw, rate)

    def _extract_own_start_strip(self, now, yaw, rate, fresh):
        if now >= self.extract_deadline:
            self._start_search(now, yaw, leaving_home=True)
            return STOP
        if self.extract_step == "inward":
            return self._start_strip_shift(now, yaw, rate)
        if self.extract_step == "reacquire":
            return self._start_strip_recover(now, yaw, rate)
        if self.extract_step == "hook_approach":
            return self._start_strip_hook(now, yaw, rate)
        if self.extract_step == "stage":
            return self._start_strip_straight_approach(now, yaw, rate, fresh)
        if self.extract_step == "turn":
            if now - self.extract_turn_since < UPPER_START_SETTLE_S:
                self.last_motion = False
                return STOP
            direction = self.extract_turn_sign
            error = direction * wrap(self.push_yaw - yaw)
            if error < -.09:
                self._start_search(now, yaw, leaving_home=True)
                return STOP
            if error > .045 or abs(rate) > .22:
                turn_limit = LOWER_START_TURN_RAD_S if self.extract_reason == "own_lower_start" else 1.3
                turn = max(0., min(turn_limit, 4.1 * error - .24 * direction * rate))
                self.last_motion = turn > .25
                return motor_action((0., 0.), direction * turn)
            self.extract_step = "push"
            self.extract_push_since = now
            self.extract_push_view_missing_since = None
        if self.extract_step == "push":
            corridor = self.vision.own_end_range
            far = (self.vision.own_goal_far_range if self.extract_reason == "own_upper_start"
                   else self.vision.own_lower_goal_far_range)
            correction = 0.
            centered = False
            if isinstance(corridor, (int, float)):
                error = corridor - UPPER_START_GOAL_CENTER_M
                centered = abs(error) <= UPPER_START_GOAL_CENTER_TOLERANCE_M
                if not centered:
                    correction = math.copysign(min(.13, max(.025, abs(error))), error)
            depth_visible = isinstance(far, (int, float))
            waiting = (not depth_visible or self.extract_at_midpoint) and not correction
            if waiting and self.extract_push_view_missing_since is None:
                self.extract_push_view_missing_since = now
            elif not waiting:
                self.extract_push_view_missing_since = None
            view_wait_expired = (self.extract_push_view_missing_since is not None
                                 and now - self.extract_push_view_missing_since >= START_PUSH_VIEW_WAIT_S)
            at_midpoint = depth_visible and far <= UPPER_START_GOAL_MIDPOINT_RANGE_M
            self.extract_at_midpoint |= at_midpoint
            remaining = self.extract_deadline - now
            reserve = UPPER_START_BACKOFF_S + UPPER_START_BACKOFF_SETTLE_S + self.control_interval_s
            if (now - self.extract_push_since < UPPER_START_PUSH_S
                    and remaining > reserve
                    and not (self.extract_at_midpoint and centered) and not view_wait_expired):
                _, lateral = self._start_axes(-correction, 0., -yaw)
                forward = (max(.065, .15 - .55 * abs(correction))
                           if depth_visible and not self.extract_at_midpoint else 0.)
                return self._drive(forward, lateral, self.push_yaw, yaw, rate)
            self.extract_step = "back_off"
            self.extract_backoff_since = now
        backed_s = now - self.extract_backoff_since
        if backed_s >= UPPER_START_BACKOFF_S + UPPER_START_BACKOFF_SETTLE_S:
            self._start_search(now, yaw, leaving_home=True)
            if self.extract_reason == "own_lower_start":
                self.search_direction = 1 if wrap(-yaw) > 0 else -1
            return STOP
        if backed_s >= UPPER_START_BACKOFF_S:
            return STOP
        return self._drive(-.17, 0., self.push_yaw, yaw, rate)

    @staticmethod
    def _center_home(error):
        speed = min(HOME_CENTER_MAX_M_S, 1.25 * max(0., abs(error) - HOME_CENTER_DEADBAND_M))
        return math.copysign(speed, error)

    def _home_alignment(self, lateral):
        goal = self.goals.get(self.team)
        if self.phase == "push_home" and goal is not None:
            return self._center_home(goal.lateral)
        return lateral

    def _home_speed(self, forward, lateral):
        if self.phase == "push_home" and self.goals.get(self.team) is not None:
            return forward * (1. - .5 * abs(lateral) / HOME_CENTER_MAX_M_S)
        return forward

    def _start_home_push(self, now):
        super()._start_home_push(now)
        self.home_wall_look_since = None
        self.home_wall_hint = None
        self.home_wall_hint_until = now
        self.home_wall_look_after = now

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
                    or end is None or end > .72
                    or self.vision.home_strip_ahead is not True):
                return None
            self.home_wall_look_since = since = now
            self.home_wall_hint = None
        elapsed = now - since
        if elapsed >= 4 * HOME_WALL_LOOK_S:
            self.home_wall_look_since = None
            self.home_wall_look_after = now + HOME_WALL_HOLD_S
            return None
        if fresh and side_walls and self.home_wall_hint is None:
            distance, sign = min(side_walls)
            self.home_wall_hint = (distance, sign)
            self.home_wall_look_after = now + HOME_WALL_HOLD_S
        if self.home_wall_hint is not None or elapsed >= 3 * HOME_WALL_LOOK_S:
            if self.home_wall_hint is None:
                self.home_wall_look_after = now + 1.
            if abs(wrap(HOME - yaw)) <= .09 and abs(rate) <= .28:
                self.home_wall_look_since = None
                self.home_wall_hint_until = now + HOME_WALL_HINT_S
                return None
            heading = HOME
        else:
            heading = HOME + (HOME_WALL_LOOK_RAD if elapsed < HOME_WALL_LOOK_S else -HOME_WALL_LOOK_RAD)
        return self._drive(0., 0., heading, yaw, rate)

    def _home_center_offset(self, yaw, walls):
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

    def _find_home_entry(self, yaw):
        if abs(wrap(HOME-yaw)) > .20:
            return None
        walls = self._wall_offsets(yaw)
        error = self._home_center_offset(yaw, walls)
        if error is None or abs(error) <= HOME_CENTER_DEADBAND_M:
            return None
        lateral = math.cos(yaw) * math.copysign(
            min(RETURN_CENTER_MAX_M_S, RETURN_CENTER_GAIN * (abs(error) - HOME_CENTER_DEADBAND_M)), error)
        if abs(lateral) < .025:
            return None
        end_distance = walls.get((0, -1), self.vision.own_end_range)
        if isinstance(end_distance, (int, float)) and end_distance <= .27:
            return 0., lateral
        goal = self.goals.get(self.team)
        forward = RETURN_CENTER_FORWARD_M_S
        if goal is not None and goal.forward <= .42 and abs(error) > .12:
            forward = .12
        return forward, lateral

    def _approach(self, now, yaw, rate, *, fresh=False):
        if fresh and (current := self._reassociate(now, yaw)) is not None:
            if self.diagnostics is not None:
                self._observe_target_zone(current)
            if current.points is not None:
                self.target_points = current.points
            if self.target_switches < MAX_TARGET_SWITCHES:
                previous_intent = self.intent
                candidate = self._candidate(yaw)
                if candidate is None:
                    self.intent = previous_intent
                elif candidate is not current:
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
            self._start_search(now, yaw)
            return motor_action((0., 0.), self.search_direction * SEARCH_TURN_RAD_S)
        disk = self.lock
        bearing = math.atan2(disk.lateral, disk.forward)
        zone = self.vision.opponent_zone_by_disk.get(disk)
        if zone in ("end_far", "end_unknown") and math.hypot(disk.forward, disk.lateral) > .56:
            self._begin_opponent_near_check(disk, now, yaw)
            return STOP
        if math.hypot(disk.forward, disk.lateral) <= .65:
            walls = self._wall_offsets(self.lock_yaw)
            if reason := self._boundary_reason(disk, self.lock_yaw, walls):
                raid = (reason == "opponent_goal" and self.intent is not None
                        and self.intent.disk == disk and self.intent.intent == "DENY")
                self._route_side_extract(disk, now, yaw, walls, reason, raid=raid)
                return STOP
        if math.hypot(disk.forward, disk.lateral) <= APPROACH_ORBIT_M and abs(bearing) < .18:
            walls = self._wall_offsets(yaw)
            space = self._rear_space(disk, yaw, walls)
            if space is not None and space < 0.:
                self._begin_side_extract(disk, now, yaw, walls, "rear_space")
                return STOP
            self._lock(disk, now, scan_target=True, yaw=yaw)
            self.denial_exit_frames = 0
            self.departing_home = False
            self.reversed_orbit = False
            return self._place(now, yaw, rate, False, False)
        return self._drive(.20 if abs(bearing) < .27 else 0., 0., wrap(yaw + bearing), yaw, rate)

    def _search(self, now, yaw, rate, candidate):
        blocked_search = self.phase == "leave_home" or (
            candidate is None and self.phase in ("scan_half", "scan_full", "face_zero"))
        if blocked_search and self._state_timed_out(now):
            if self.phase == "face_zero":
                self._start_search(now, yaw, full=True)
                return motor_action((0., 0.), self.search_direction * SEARCH_TURN_RAD_S)
            self._enter("face_zero", now)
        if self.phase in ("leave_home", "scan_half", "scan_full"):
            self.swept += self.search_direction * wrap(yaw - self.search_yaw)
            self.search_yaw = yaw
        if self.phase == "leave_home":
            if self.swept < math.pi / 2:
                self.last_motion = True
                return motor_action((0., 0.), self.search_direction * SEARCH_TURN_RAD_S)
            self._enter("scan_half", now)
        if candidate is not None:
            self._set_approach_target(candidate, now, yaw)
            self._enter("approach", now)
            return self._approach(now, yaw, rate)
        if self.phase in ("scan_half", "scan_full"):
            limit = math.pi if self.phase == "scan_half" else math.tau
            if self.swept < limit:
                self.last_motion = True
                return motor_action((0., 0.), self.search_direction * SEARCH_TURN_RAD_S)
            if self.phase == "scan_full":
                self._start_search(now, yaw)
                return motor_action((0., 0.), self.search_direction * SEARCH_TURN_RAD_S)
            self._enter("face_zero", now)
        if self.phase == "face_zero":
            if self.diagnostics is not None:
                self.diagnostics.turn(yaw, 0., math.degrees(.09))
            if abs(wrap(yaw)) > .09:
                return self._drive(0., 0., 0., yaw, rate)
            self._enter("advance", now)
        if now - self.since < SEARCH_ADVANCE_S:
            return self._drive(.22, 0., 0., yaw, rate)
        self._start_search(now, yaw, full=True)
        return motor_action((0., 0.), self.search_direction * SEARCH_TURN_RAD_S)

    def _state_timed_out(self, now):
        return now - self.since >= self.state_timeouts[self.phase][0]

    def _place(self, now, yaw, rate, fresh, contact, *, wall_blocked=False):
        timed_out = now - self.orbit_started_s >= ORBIT_TIMEOUT_S
        lost = now - self.last_seen > .65
        if lost and self.exception_monitor is not None:
            self.exception_monitor.signal("TARGET_LOST", missing_s=now - self.last_seen)
            if (command := self._respond(now, yaw)) is not None:
                return command
        if (contact and wall_blocked and self.phase == "orbit_home"
                and not self.reversed_orbit and not lost and not timed_out):
            bearing = math.atan2(self.lock.lateral, self.lock.forward)
            short_arc_error = wrap(yaw + bearing - self.push_yaw)
            self.orbit_direction = 1 if short_arc_error >= 0 else -1
            self.reversed_orbit = True
            self._enter("orbit_home", now)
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
            reference_radius=ORBIT_RADIUS_M, tangent_limit=ORBIT_TANGENT_M_S,
            turn_limit=ORBIT_TURN_RAD_S, require_radius=self.phase != "orbit_home")
        if fresh:
            self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        if self.aligned_frames >= 2:
            if self.phase == "orbit_side":
                self._enter("side_push", now)
            else:
                self._start_home_push(now)
            return STOP
        forward, lateral, turn = command
        self.orbit_forward = forward
        self.last_motion = math.hypot(forward, lateral) > .04 or abs(turn) > .25
        return motor_action((forward, lateral), turn)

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
        if self.phase == "face_home" or self.phase in self.HOME_PUSH_PHASES:
            diagnostic.score_zone(getattr(self.vision, "goal_contradiction", None))
        if self.phase == "retreat" and self.push_result and self.push_result["reason"] == "accel_braking_pulse":
            diagnostic.push_result(self._match_locked(yaw), self.goals.get(self.team), side_push=False)
        if self.phase == "side_retreat" and diagnostic.side_push_completed:
            diagnostic.push_result(self._match_locked(yaw), self.goals.get(self.opponent), side_push=True)

    def _seek_target(self, now, yaw, rate, fresh):
        target = self._candidate(yaw) if fresh else None
        front = self.vision.opponent_front_range
        if (fresh and target is None and self.phase in ("scan_half", "scan_full", "advance")
                and not self.departing_home and now >= self.end_check_retry_at
                and math.cos(yaw) >= .75 and self.vision.opponent_front_ahead is True
                and front is not None and .65 <= front <= 1.30):
            self._begin_opponent_near_check(None, now, yaw)
            return STOP
        return self._search(now, yaw, rate, target)

    def video_overlay(self):
        overlay = super().video_overlay()
        if self.phase.startswith("recover_") and self.lock is not None and self.stamp - self.last_seen <= .26:
            overlay["target"] = dict(pixel=self.lock.pixel, points=self.target_points)
        overlay["flowchart"] = True
        overlay["clock_stage"] = stage(self.now) if self.timed_strategy else "STANDARD"
        if self.intent is not None:
            overlay["intent"] = self.intent.intent
            overlay["target_eta_s"] = round(self.intent.seconds,1)
        if self.stamp is not None:
            overlay["home_goal_excluded"] = len(self.in_goals.get(self.team, ()))
        if (self.phase in ("approach", "side_retreat", "side_extract")
                and self.lock is not None and self.stamp - self.last_seen <= .26):
            overlay["target"] = dict(pixel=self.lock.pixel, points=self.target_points)
        if self.phase == "orbit_home" and self.reversed_orbit:
            overlay["orbit_retry"] = True
        if self.phase == "pick_up":
            overlay["return_pickup"] = self.pickup_visible
        if self.phase == "side_extract":
            overlay["side_extract"] = self.extract_reason
            if self.extract_reason == "opponent_near_check":
                overlay["side_extract_step"] = "opponent_near_check"
            elif self.extract_reason in OWN_START_ROUTES or self.extract_reason in ARC_EXTRACT_ROUTES:
                overlay["side_extract_step"] = self.extract_step
            elif self.extract_reason in START_LOOK_ROUTES:
                overlay["side_extract_step"] = (
                    "start_review_backoff" if self.extract_review_backoff is not None
                    else "start_review_near" if self.extract_review_since is not None
                    else "identify_start_half")
        return overlay

    def act(self, obs):
        action = self._act(obs)
        if self.recovery is not None:
            replacement = self._respond(obs["time_s"], obs["yaw_from_start_rad"],
                                        allow_action=self._valid_recovery_frame)
            if replacement is not None:
                action = replacement
        if self.diagnostics is not None:
            self.diagnostics.command = tuple(action["motor_pwm"])
        return self._remember_command(action)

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
            self.end_check_retry_at = 0.
            self.vision.reset()
            self.stamp = None
            self.impact_samples.clear()
            self.impact_startup_samples = 0
            self.departing_home = False
            self.still_reference, self.last_motion = None, False
            if self.recovery is not None:
                self.recovery.reset(self, now)
            if self.diagnostics is not None:
                self.diagnostics.reset()
            if first_start:
                self.lock = None
                self._enter("opening_forward", now, reset_monitor=True)
            else:
                self._start_search(now, yaw, reset_monitor=True)
        stamp = obs["image_time_s"]
        if now >= MATCH_SECONDS or stamp is None or obs["rgb"] is None or now - stamp > .35:
            self.last_motion, self.still_reference = False, None
            return STOP
        self._valid_recovery_frame = True
        fresh = stamp != self.stamp
        if fresh:
            self.stamp = stamp
            self.disks, self.goals, self.in_goals, _, self.wall = self.vision.inspect(
                obs["rgb"], self.team, debug=self.video_debug, wide_detection=True, fill_own_goal=True,
                start_yaw=yaw)
            if self.video_debug:
                self.vision.paint_lines["field_boundary"] = self.vision.wall_lines(yaw)
            if self.diagnostics is not None:
                self._observe_scene(stamp, yaw, obs["rgb"])
            if (self.phase in self.HOME_PUSH_PHASES
                    or self.phase in ("orbit_home", "orbit_side", "side_push", "side_extract", "face_home")):
                edge_relock = (self.phase == "side_extract" and self.extract_reason in EDGE_EXTRACT_ROUTES
                               and self.extract_step == "edge_relock")
                tracked = None if edge_relock else self._reassociate(now, yaw)
                if self.diagnostics is not None and self.phase.startswith("orbit"):
                    self._observe_target_zone(tracked)
        samples = obs.get("accel_x_m_s2", ())
        braking_pulse = self._braking_pulse(samples)
        impact = braking_pulse is not None
        if self.phase in self.HOME_PUSH_PHASES and self.diagnostics is not None:
            self.diagnostics.wall_push(now, yaw, rate, obs["rgb"], fresh, self.wall,
                                       samples, impact, self.vision)
        if self.recovery is not None:
            if (command := self._respond(now, yaw)) is not None:
                return command
            if self.recovery.active is not None:
                return self.recovery.step(self, now, yaw, rate, fresh)
        if (fresh and self.phase.startswith("orbit")
                and self.lock in self.in_goals.get(self.team, ())):
            self._start_search(now, yaw)
        if self.phase == "opening_forward":
            if now - self.since < OPENING_ADVANCE_S:
                return self._drive(.22, 0., 0., yaw, rate)
            if self.diagnostics is not None:
                self.diagnostics.opening_complete()
                if (command := self._respond(now, yaw)) is not None:
                    return command
            self._enter("opening_left", now)
        if self.phase == "opening_left":
            if self.diagnostics is not None:
                self.diagnostics.turn(yaw, OPENING_LEFT_HEADING, 5.)
            if abs(wrap(OPENING_LEFT_HEADING - yaw)) > math.radians(5.) or abs(rate) > .28:
                if not self._state_timed_out(now):
                    return self._drive(0., 0., OPENING_LEFT_HEADING, yaw, rate)
            self._start_search(now, yaw)
        if self.phase in ("leave_home", "scan_half", "scan_full", "face_zero", "advance"):
            return self._seek_target(now, yaw, rate, fresh)
        if self.phase == "approach":
            return self._approach(now, yaw, rate, fresh=fresh)
        if self.phase == "side_extract":
            return self._side_extract(now, yaw, rate, fresh, impact, obs["rgb"])
        if self.phase.startswith("orbit"):
            near_wall = self.wall is not None and self.wall < .28
            stalled = fresh and self._stalled(now, yaw, obs["rgb"])
            if self.phase == "orbit_home" and fresh:
                tracked = self.last_seen == now
                boundary = None
                predicted_block = False
                if tracked:
                    walls = self._wall_offsets(yaw)
                    boundary = self._boundary_reason(self.lock, yaw, walls)
                    bearing = math.atan2(self.lock.lateral, self.lock.forward)
                    # Once the target is in the homeward quarter of the orbit,
                    # finish lining up. Predicted rear clearance no longer
                    # decides whether the car can get behind the disk.
                    if abs(wrap(yaw + bearing - self.push_yaw)) >= math.pi / 4:
                        space = self._rear_space(self.lock, yaw, walls)
                        predicted_block = space is not None and space < 0.
                self.orbit_boundary_frames = (
                    self.orbit_boundary_frames + 1 if boundary == self.orbit_boundary_reason else 1
                ) if boundary is not None else 0
                self.orbit_boundary_reason = boundary
                self.orbit_blocked_frames = self.orbit_blocked_frames + 1 if predicted_block else 0
                if tracked:
                    if (self.orbit_boundary_frames >= 2 or self.orbit_blocked_frames >= 2
                            or (stalled and self.orbit_forward < -.025)):
                        reason = (boundary if self.orbit_boundary_frames >= 2 else
                                  "rear_space" if self.orbit_blocked_frames >= 2 else "reverse_stall")
                        self._route_side_extract(self.lock, now, yaw, walls, reason)
                        return STOP
            wall_impact = near_wall and impact and self.last_motion
            contact = now - self.since >= .45 and (stalled or wall_impact)
            wall_blocked = near_wall and self.orbit_forward > .025 and (wall_impact or stalled)
            return self._place(now, yaw, rate, fresh, contact, wall_blocked=wall_blocked)
        if self.phase == "side_push":
            if self.raiding and fresh:
                exited = (self.last_seen==now and self.lock is not None and self.opponent in self.goals
                          and self.lock not in self.in_goals.get(self.opponent, ()))
                self.denial_exit_frames = self.denial_exit_frames + 1 if exited else 0
            if (self.denial_exit_frames>=2 or (now - self.since >= .40 and impact)
                    or now - self.since >= 4.):
                if self.diagnostics is not None:
                    self.diagnostics.side_push_completed = now - self.since >= .40 and impact
                self._enter("side_retreat", now)
                return self._drive(-.14, 0., self.push_yaw, yaw, rate)
            tracked = self.lock is not None and now - self.last_seen <= .25
            lateral = max(-.09, min(.09, self.lock.lateral)) if tracked else 0.
            return self._drive(.18, lateral, self.push_yaw, yaw, rate)
        if self.phase == "side_retreat":
            if now - self.since < .65:
                return self._drive(-.14, 0., self.push_yaw, yaw, rate)
            if self.raiding:
                self._start_search(now,yaw)
                return self._search(now,yaw,rate,None)
            self._enter("face_home", now)
        if self.phase == "face_home":
            if self.diagnostics is not None:
                self.diagnostics.turn(yaw, HOME, math.degrees(.09))
            if abs(wrap(HOME - yaw)) > .09 or abs(rate) > .28:
                if not self._state_timed_out(now):
                    return self._drive(0., 0., HOME, yaw, rate)
                self._start_search(now, yaw, full=True)
                return self._search(now, yaw, rate, None)
            self._start_home_push(now)
            # The side route returns home even when the pushed disk is below the camera.
            self.home_near = True
        if self.phase == "back_up":
            if now - self.since < BACK_UP_S:
                return self._drive(-BACK_UP_M_S, 0., HOME, yaw, rate)
            self._start_search(now, yaw, leaving_home=True)
            return self._search(now, yaw, rate, None)
        if self.phase in self.HOME_PUSH_PHASES:
            elapsed = now - self.push_started_at
            if (self.home_wall_look_since is not None and self.phase == "push_back"
                    and elapsed < PUSH_TIMEOUT_S):
                if (look := self._look_for_home_wall(now, yaw, rate, fresh)) is not None:
                    return look
            goal = self.goals.get(self.team)
            entrance_confirmed = self.goal_entry_seen or self._at_home_entry(goal)
            if self.phase != "push_home" and entrance_confirmed and elapsed < PUSH_TIMEOUT_S:
                self.goal_entry_seen = True
                self._enter("push_home", now)
            if self.diagnostics is not None:
                self.diagnostics.delivery(elapsed, entrance_confirmed)
                if self.since > self.push_started_at and elapsed >= PUSH_TIMEOUT_S:
                    self.exception_monitor.signal("PUSH_TIMEOUT", delivery_elapsed_s=elapsed)
                if (command := self._respond(now, yaw)) is not None:
                    return command
            pickup_lateral = None
            search_motion = None
            if self.phase != "push_home" and elapsed < PUSH_TIMEOUT_S:
                search_motion = self._find_home_entry(yaw)
                if self.phase == "push_back" and search_motion is None:
                    if (look := self._look_for_home_wall(now, yaw, rate, fresh)) is not None:
                        return look
                lane, count = (return_pickup(self.disks, self._home_excluded())
                               if search_motion is None and not self.near_back_edge
                               and (goal is None or goal.forward > PICK_UP_ENTRY_PRIORITY_M)
                               else (0., 0))
                destination = "pick_up" if count else "push_back"
                if self.phase != destination:
                    self._enter(destination, now)
                if count:
                    self.pickup_visible = count
                    pickup_lateral = lane
            return self._push_home(now, yaw, rate, braking_pulse, pickup_lateral=pickup_lateral,
                                   search_motion=search_motion)
        if self.phase == "retreat":
            if now - self.since < 1.4:
                return self._drive(-.20, 0., HOME, yaw, rate)
            if self.diagnostics is not None:
                self.diagnostics.clearance(self.goals.get(self.team), self.disks)
                if (command := self._respond(now, yaw)) is not None:
                    return command
            self._start_search(now, yaw, leaving_home=True)
            return self._search(now, yaw, rate, None)
        raise RuntimeError(f"Unknown diagram phase {self.phase}")
