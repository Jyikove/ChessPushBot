"""Exception arbitration and bounded recovery states for the diagram policy."""
from dataclasses import dataclass
import math

from core import wrap
from ..execution.drive import motor_action
from ..settings import HOME_HEADING as HOME
from .diagnostics import HOME_PUSH_PHASES, ORBIT_PHASES, SEARCH_PHASES, inside_goal


PRIORITY = (
    "WALL_PUSH_BLOCKED", "MOTION_NO_PROGRESS", "ORBIT_ROUTE_CONFLICT", "SCORE_ZONE_CONFLICT",
    "RETREAT_CLEARANCE_TIMEOUT", "PUSH_COMPLETION_CONFLICT", "TARGET_ALREADY_SCORED",
    "TARGET_LOST", "TURN_OSCILLATION", "TARGET_RELOCK_LOOP",
    "OPENING_ADVANCE_UNCONFIRMED", "PUSH_TIMEOUT", "ORBIT_TIMEOUT",
    "APPROACH_TIMEOUT", "SCORE_ZONE_SEARCH_TIMEOUT", "TURN_TIMEOUT", "SEARCH_TIMEOUT",
)

LATE_TRANSITIONS = {
    "TARGET_LOST": SEARCH_PHASES,
    "TARGET_ALREADY_SCORED": SEARCH_PHASES,
    "OPENING_ADVANCE_UNCONFIRMED": {"opening_left"},
    "PUSH_TIMEOUT": {"retreat", "side_retreat"},
    "ORBIT_TIMEOUT": SEARCH_PHASES,
}


@dataclass(frozen=True)
class Attempt:
    report_id: int
    name: str
    phase: str
    source: str
    started: float
    end: float
    deadline: float
    action: str | None
    action_id: int | None
    heading: float
    direction: int
    side_push: bool
    resume_side_orbit: bool = False
    move_search_position: bool = False


class FlowRecovery:
    def __init__(self, profile):
        self.cfg = profile["recovery"]
        self.enabled = frozenset(self.cfg["enabled"])
        unknown = self.enabled.difference(PRIORITY)
        if unknown:
            raise ValueError(f"Unknown enabled recovery rules: {sorted(unknown)}")
        self.active = None
        self.events = []
        self.handled_at = None
        self._serial = 0
        self._used = set()

    def logs(self):
        events, self.events = self.events, []
        return events

    def finish(self, policy, now, outcome, reason, *, progress=None):
        a = self.active
        self.events.append(dict(event="result", id=a.report_id, name=a.name, time_s=now,
                                state=policy.phase, outcome=outcome, reason=reason,
                                verified_progress_m=policy.diagnostics.verified_progress if progress is None else progress))
        self.active = None

    def reset(self, policy, now):
        if self.active is not None:
            self.finish(policy, now, "interrupted", "referee_reset")
        self._used.clear()
        self.handled_at = None

    def _deadline(self, policy, report):
        if report.action_deadline_s is not None:
            return report.action_deadline_s
        return report.entered_s + policy.exception_monitor.profile["states"][report.state][0]

    def process(self, policy, reports, now, yaw, *, allow_action=True):
        incoming = []
        for report in reports:
            self._serial += 1
            name = report.exception_name or report.code
            if name == "ACTION_TIMEOUT" and report.action_name in ("opening", "deliver_home", "side_delivery"):
                name = "TURN_TIMEOUT" if report.action_name == "opening" else "PUSH_TIMEOUT"
            deadline = self._deadline(policy, report)
            row = dict(event="decision", id=self._serial, time_s=now, detected_s=report.detected_s,
                       name=name, code=report.code, scope=report.scope,
                       reported_state=report.state, state_before=policy.phase,
                       action=report.action_name, action_id=report.action_instance_id,
                       deadline_s=deadline, evidence=report.evidence)
            incoming.append((row, report))
        incoming.sort(key=lambda pair: PRIORITY.index(pair[0]["name"])
                      if pair[0]["name"] in PRIORITY else len(PRIORITY))

        command = None
        for row, report in incoming:
            name = row["name"]
            if not allow_action:
                disposition = "no_fresh_observation"
            elif name not in PRIORITY:
                disposition = "no_recovery_rule"
            elif name not in self.enabled:
                disposition = "report_only"
            elif self.handled_at == now:
                disposition = "same_tick_priority"
            elif self.active is not None:
                disposition = "recovery_already_running"
            elif (report.state != policy.phase and policy.phase not in LATE_TRANSITIONS.get(name, ())):
                disposition = "state_already_changed"
            else:
                self.handled_at = now
                route_conflict = "ORBIT_ROUTE_CONFLICT" in self.enabled and any(
                                     other["name"] == "ORBIT_ROUTE_CONFLICT"
                                     and other_report.action_instance_id == report.action_instance_id
                                     for other, other_report in incoming)
                command, outcome, reason = self._choose(policy, report, row, now, yaw, route_conflict)
                row.update(outcome=outcome, reason=reason)
                disposition = "handled"
            row.update(disposition=disposition, state_after=policy.phase)
            self.events.append(row)
        return command

    def _search(self, policy, now, yaw, *, new=False):
        policy._start_search(now, yaw, reset_monitor=new)
        return motor_action((0., 0.), .9 * policy.search_direction)

    def _choose(self, policy, report, row, now, yaw, route_conflict):
        name, source, deadline = row["name"], report.state, row["deadline_s"]
        evidence = report.evidence or {}
        still_tracked = policy.lock is not None and now - policy.last_seen <= .35
        search = source in SEARCH_PHASES or source == "approach"
        side = source in ("side_push", "side_retreat", "side_extract")
        if name == "WALL_PUSH_BLOCKED" and source in HOME_PUSH_PHASES:
            if not (policy.goal_entry_seen or policy._at_home_entry(policy.goals.get(policy.team))):
                policy._enter("back_up", now)
                return motor_action((-.17, 0.), 0.), "replanned", "wall_blocked_before_entry"
            policy.push_result = dict(reason="wall_push_blocked", time_s=now)
            policy._enter("retreat", now)
            return motor_action((-.17, 0.), 0.), "replanned", "stop_pressing_wall_and_retreat"
        if name in ("TARGET_LOST", "TARGET_ALREADY_SCORED", "OPENING_ADVANCE_UNCONFIRMED"):
            if policy.phase in SEARCH_PHASES and source != policy.phase:
                return None, "replanned", "normal_state_already_released_target"
            return self._search(policy, now, yaw), "replanned", "release_target_and_search"
        if name == "ORBIT_TIMEOUT" and policy.phase in SEARCH_PHASES and policy.phase != source:
            return None, "replanned", "normal_state_already_ended_orbit"

        if now >= deadline:
            return self._search(policy, now, yaw, new=True), "abandoned", "original_deadline_expired"

        if name == "ORBIT_ROUTE_CONFLICT" and still_tracked:
            if source == "orbit_home":
                if not self._take(report, "orbit_route"):
                    return self._search(policy, now, yaw), "abandoned", "route_already_corrected"
                raiding = policy.raiding
                policy._begin_side_extract(policy.lock, now, yaw, policy._wall_offsets(yaw),
                                           "opponent_goal", raid=raiding)
                return motor_action((0., 0.), 0.), "replanned", "same_target_side_extraction"
        if name == "APPROACH_TIMEOUT" and still_tracked and evidence.get("pile_moves_with_vehicle"):
            disk = policy.lock
            policy._lock(disk, now, side_only=disk in policy.in_goals.get(policy.opponent, ()),
                         scan_target=True, yaw=yaw)
            policy.reversed_orbit = False
            return motor_action((0., 0.), 0.), "replanned", "loaded_pile_begin_orbit"

        heading, direction = yaw, 1
        if name == "MOTION_NO_PROGRESS":
            mode = "recover_escape"
            prior = evidence.get("commanded_pwm", ())
            direction = -1 if sum(prior) >= 0 else 1
        elif name in ("TURN_TIMEOUT", "TURN_OSCILLATION"):
            mode = "recover_turn"
            heading = math.radians(evidence.get("target_yaw_deg", {
                "opening_left": 90., "face_home": 180., "face_zero": 0.,
            }.get(source, math.degrees(yaw))))
            if name == "TURN_TIMEOUT" and abs(wrap(heading-yaw)) > math.radians(25):
                return self._search(policy, now, yaw), "abandoned", "turn_too_far_for_trim"
        elif name in ("SCORE_ZONE_SEARCH_TIMEOUT", "SCORE_ZONE_CONFLICT"):
            mode = "recover_entry"
            heading = HOME
            direction = self._lane(policy, policy.goals.get(policy.team))
        elif name in ("PUSH_TIMEOUT", "PUSH_COMPLETION_CONFLICT"):
            mode = "recover_push"
            heading = policy.push_yaw if side else HOME
            direction = -1
        elif name == "RETREAT_CLEARANCE_TIMEOUT":
            mode = "recover_clearance"
            heading = HOME
            direction = -1
        elif name in ("SEARCH_TIMEOUT", "TARGET_RELOCK_LOOP", "APPROACH_TIMEOUT"):
            mode = "recover_search"
            direction = self._lane(policy, None)
        else:
            return self._search(policy, now, yaw), "abandoned", "no_valid_retry_geometry"

        budget_kind = "delivery_recheck" if mode in ("recover_entry", "recover_push") else mode
        if not self._take(report, budget_kind):
            return self._search(policy, now, yaw, new=(search and name == "SEARCH_TIMEOUT")), "abandoned", "retry_already_used"
        self.active = Attempt(row["id"], name, mode, source, now,
                              min(deadline, now + self.cfg["durations_s"][mode]), deadline,
                              report.action_name, report.action_instance_id, heading, direction, side,
                              resume_side_orbit=source in ORBIT_PHASES and route_conflict,
                              move_search_position=name == "SEARCH_TIMEOUT" and not evidence.get("saw_detection"))
        policy._enter(mode, now, action_override=report.action_name)
        return motor_action((0., 0.), 0.), "pending", "recovery_started"

    def _take(self, report, kind):
        key = (report.action_instance_id or report.state_instance_id, kind)
        if key in self._used:
            return False
        self._used.add(key)
        return True

    @staticmethod
    def _lane(policy, goal):
        if goal is not None and abs(goal.lateral) > .06:
            return 1 if goal.lateral > 0 else -1
        obstacle = min(policy.disks, default=None, key=lambda d: math.hypot(d.forward, d.lateral))
        if obstacle is not None and math.hypot(obstacle.forward, obstacle.lateral) < .45:
            return -1 if obstacle.lateral >= 0 else 1
        return getattr(policy, "search_direction", 1)

    def step(self, policy, now, yaw, rate, fresh):
        a = self.active
        if now >= a.deadline:
            command = self._search(policy, now, yaw, new=True)
            self.finish(policy, now, "abandoned", "original_deadline_expired")
            return command
        home_goal = policy.goals.get(policy.team)
        clean = not isinstance(getattr(policy.vision, "goal_contradiction", None), dict)
        mode = a.phase
        elapsed = now - a.started
        if mode == "recover_turn":
            error = wrap(a.heading - yaw)
            if abs(error) <= math.radians(5) and abs(rate) < .22:
                if a.source == "face_home":
                    policy._start_home_push(now)
                    policy.home_near = True
                elif a.source == "face_zero":
                    policy._enter("advance", now)
                else:
                    self._search(policy, now, yaw)
                self.finish(policy, now, "verified", "heading_settled")
                return motor_action((0., 0.), 0.)
            if now < a.end:
                turn = max(-.66, min(.66, 1.7 * error - .25 * rate))
                return motor_action((0., 0.), turn)

        if mode in ("recover_entry", "recover_push"):
            clearing = mode == "recover_push" and elapsed < self.cfg["push_backoff_s"]
            goal = policy.goals.get(policy.opponent) if a.side_push else home_goal
            valid = (clean or a.side_push) and goal is not None and goal.forward < .75 and abs(goal.lateral) < .24
            disk = policy._match_locked(yaw) if fresh else None
            before_entry = disk is not None and goal is not None and disk.forward <= goal.forward - .04
            can_push = valid and (mode == "recover_entry" or
                                  (inside_goal(disk, goal) if a.side_push else before_entry))
            if fresh and not clearing and can_push:
                if disk is not None:
                    policy._set_approach_target(disk, now, yaw)
                if a.side_push:
                    policy._enter("side_push", now)
                else:
                    policy._start_home_push(now)
                    policy.home_near = True
                self.finish(policy, now, "verified", "entry_reacquired" if mode == "recover_entry"
                            else "target_confirmed_outside_intended_result")
                return motor_action((0., 0.), 0.)
            if now < a.end:
                return policy._drive(-.15 if clearing else 0., 0. if clearing else a.direction * .15,
                                     a.heading, yaw, rate)

        if mode == "recover_clearance":
            if fresh and clean and home_goal is not None and home_goal.forward >= self.cfg["clearance_m"]:
                blocked = any(0. < d.forward < self.cfg["clearance_m"] and abs(d.lateral) <= .19 for d in policy.disks)
                if not blocked:
                    policy._start_search(now, yaw, leaving_home=True)
                    self.finish(policy, now, "verified", "visual_turn_clearance")
                    return motor_action((0., 0.), 0.)
            if now < a.end:
                return policy._drive(-.17, 0., a.heading, yaw, rate)

        if mode == "recover_escape":
            if policy.diagnostics.verified_progress >= self.cfg["escape_progress_m"]:
                progress = policy.diagnostics.verified_progress
                disk = policy._match_locked(yaw) if a.resume_side_orbit else None
                if disk is not None and disk in policy.in_goals.get(policy.opponent, ()):
                    policy._lock(disk, now, side_only=True, scan_target=True, yaw=yaw, raid=policy.raiding)
                    policy.reversed_orbit = False
                    policy.denial_exit_frames = 0
                    command = motor_action((0., 0.), 0.)
                elif (a.source in HOME_PUSH_PHASES and clean and home_goal is not None
                      and home_goal.forward < .55):
                    policy._start_home_push(now)
                    policy.home_near = True
                    command = motor_action((0., 0.), 0.)
                else:
                    command = self._search(policy, now, yaw)
                self.finish(policy, now, "verified", "departure_seen_in_floor_flow", progress=progress)
                return command
            if now < a.end:
                if a.direction > 0 and (policy.wall is None or policy.wall < .30):
                    return policy._drive(0., .15 * self._lane(policy, None), a.heading, yaw, rate)
                return policy._drive(.18 * a.direction, 0., a.heading, yaw, rate)

        if mode == "recover_search" and now < a.end:
            open_ahead = policy.wall is not None and policy.wall > .40
            forward = .13 if a.move_search_position and open_ahead else 0.
            lateral = (.12 if forward else .17) * a.direction
            return policy._drive(forward, lateral, a.heading, yaw, rate)

        command = self._search(policy, now, yaw)
        self.finish(policy, now, "replanned" if mode == "recover_search" else "unverified",
                    "viewpoint_changed" if mode == "recover_search" else "retry_ended_without_confirmation")
        return command
