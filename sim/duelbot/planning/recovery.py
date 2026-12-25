"""Exception arbitration and bounded recovery states for the diagram policy."""
from dataclasses import dataclass, replace
import math

from core import wrap
from ..execution.drive import motor_action
from ..settings import HOME_HEADING as HOME
from ..perception.opponent_vehicle import (
    blade_clear_of_heading, close_vehicle_mask, escape_background, lateral_background, observe_sim_vehicle,
)
from .diagnostics import HOME_PUSH_PHASES, ORBIT_PHASES, SEARCH_PHASES, STALL_RETRY_PHASES


PRIORITY = (
    "VEHICLE_DEADLOCK", "WALL_PUSH_BLOCKED", "ACTION_STALLED", "DRIVE_BLOCKED_UNKNOWN",
    "MOTION_NO_PROGRESS", "SCORE_ZONE_CONFLICT",
    "RETREAT_CLEARANCE_TIMEOUT", "PUSH_COMPLETION_CONFLICT", "TARGET_ALREADY_SCORED",
    "TARGET_LOST", "TURN_OSCILLATION", "TARGET_RELOCK_LOOP",
    "OPENING_ADVANCE_UNCONFIRMED", "PUSH_TIMEOUT", "ORBIT_TIMEOUT",
    "APPROACH_TIMEOUT", "SCORE_ZONE_SEARCH_TIMEOUT", "TURN_TIMEOUT", "SEARCH_TIMEOUT",
)

STALL_BACKOFF_S = .5
STALL_BACKOFF_M_S = .17

LATE_TRANSITIONS = {
    "TARGET_LOST": SEARCH_PHASES,
    "TARGET_ALREADY_SCORED": SEARCH_PHASES,
    "OPENING_ADVANCE_UNCONFIRMED": {"turn_left_90"},
    "PUSH_TIMEOUT": {"reverse_after_push", "back_off_wall"},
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
    move_search_position: bool = False
    requires_vehicle_clearance: bool = False


class FlowRecovery:
    def __init__(self, profile):
        self.cfg = profile["recovery"]
        self.push_timeout_s = profile["states"]["push_toward_goal"][0]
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
            if name == "ACTION_TIMEOUT" and report.action_name in ("opening", "deliver_home"):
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
                command, outcome, reason = self._choose(policy, report, row, now, yaw)
                row.update(outcome=outcome, reason=reason)
                disposition = "handled"
            row.update(disposition=disposition, state_after=policy.phase)
            self.events.append(row)
        return command

    def _search(self, policy, now, yaw, *, new=False, leaving_home=False):
        policy._start_search(now, yaw, reset_monitor=new, leaving_home=leaving_home)
        if leaving_home:
            return motor_action((0., 0.), 0.)
        return motor_action((0., 0.), .9 * policy.search_direction)

    def _choose(self, policy, report, row, now, yaw):
        name, source, deadline = row["name"], report.state, row["deadline_s"]
        evidence = report.evidence or {}
        still_tracked = policy.lock is not None and now - policy.last_seen <= .35
        search = source in SEARCH_PHASES or source == "approach_target"
        if name == "ACTION_STALLED":
            if source not in STALL_RETRY_PHASES:
                return None, "ignored", "outside_stall_retry_states"
            deadline = min(deadline, policy.stall_retry_deadline())
            row["deadline_s"] = deadline
            backoff_end = now + self.cfg.get("stall_backoff_s", STALL_BACKOFF_S)
            if backoff_end >= deadline:
                return None, "abandoned", "not_enough_time_to_retry"
            if not self._take(report, "reverse_to_retry"):
                return None, "abandoned", "retry_already_used"
            self.active = Attempt(row["id"], name, "reverse_to_retry", source, now,
                                  backoff_end, deadline, report.action_name,
                                  report.action_instance_id, yaw, -1)
            policy.still_reference = None
            return policy._drive(-STALL_BACKOFF_M_S, 0., yaw, yaw, 0.), "pending", "reverse_then_retry"
        if name in ("VEHICLE_DEADLOCK", "DRIVE_BLOCKED_UNKNOWN") and now < deadline:
            # Keep the parent state and its clocks alive throughout the maneuver.
            vehicle_near = name == "VEHICLE_DEADLOCK"
            if not vehicle_near and policy.escape_rgb is not None:
                lane = close_vehicle_mask(policy.escape_rgb)[50:200, 90:230]
                vehicle_near = (lane != 0).mean() >= .25
            if (vehicle_near and source in HOME_PUSH_PHASES
                    and not self._take(report, "vehicle_escape")):
                policy._start_search(now, yaw)
                return motor_action((0., 0.), 0.), "replanned", "vehicle_blocked_again_search_here"
            x, _, width, _ = evidence.get("opponent_box_xywh", (0, 0, 0, 0))
            direction = 1 if x + width / 2 > 180 else -1
            self.escape_unload = (-.15, 0.)
            if name == "DRIVE_BLOCKED_UNKNOWN" or evidence.get("method") in ("visible_opponent_mismatch", "suspected_side_contact"):
                f, l = evidence.get("forward_pwm", 0.), evidence.get("lateral_pwm", 0.)
                magnitude = math.hypot(f, l)
                if magnitude >= 25.:
                    self.escape_unload = (-.15 * f / magnitude, -.15 * l / magnitude)
                    if abs(l) > 15.:
                        direction = -1 if l > 0. else 1
                else:
                    self.escape_unload = (0., 0.)
            left = (-math.sin(yaw), math.cos(yaw))
            for (axis, sign), distance in sorted(policy._wall_offsets(yaw).items(),
                                                 key=lambda item: item[1]):
                if distance < .35 and abs(left[axis]) > .55:
                    direction = -1 if sign * left[axis] > 0 else 1
                    break
            self.active = Attempt(row["id"], name, "break_deadlock", source, now,
                                  min(now + 1.85, deadline), deadline, report.action_name,
                                  report.action_instance_id, yaw, direction,
                                  requires_vehicle_clearance=vehicle_near)
            self.escape_direction = direction
            self.escape_stationary = 0.
            self.escape_background = None
            self.escape_motion = 0.
            self.escape_clearance = 0.
            self.escape_straddled = x < 160 < x + width
            self.escape_frame = None
            reason = ("close_vehicle_unload_then_diagonal" if vehicle_near and name == "DRIVE_BLOCKED_UNKNOWN"
                      else "unload_then_diagonal")
            return policy._drive(*self.escape_unload, yaw, yaw, 0.), "pending", reason
        if name == "WALL_PUSH_BLOCKED" and source in HOME_PUSH_PHASES:
            if not (policy.goal_entry_seen or policy._at_home_entry(policy.goals.get(policy.team))):
                policy._enter("back_off_wall", now)
                return motor_action((-.17, 0.), 0.), "replanned", "wall_blocked_before_entry"
            policy.push_result = dict(reason="wall_push_blocked", time_s=now)
            policy._enter("reverse_after_push", now)
            return motor_action((-.17, 0.), 0.), "replanned", "stop_pressing_wall_and_retreat"
        if name in ("TARGET_LOST", "TARGET_ALREADY_SCORED", "OPENING_ADVANCE_UNCONFIRMED"):
            if policy.phase in SEARCH_PHASES and source != policy.phase:
                return None, "replanned", "normal_state_already_released_target"
            return self._search(policy, now, yaw), "replanned", "release_target_and_search"
        if name == "ORBIT_TIMEOUT" and policy.phase in SEARCH_PHASES and policy.phase != source:
            return None, "replanned", "normal_state_already_ended_orbit"

        if now >= deadline:
            command = self._search(policy, now, yaw, new=True,
                                   leaving_home=(name == "RETREAT_CLEARANCE_TIMEOUT"))
            return command, "abandoned", "original_deadline_expired"

        if name == "APPROACH_TIMEOUT" and still_tracked and evidence.get("pile_moves_with_vehicle"):
            disk = policy.lock
            policy._lock(disk, now, scan_target=True, yaw=yaw)
            policy.reversed_orbit = False
            return motor_action((0., 0.), 0.), "replanned", "loaded_pile_begin_orbit"

        heading, direction = yaw, 1
        if name == "MOTION_NO_PROGRESS":
            mode = "escape_blockage"
            prior = evidence.get("commanded_pwm", ())
            direction = -1 if sum(prior) >= 0 else 1
        elif name in ("TURN_TIMEOUT", "TURN_OSCILLATION"):
            mode = "correct_heading"
            heading = math.radians(evidence.get("target_yaw_deg", {
                "turn_left_90": 90.,
                "turn_to_patrol": math.degrees(policy.patrol.heading if policy.patrol.heading is not None else yaw),
            }.get(source, math.degrees(yaw))))
            if name == "TURN_TIMEOUT" and abs(wrap(heading-yaw)) > math.radians(25):
                return self._search(policy, now, yaw), "abandoned", "turn_too_far_for_trim"
        elif name in ("SCORE_ZONE_SEARCH_TIMEOUT", "SCORE_ZONE_CONFLICT"):
            mode = "reacquire_goal"
            heading = HOME
            direction = self._lane(policy, policy.goals.get(policy.team))
        elif name in ("PUSH_TIMEOUT", "PUSH_COMPLETION_CONFLICT"):
            mode = "retry_goal_push"
            heading = HOME
            direction = -1
        elif name == "RETREAT_CLEARANCE_TIMEOUT":
            mode = "clear_turn_space"
            heading = HOME
            direction = -1
        elif name in ("SEARCH_TIMEOUT", "TARGET_RELOCK_LOOP", "APPROACH_TIMEOUT"):
            mode = "shift_search_view"
            direction = self._lane(policy, None)
        else:
            return self._search(policy, now, yaw), "abandoned", "no_valid_retry_geometry"

        budget_kind = "delivery_recheck" if mode in ("reacquire_goal", "retry_goal_push") else mode
        if not self._take(report, budget_kind):
            command = self._search(policy, now, yaw, new=(search and name == "SEARCH_TIMEOUT"),
                                   leaving_home=(mode == "clear_turn_space"))
            return command, "abandoned", "retry_already_used"
        self.active = Attempt(row["id"], name, mode, source, now,
                              min(deadline, now + self.cfg["durations_s"][mode]), deadline,
                              report.action_name, report.action_instance_id, heading, direction,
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

    def _escape_vehicle(self, policy, now, yaw, rate, fresh):
        a = self.active
        elapsed = now - a.started
        confirmed_vehicle = a.requires_vehicle_clearance
        if policy.phase != a.source:
            self.finish(policy, now, "interrupted", "parent_state_changed")
            return motor_action((0., 0.), 0.)
        if now >= a.end:
            if confirmed_vehicle and a.source in HOME_PUSH_PHASES:
                return self._begin_delivery_recheck(policy, now)
            if a.source in HOME_PUSH_PHASES:
                policy._enter("reverse_after_push", now)
            else:
                self._search(policy, now, yaw)
            self.finish(policy, now, "unverified", "escape_window_expired")
            return motor_action((0., 0.), 0.)
        if elapsed < (.35 if confirmed_vehicle else .25):
            return policy._drive(*self.escape_unload, a.heading, yaw, rate)
        direction = self.escape_direction
        if fresh and policy.lock_floor_frame is not None:
            current = policy.lock_floor_frame
            previous = self.escape_frame
            old_background = self.escape_background
            self.escape_frame = current
            self.escape_background = escape_background(policy.escape_rgb) if policy.escape_rgb is not None else None
            if previous is not None:
                dt = current[0] - previous[0]
                angle = wrap(current[2] - previous[2])
                motion = (policy.vision.floor_motion(previous[3], current[3], angle, dt)
                          if 0 < dt <= .35 else None)
                background = (lateral_background(old_background, self.escape_background, direction, angle, policy.vision)
                              if old_background is not None and self.escape_background is not None
                              and 0 < dt <= .35 else None)
                floor_moving = motion is not None and -direction * motion[1] > .025 * dt
                moving = floor_moving or background == "moving"
                stationary = (motion is not None and abs(angle) < .012 and math.hypot(*motion[:2]) < .015 * dt
                              or background == "stationary")
                self.escape_motion = self.escape_motion + dt if moving else 0.
                self.escape_stationary = self.escape_stationary + dt if stationary and not moving else 0.
                clear = (self.escape_straddled and self.escape_background is not None
                         and 0 < dt <= .35 and blade_clear_of_heading(self.escape_background[0],
                             wrap(yaw - a.heading), direction, policy.vision))
                formerly_clear = (clear and old_background is not None and blade_clear_of_heading(
                    old_background[0], wrap(previous[2] - a.heading), direction, policy.vision))
                self.escape_clearance = self.escape_clearance + dt if formerly_clear else 0.
                lane_clear = self.escape_clearance >= .4 - 1e-8
                laterally_moved = self.escape_motion >= .3
                if lane_clear or (laterally_moved and not confirmed_vehicle):
                    if confirmed_vehicle and a.source in HOME_PUSH_PHASES:
                        return self._begin_delivery_recheck(policy, now)
                    elif a.source in ORBIT_PHASES or a.source == "approach_target":
                        if policy._match_locked(yaw) is None:
                            self._search(policy, now, yaw)
                    reason = "opponent_blade_clear_of_push_lane"
                    if not lane_clear:
                        reason = "lateral_floor_motion" if floor_moving else "lateral_background_motion"
                    self.finish(policy, now, "verified", reason)
                    return motor_action((0., 0.), 0.)
                if elapsed >= 1.05 and direction == a.direction and self.escape_stationary >= .4 - 1e-8 and not clear:
                    self.escape_direction = -direction
                    self.escape_frame = self.escape_background = None
                    self.escape_stationary = self.escape_clearance = 0.
        return policy._drive(-.10 if confirmed_vehicle else .055, self.escape_direction * .24,
                             a.heading, yaw, rate)

    def _begin_delivery_recheck(self, policy, now):
        a = self.active
        end = min(now + 1.35, a.deadline, policy.push_started_at + self.push_timeout_s)
        self.active = replace(a, phase="recheck_goal_entry", end=end)
        self.recheck_disk = None
        self.recheck_empty_frames = 0
        return motor_action((0., 0.), 0.)

    def _recheck_delivery(self, policy, now, yaw, rate, fresh):
        a = self.active
        clean = False
        if fresh and policy.escape_rgb is not None:
            image = policy.escape_rgb
            lane = close_vehicle_mask(image)[50:200, 90:230]
            vehicle = observe_sim_vehicle(image)
            left, _, width, _ = vehicle[0] if vehicle is not None else (0, 0, 0, 0)
            blade_in_lane = left < 200 and left + width > 120
            clean = (lane != 0).mean() < .15 and not blade_in_lane
        if now >= a.end:
            budget_end = min(a.deadline, policy.push_started_at + self.push_timeout_s)
            reason = "delivery_budget_expired" if now >= budget_end else "lane_or_payload_unconfirmed"
        elif clean and (abs(wrap(HOME - yaw)) > .18 or abs(rate) > .22):
            self.recheck_disk, self.recheck_empty_frames = None, 0
            return policy._drive(0., 0., HOME, yaw, rate)
        elif clean:
            scored = policy._home_excluded()
            disk = min((d for d in policy.disks if d not in scored and .14 <= d.forward <= .58
                        and abs(d.lateral) <= .16), default=None, key=lambda d: d.forward)
            old = self.recheck_disk
            if disk is not None and old is not None and math.hypot(disk.forward - old.forward,
                                                                     disk.lateral - old.lateral) <= .11:
                policy._set_approach_target(disk, now, yaw)
                policy.delivery_track = (disk, yaw, disk.team, disk.points, now)
                policy.home_near = disk.forward <= .275 and abs(disk.lateral) <= .12
                policy._enter("push_toward_goal", now)
                self.finish(policy, now, "verified", "payload_reacquired_resume_push")
                return motor_action((0., 0.), 0.)
            self.recheck_disk = disk
            self.recheck_empty_frames = self.recheck_empty_frames + 1 if disk is None else 0
            if self.recheck_empty_frames < 2:
                return motor_action((0., 0.), 0.)
            reason = "no_payload_search_here"
        else:
            if fresh:
                self.recheck_disk, self.recheck_empty_frames = None, 0
            return motor_action((0., 0.), 0.)
        policy._start_search(now, yaw)
        self.finish(policy, now, "replanned", reason)
        return motor_action((0., 0.), 0.)

    def step(self, policy, now, yaw, rate, fresh):
        a = self.active
        if a.phase == "reverse_to_retry":
            if policy.phase != a.source or now >= a.deadline:
                self.finish(policy, now, "interrupted", "state_or_deadline_changed")
            elif now < a.end:
                return policy._drive(-STALL_BACKOFF_M_S, 0., a.heading, yaw, rate)
            else:
                policy.resume_stalled_action(now, a.end - a.started)
                self.finish(policy, now, "replanned", "original_action_resumed")
            return motor_action((0., 0.), 0.)
        if a.phase == "recheck_goal_entry":
            return self._recheck_delivery(policy, now, yaw, rate, fresh)
        if a.name in ("VEHICLE_DEADLOCK", "DRIVE_BLOCKED_UNKNOWN"):
            return self._escape_vehicle(policy, now, yaw, rate, fresh)
        if now >= a.deadline:
            command = self._search(policy, now, yaw, new=True,
                                   leaving_home=(a.phase == "clear_turn_space"))
            self.finish(policy, now, "abandoned", "original_deadline_expired")
            return command
        home_goal = policy.goals.get(policy.team)
        clean = not isinstance(getattr(policy.vision, "goal_contradiction", None), dict)
        mode = a.phase
        elapsed = now - a.started
        if mode == "correct_heading":
            error = wrap(a.heading - yaw)
            if abs(error) <= math.radians(5) and abs(rate) < .22:
                if a.source == "turn_to_patrol":
                    policy._resume_patrol_scan(now)
                else:
                    self._search(policy, now, yaw)
                self.finish(policy, now, "verified", "heading_settled")
                return motor_action((0., 0.), 0.)
            if now < a.end:
                turn = max(-.66, min(.66, 1.7 * error - .25 * rate))
                return motor_action((0., 0.), turn)

        if mode in ("reacquire_goal", "retry_goal_push"):
            clearing = mode == "retry_goal_push" and elapsed < self.cfg["push_backoff_s"]
            goal = home_goal
            valid = clean and goal is not None and goal.forward < .75 and abs(goal.lateral) < .24
            disk = policy._match_locked(yaw) if fresh else None
            before_entry = disk is not None and goal is not None and disk.forward <= goal.forward - .04
            can_push = valid and (mode == "reacquire_goal" or before_entry)
            if fresh and not clearing and can_push:
                if disk is not None:
                    policy._set_approach_target(disk, now, yaw)
                policy._start_home_push(now)
                policy.home_near = True
                self.finish(policy, now, "verified", "entry_reacquired" if mode == "reacquire_goal"
                            else "target_confirmed_outside_intended_result")
                return motor_action((0., 0.), 0.)
            if now < a.end:
                return policy._drive(-.15 if clearing else 0., 0. if clearing else a.direction * .15,
                                     a.heading, yaw, rate)

        if mode == "clear_turn_space":
            if fresh and clean and home_goal is not None and home_goal.forward >= self.cfg["clearance_m"]:
                blocked = any(0. < d.forward < self.cfg["clearance_m"] and abs(d.lateral) <= .19 for d in policy.disks)
                if not blocked:
                    command = self._search(policy, now, yaw, leaving_home=True)
                    self.finish(policy, now, "verified", "visual_turn_clearance")
                    return command
            if now < a.end:
                return policy._drive(-.17, 0., a.heading, yaw, rate)

        if mode == "escape_blockage":
            if policy.diagnostics.verified_progress >= self.cfg["escape_progress_m"]:
                progress = policy.diagnostics.verified_progress
                if (a.source in HOME_PUSH_PHASES and clean and home_goal is not None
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

        if mode == "shift_search_view" and now < a.end:
            open_ahead = policy.wall is not None and policy.wall > .40
            forward = .13 if a.move_search_position and open_ahead else 0.
            lateral = (.12 if forward else .17) * a.direction
            return policy._drive(forward, lateral, a.heading, yaw, rate)

        if mode == "shift_search_view" and a.name == "TARGET_RELOCK_LOOP" and policy.solo_collection:
            command = policy._begin_relock_search(now, yaw)
        else:
            command = self._search(policy, now, yaw, leaving_home=(mode == "clear_turn_space"))
        self.finish(policy, now, "replanned" if mode == "shift_search_view" else "unverified",
                    "viewpoint_changed" if mode == "shift_search_view" else "retry_ended_without_confirmation")
        return command
