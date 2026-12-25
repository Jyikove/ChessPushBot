"""Opening, locked orbit, deep delivery and start-strip recovery."""
from collections import Counter, deque
from dataclasses import dataclass
import math
from itertools import count
import random
from statistics import median

import numpy as np

from core import wrap

from ..decision.routes import opening_rejection, opening_target
from ..execution.drive import motor_action
from ..perception.home_zone import HomeZoneVision
from ..perception.orbit_vision import OrbitVision
from ..settings import (
    HOME_HEADING as HOME, MATCH_SECONDS, PUSH_IMPACT_MEAN_M_S2,
    PUSH_IMPACT_MEDIAN_M_S2, PUSH_IMPACT_STARTUP_SAMPLES,
    PUSH_IMPACT_WINDOW_SAMPLES, PUSH_TIMEOUT_S,
)
from .orbit import RADIUS_M, orbit_command
from .policy import Policy as HeadingPolicy
from .scan import StepScan

OPENING_HEADING = math.pi / 4
SIDE = math.pi / 2
RAID_START_S = 60.
RAID_APPROACH_S = 14.
RAID_RETRY_S = 3.
STOP = {"motor_pwm": [0, 0, 0, 0]}


@dataclass(frozen=True)
class BrakingPulse:
    mean_m_s2: float
    median_m_s2: float
    min_m_s2: float


class Policy(HeadingPolicy):
    IN_PLACE_TURN_RAD_S = 2.35
    HOME_PUSH_PHASES = {"deep_push"}
    FIRST_HOME_PUSH_PHASE = "deep_push"
    push_timeout_s = PUSH_TIMEOUT_S

    @staticmethod
    def _at_home_entry(goal):
        return goal is not None and goal.forward <= .30 and abs(goal.lateral) < .20

    def __init__(self, setup):
        self.team = setup["side"]
        self.opponent = "B" if self.team == "A" else "A"
        model = setup.get("home_zone_model")
        self.vision = setup.get("vision")
        if self.vision is None:
            self.vision = HomeZoneVision(setup["camera"], model) if model else OrbitVision(setup["camera"])
        self.video_debug = setup.get("video_debug", False)
        self.rng = random.Random(setup.get("random_seed"))
        self.reset_id = None
        self.forward_commanded = False
        thresholds = setup.get("opening") or {}
        self.impact_skip = thresholds.get("impact_skip", PUSH_IMPACT_STARTUP_SAMPLES)
        self.impact_mean = -thresholds.get("impact_mean", -PUSH_IMPACT_MEAN_M_S2)
        self.impact_median = -thresholds.get("impact_median", -PUSH_IMPACT_MEDIAN_M_S2)
        self.impact_samples = deque(maxlen=thresholds.get("impact_window", PUSH_IMPACT_WINDOW_SAMPLES))
        self.impact_startup_samples = 0
        self.phase = "opening"
        self.push_result = None
        self.scan_lock = False
        self.raiding = False
        self.raid_retry_at = 0.

    def video_overlay(self):
        overlay = dict(getattr(self.vision, "paint_lines", {}))
        if (self.lock is not None
                and (self.phase in self.HOME_PUSH_PHASES
                     or self.phase in ("orbit_behind_piece", "orbit_side", "side_push", "recover"))):
            if self.stamp is not None and self.stamp - self.last_seen <= .26:
                overlay["target"] = dict(pixel=self.lock.pixel)
        if self.phase.startswith("orbit") and self.pile_radius is not None:
            overlay["pile_orbit"] = True
        if self.phase.startswith("orbit"):
            overlay["orbit_direction"] = self.orbit_direction if self.orbit_direction is not None else (
                "upper" if self.push_yaw > 0 else "lower")
        if self.phase == "scan" and hasattr(self, "scan_steps") and hasattr(self.vision, "projection_rejects"):
            own_goal = self.in_goals.get(self.team, ())
            counts = Counter(opening_rejection(disk, self.team, own_goal) or "eligible" for disk in self.disks)
            counts["projection"] = self.vision.projection_rejects
            overlay["scan_candidates"] = dict(counts)
        if self.phase == "reverse_after_push" and self.push_result is not None:
            overlay["push_result"] = self.push_result
        if self.raiding or self.phase == "raid_seek":
            overlay["raid"] = True
        return overlay

    def _enter(self, phase, now):
        super()._enter(phase, now)
        self.aligned_frames = 0

    def _drive(self, forward, lateral, heading, yaw, rate):
        if forward == 0. and lateral == 0.:
            return super()._drive(forward, lateral, heading, yaw, rate,
                                  turn_gain=4.1, turn_limit=self.IN_PLACE_TURN_RAD_S)
        return super()._drive(forward, lateral, heading, yaw, rate)

    def _lock(self, disk, now, *, side_only=False, scan_target=False, yaw=None, raid=False, phase=None):
        self.lock = disk
        self.raiding = raid
        self.scan_lock = scan_target
        self.lock_yaw = yaw
        self.target_team = disk.team
        self.last_seen = now
        self.target_points = disk.points
        chosen = self.rng.choice((-1, 1))
        if raid:
            bearing = yaw + math.atan2(disk.lateral, disk.forward)
            chosen = min((-1, 1), key=lambda side: abs(wrap(bearing - side * SIDE)))
        self.push_yaw = chosen * SIDE if side_only else HOME
        self.orbit_direction = None if side_only else chosen
        self.pile_radius = None
        self.approach_sample = None
        self.pile_samples = 0
        self.advancing_to_lock = False
        self._enter(phase or ("orbit_side" if side_only else "orbit_behind_piece"), now)

    def _begin_scan(self, now):
        self.lock = None
        if self.raiding or self.phase == "raid_seek":
            self.raid_retry_at = now + RAID_RETRY_S
        self.raiding = False
        self.scan_steps = None
        self._enter("scan", now)

    def _raid_approach(self, now, yaw, rate, fresh):
        targets = self.in_goals.get(self.opponent, ())
        target = max((d for d in targets if d.team in (None, self.opponent)), default=None,
                     key=lambda d: (d.points or 1, -math.hypot(d.forward, d.lateral)))
        if target is not None and fresh:
            self._lock(target, now, side_only=True, scan_target=True, yaw=yaw, raid=True)
            return self._orbit(now, yaw, rate, fresh)
        if self.phase != "raid_seek":
            self.lock = None
            self._enter("raid_seek", now)
        goal = self.goals.get(self.opponent)
        if (now - self.since >= RAID_APPROACH_S or
                (self.wall is not None and self.wall <= .31) or
                (goal is not None and goal.far is not None and goal.far < .32 and not targets)):
            self._begin_scan(now)
            return self._seek_target(now, yaw, rate, fresh=False)
        heading = wrap(yaw + math.atan2(goal.lateral, goal.forward)) if goal else 0.
        aligned = abs(wrap(heading - yaw)) <= .28
        return self._drive(.24 if aligned else 0., 0., heading, yaw, rate)

    def _seek_target(self, now, yaw, rate, fresh):
        scanning = self.phase == "scan"
        if scanning:
            if self.scan_steps is None:
                self.scan_steps = StepScan(yaw, count())
            if not self.scan_steps.stopped(now, yaw, rate):
                return self._drive(0., 0., self.scan_steps.heading, yaw, rate)
            self.last_motion = False
            if not fresh or (self.scan_steps.index and not self.scan_steps.ready(now)):
                return STOP
        aligned = abs(wrap(OPENING_HEADING - yaw)) < .18
        if fresh and (scanning or (aligned and now - self.since >= .4)):
            candidate = opening_target(self.disks, self.team, self.in_goals.get(self.team, ()))
            if scanning and candidate is None:
                candidate = min(self.disks, default=None, key=lambda d: math.hypot(d.forward, d.lateral))
            if candidate is not None:
                self._lock(candidate, now, side_only=candidate in self.in_goals.get(self.opponent, ()),
                           scan_target=scanning, yaw=yaw)
                return self._orbit(now, yaw, rate, fresh)
        if self.phase == "scan":
            if not self.scan_steps.ready(now):
                return STOP
            self.scan_steps.advance()
            return self._drive(0., 0., self.scan_steps.heading, yaw, rate)
        if now - self.since >= 2.4 or (self.wall is not None and self.wall < .33):
            self._begin_scan(now)
            return STOP
        forward = .10 if aligned and now - self.since >= .4 else 0.
        return self._drive(forward, 0., OPENING_HEADING, yaw, rate)

    def _match_locked(self, yaw, *, reference=None):
        if self.lock is None:
            return None
        return self._match_observation(self.lock, self.lock_yaw, self.target_team,
                                       self.target_points, yaw, reference=reference)

    def _match_observation(self, disk, last_yaw, team, points, yaw, *, reference=None):
        if disk is None:
            return
        x, y = reference if reference is not None else (disk.forward, disk.lateral)
        if reference is None and last_yaw is not None:
            angle = last_yaw - yaw
            c, s = math.cos(angle), math.sin(angle)
            x, y = c*x - s*y, s*x + c*y
        same = [(math.hypot(d.forward - x, d.lateral - y), d) for d in self.disks
                if team is None or d.team in (team, None)]
        same.sort(key=lambda pair: pair[0])
        if (same and same[0][0] < .115 and
                (len(same) == 1 or same[1][0] - same[0][0] > .018) and
                (points is None or same[0][1].points in (None, points)
                 or same[0][0] < getattr(self, "CLOSE_TRACK_MATCH_M", 0.))):
            return same[0][1]
        return None

    def _reassociate(self, now, yaw):
        if (matched := self._match_locked(yaw)) is not None:
            self.lock = matched
            self.lock_yaw = yaw
            if self.target_team is None:
                self.target_team = self.lock.team
            self.last_seen = now
            return self.lock
        return None

    def _check_pile(self, now, yaw, image):
        if self.pile_radius is not None:
            return
        if not self.advancing_to_lock or self.last_seen != now:
            self.approach_sample = None
            self.pile_samples = 0
            return
        radius = math.hypot(self.lock.forward, self.lock.lateral)
        frame = self.vision.approach_frame(image, self.disks)
        previous = self.approach_sample
        self.approach_sample = now, yaw, radius, frame
        if previous is None:
            return
        time, old_yaw, old_radius, old_frame = previous
        advance = None
        if now - time <= .3 and abs(wrap(yaw - old_yaw)) < .045:
            advance = self.vision.floor_advance(old_frame, frame)
        # A stationary disk should get closer by the floor advance. A disk
        # carried by the pile stays almost the same distance from the camera.
        following = (advance is not None and .010 <= advance <= .075
                     and abs(old_radius - radius) <= min(.010, .55 * advance))
        self.pile_samples = self.pile_samples + 1 if following else 0
        if self.pile_samples >= 3:
            self.pile_radius = max(RADIUS_M, radius + .035)
            self.aligned_frames = 0

    def _orbit(self, now, yaw, rate, fresh):
        if now - self.last_seen > .65 or now - self.since >= 17.:
            self._begin_scan(now)
            return self._seek_target(now, yaw, rate, fresh=False)
        if now - self.last_seen > .26:
            self.advancing_to_lock = False
            return STOP
        command, aligned = orbit_command(self.lock, yaw, self.push_yaw, self.pile_radius, self.orbit_direction)
        if fresh:
            self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        if self.aligned_frames >= 2:
            if self.phase == "orbit_side":
                self.side_near = False
                self.side_exit_after = None
                self._enter("side_push", now)
            else:
                self._start_home_push(now)
            return STOP
        vx, vy, turn = command
        self.advancing_to_lock = vx >= .07 and abs(vy) <= .055
        self.last_motion = math.hypot(vx, vy) > .035 or abs(turn) > .25
        return motor_action((vx, vy), turn)

    def _start_home_push(self, now):
        self.push_started_at = now
        self.goal_seen_at = -math.inf
        self.near_back_edge = False
        self.goal_entry_seen = False
        self.push_result = None
        self.home_near = False
        self._enter(self.FIRST_HOME_PUSH_PHASE, now)

    def _home_alignment(self, lateral):
        return lateral

    def _home_speed(self, forward, lateral):
        return forward

    def _braking_pulse(self, samples):
        if not self.forward_commanded:
            return None
        strongest = None
        for sample in samples:
            if self.impact_startup_samples < self.impact_skip:
                self.impact_startup_samples += 1
                continue
            if not math.isfinite(sample):
                self.impact_samples.clear()
                continue
            self.impact_samples.append(sample)
            if len(self.impact_samples) < self.impact_samples.maxlen:
                continue
            average = sum(self.impact_samples) / self.impact_samples.maxlen
            if average > self.impact_mean:
                continue
            middle = median(self.impact_samples)
            if (middle <= self.impact_median
                    and (strongest is None or average < strongest.mean_m_s2)):
                strongest = BrakingPulse(average, middle, min(self.impact_samples))
        return strongest

    def _delivery_reference(self):
        return self.lock, self.last_seen

    def _push_home(self, now, yaw, rate, impact=None, *, search_motion=None):
        goal = self.goals.get(self.team)
        disk, seen = self._delivery_reference()
        payload = disk if now - seen < .26 else None
        if payload is not None:
            self.home_near |= payload.forward <= .275 and abs(payload.lateral) <= .12
        if (search_motion is None and not self.home_near
                and now - seen >= .95):
            self._begin_scan(now)
            return self._seek_target(now, yaw, rate, fresh=False)
        if goal is not None:
            self.goal_seen_at = now
            if self._at_home_entry(goal):
                self.goal_entry_seen = True
            if goal.far is not None and goal.far < .35 and abs(goal.lateral) < .12:
                self.near_back_edge = True
        recent_goal = now - self.goal_seen_at < .9
        elapsed = now - self.push_started_at
        armed = self.home_near and elapsed >= .4 and (
            self.goal_entry_seen or self.near_back_edge
            or (recent_goal and self.wall is not None and self.wall <= .30))
        if armed and impact is not None:
            self.push_result = dict(reason="accel_braking_pulse", mean_m_s2=impact.mean_m_s2,
                                    median_m_s2=impact.median_m_s2,
                                    min_m_s2=impact.min_m_s2, time_s=now)
        if self.push_result is None and elapsed >= self.push_timeout_s:
            self.push_result = dict(reason="timeout", time_s=now)
        if self.push_result is not None:
            self._enter("reverse_after_push", now)
            return self._drive(-.17, 0., HOME, yaw, rate)
        if search_motion is not None:
            return self._drive(*search_motion, HOME, yaw, rate)
        lateral = float(np.clip(.65 * goal.lateral, -.085, .085)) if goal else 0.
        if not self.home_near or not recent_goal:
            if payload is not None:
                lateral = float(np.clip(payload.lateral, -.08, .08))
            elif now - seen < .26:
                lateral = 0.
        lateral = self._home_alignment(lateral)
        forward = self._home_speed(.16 if self.near_back_edge else .28, lateral)
        return self._drive(forward, lateral, HOME, yaw, rate)

    def _side_push(self, now, yaw, rate, fresh):
        goal = self.goals.get(self.opponent)
        tracked = self.lock is not None and now - self.last_seen <= .25
        if tracked:
            self.side_near |= self.lock.forward <= .29 and abs(self.lock.lateral) <= .13
        if self.raiding and fresh:
            outside = (self.side_near and tracked and self.last_seen == now and goal is not None
                       and self.lock not in self.in_goals.get(self.opponent, ()))
            self.aligned_frames = self.aligned_frames + 1 if outside else 0
            if self.aligned_frames >= 2:
                self._begin_scan(now)
                return self._seek_target(now, yaw, rate, fresh=False)
        room = goal is not None and goal.far is not None and goal.far > .29
        if tracked or room or not self.side_near:
            self.side_exit_after = None
        elif self.side_exit_after is None:
            self.side_exit_after = now + 1.65
        if now - self.since >= 8. or (self.side_exit_after is not None and now >= self.side_exit_after):
            self._enter("side_reacquire", now)
            return self._drive(-.12, 0., self.push_yaw, yaw, rate)
        lateral = float(np.clip(self.lock.lateral, -.10, .10)) if tracked else 0.
        return self._drive(.15, lateral, self.push_yaw, yaw, rate)

    def _recover(self, now, yaw, rate):
        candidate = opening_target(self.outside, self.team)
        if self.phase == "inspect_start":
            if candidate is None:
                if now - self.since >= .6:
                    self._enter("turn_zero", now)
                    return self._drive(0., 0., 0., yaw, rate)
                return STOP
            self.lock, self.last_seen = candidate, self.stamp
            self.scan_lock = False
            self.raiding = False
            self.raid_retry_at = 0.
            self.lock_yaw, self.target_team = yaw, candidate.team
            self.target_points = candidate.points
            self.repair_near = False
            self.repair_heading = HOME
            self._enter("recover", now)
        goal = self.goals.get(self.team)
        tracked = self.lock is not None and now - self.last_seen < .26
        if tracked:
            self.repair_near |= self.lock.forward < .29 and abs(self.lock.lateral) < .14
        if self.repair_near and goal and tracked:
            offset = goal.lateral - self.lock.lateral
            if self.lock in self.in_goals.get(self.team, ()) or abs(offset) <= .10:
                self._start_home_push(now)
                return self._push_home(now, yaw, rate)
            self.repair_heading = wrap(HOME + np.clip(wrap(
                yaw + math.atan2(offset, .24) - HOME), -.58, .58))
        exit_visible = goal is not None and goal.far is not None and goal.far > .29
        sight_budget = 2.45 if self.repair_near and exit_visible else 1.6
        if ((self.wall is not None and self.wall <= .23) or now - self.since >= 6.
                or (not self.repair_near and now - self.last_seen >= .7)
                or now - self.last_seen >= sight_budget):
            self._enter("reverse_after_push", now)
            return self._drive(-.17, 0., HOME, yaw, rate)
        lane = float(np.clip(self.lock.lateral, -.14, .14)) if tracked else 0.
        return self._drive(.12, lane, self.repair_heading, yaw, rate)

    def act(self, obs):
        return self._remember_command(self._orbit_step(obs))

    def _remember_command(self, action):
        # The next IMU batch covers the interval after this command is sent.
        self.forward_commanded = sum(action["motor_pwm"]) > 0
        if not self.forward_commanded:
            self.impact_samples.clear()
            self.impact_startup_samples = 0
        return action

    def _orbit_step(self, obs):
        now, yaw, rate = obs["time_s"], obs["yaw_from_start_rad"], obs["gyro_z_rad_s"]
        if self.reset_id != obs["reset_id"]:
            self.reset_id = obs["reset_id"]
            self.forward_commanded = False
            self.impact_samples.clear()
            self.impact_startup_samples = 0
            self.vision.reset()
            self.stamp = None
            self.lock = None
            self.scan_lock = False
            self.push_result = None
            self.still_reference, self.last_motion = None, False
            self._enter("opening", now)
        stamp = obs["image_time_s"]
        if now >= MATCH_SECONDS or stamp is None or obs["rgb"] is None or now - stamp > .35:
            self.last_motion, self.still_reference = False, None
            return STOP
        fresh = stamp != self.stamp
        if fresh:
            self.stamp = stamp
            following_lock = self.phase.startswith("orbit") or self.phase in (
                "side_push", "side_reacquire", "recover", "deep_push")
            self.disks, self.goals, self.in_goals, self.outside, self.wall = (
                self.vision.inspect(obs["rgb"], self.team, debug=self.video_debug,
                                    wide_detection=self.phase in ("scan", "raid_seek")
                                    or (following_lock and self.scan_lock)))
            if self.video_debug:
                self.vision.paint_lines["field_boundary"] = self.vision.wall_lines(yaw)
            if following_lock:
                self._reassociate(now, yaw)
                if (self.phase == "orbit_behind_piece" and self.last_seen == now
                        and self.lock in self.in_goals.get(self.opponent, ())):
                    self._lock(self.lock, now, side_only=True, scan_target=self.scan_lock, yaw=yaw)
                if self.phase.startswith("orbit"):
                    self._check_pile(now, yaw, obs["rgb"])

        impact = self._braking_pulse(obs.get("accel_x_m_s2", ()))
        if self.phase == "escape_stall":
            if now - self.since < .65:
                return self._drive(-.16, 0., self.escape_yaw, yaw, rate)
            self._begin_scan(now)
        push_action = None
        if self.phase == "deep_push":
            push_action = self._push_home(now, yaw, rate, impact)
            if self.phase != "deep_push":
                return push_action
        stalled = self.phase not in ("opening", "inspect_start", "seek") and fresh and (
            self._stalled(now, yaw, obs["rgb"]))
        if stalled:
            self.escape_yaw = yaw
            self._enter("escape_stall", now)
            return self._drive(-.16, 0., yaw, yaw, rate)
        if push_action is not None:
            return push_action

        scan_ready = (self.phase != "scan" or (self.scan_steps is not None and fresh
                      and self.scan_steps.stopped(now, yaw, rate) and self.scan_steps.ready(now)))
        if self.phase in ("opening", "opening_turn", "seek", "scan", "orbit_behind_piece",
                          "inspect_start", "turn_zero", "raid_seek") and now >= RAID_START_S and scan_ready:
            visible_raid = fresh and any(d.team in (None, self.opponent) for d in self.in_goals.get(self.opponent, ()))
            if visible_raid or now >= self.raid_retry_at:
                return self._raid_approach(now, yaw, rate, fresh)

        if self.phase == "opening":
            if now - self.since < 2. and (self.wall is None or self.wall > .31):
                return self._drive(.22, 0., 0., yaw, rate)
            self._enter("opening_turn", now)
        if self.phase == "opening_turn":
            if abs(wrap(OPENING_HEADING - yaw)) < .08:
                self._enter("seek", now)
            else:
                return self._drive(0., 0., OPENING_HEADING, yaw, rate)
        if self.phase in ("seek", "scan"):
            return self._seek_target(now, yaw, rate, fresh)
        if self.phase.startswith("orbit"):
            return self._orbit(now, yaw, rate, fresh)
        if self.phase == "side_push":
            return self._side_push(now, yaw, rate, fresh)
        if self.phase == "side_reacquire":
            if now - self.since < .7:
                return self._drive(-.13, 0., self.push_yaw, yaw, rate)
            if fresh:
                outside = (self.lock is not None and self.last_seen == now and self.opponent in self.goals
                           and self.lock not in self.in_goals.get(self.opponent, ()))
                self.aligned_frames = self.aligned_frames + 1 if outside else 0
            if self.aligned_frames >= 2:
                if self.raiding:
                    self._begin_scan(now)
                    return self._seek_target(now, yaw, rate, fresh=False)
                self._lock(self.lock, now, scan_target=self.scan_lock, yaw=yaw)
                return self._orbit(now, yaw, rate, fresh)
            if now - self.since >= 1.3:
                self._begin_scan(now)
                return self._seek_target(now, yaw, rate, fresh=False)
            return self._drive(0., 0., self.push_yaw, yaw, rate)
        if self.phase == "reverse_after_push":
            if (now - self.since >= 1.0 and self.wall is not None and self.wall >= .48
                    or now - self.since >= 1.75):
                self._enter("inspect_start", now)
                return STOP
            return self._drive(-.20, 0., HOME, yaw, rate)
        if self.phase in ("inspect_start", "recover"):
            return self._recover(now, yaw, rate)
        if self.phase == "turn_zero":
            if abs(wrap(yaw)) < .075:
                self.lock = None
                self.scan_lock = False
                self._enter("opening", now)
                return self._drive(.22, 0., 0., yaw, rate)
            return self._drive(0., 0., 0., yaw, rate)
        raise RuntimeError(f"Unknown orbit state {self.phase}")
