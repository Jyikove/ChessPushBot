"""Opening, locked orbit, deep delivery and start-strip recovery."""
import math

import numpy as np

from core import wrap

from ..decision.routes import opening_target, return_pickup
from ..execution.drive import motor_action
from ..perception.orbit_vision import OrbitVision
from ..settings import HOME_HEADING as HOME, MATCH_SECONDS
from .orbit import RADIUS_M, orbit_command
from .policy import Policy as HeadingPolicy

OPENING_HEADING = math.pi / 4
SIDE = math.pi / 2
SCAN_OFFSETS = (0., .50, -.50, 1.05, -1.05, 1.62, -1.62, math.pi)
STOP = {"motor_pwm": [0, 0, 0, 0]}


class Policy(HeadingPolicy):
    def __init__(self, setup):
        self.team = setup["side"]
        self.opponent = "B" if self.team == "A" else "A"
        self.vision = OrbitVision(setup["camera"])
        self.video_debug = setup.get("video_debug", False)
        self.reset_id = None
        self.phase = "opening"

    def video_overlay(self):
        overlay = dict(getattr(self.vision, "paint_lines", {}))
        if self.lock is not None and self.phase in ("orbit_home", "orbit_side", "side_push", "deep_push", "recover"):
            if self.stamp is not None and self.stamp - self.last_seen <= .26:
                overlay["target"] = dict(pixel=self.lock.pixel, points=self.target_points)
        if self.phase.startswith("orbit") and self.pile_radius is not None:
            overlay["pile_orbit"] = True
        if self.phase == "deep_push" and self.pickup_visible:
            overlay["return_pickup"] = self.pickup_visible
        return overlay

    def _enter(self, phase, now):
        super()._enter(phase, now)
        self.aligned_frames = 0

    def _lock(self, disk, now, *, side_only=False):
        self.lock = disk
        self.last_seen = now
        self.target_points = disk.points
        self.push_yaw = SIDE if side_only else HOME
        self.pile_radius = None
        self.approach_sample = None
        self.pile_samples = 0
        self.advancing_to_lock = False
        self._enter("orbit_side" if side_only else "orbit_home", now)

    def _begin_scan(self, now, heading):
        self.lock = None
        self.scan_anchor = heading
        self.scan_index = 0
        self._enter("scan", now)

    def _seek_target(self, now, yaw, rate, fresh):
        scanning = self.phase == "scan"
        heading = wrap(self.scan_anchor + SCAN_OFFSETS[self.scan_index]) if scanning else OPENING_HEADING
        aligned = abs(wrap(heading - yaw)) < .18
        if now - self.since >= .4 and fresh and aligned:
            candidate = opening_target(self.disks, self.team, self.in_goals.get(self.team, ()))
            if candidate is not None:
                self._lock(candidate, now, side_only=candidate in self.in_goals.get(self.opponent, ()))
                return self._orbit(now, yaw, rate, fresh)
        if scanning:
            if self.wall is not None and self.wall < .29:
                self.escape_yaw = yaw
                self._enter("give_way", now)
                return self._drive(-.16, 0., yaw, yaw, rate)
            if (aligned and now - self.since >= .72) or now - self.since >= 3.:
                self.scan_index = (self.scan_index + 1) % len(SCAN_OFFSETS)
                self.since = now
                heading = wrap(self.scan_anchor + SCAN_OFFSETS[self.scan_index])
        elif now - self.since >= 2.4 or (self.wall is not None and self.wall < .33):
            self._begin_scan(now, yaw)
            return self._drive(0., 0., yaw, yaw, rate)
        forward = .10 if not scanning and aligned and now - self.since >= .4 else 0.
        return self._drive(forward, 0., heading, yaw, rate)

    def _reassociate(self, now):
        if self.lock is None:
            return
        same = [(math.hypot(d.forward - self.lock.forward, d.lateral - self.lock.lateral), d)
                for d in self.disks if d.team in (self.team, None)]
        same.sort(key=lambda pair: pair[0])
        if (same and same[0][0] < .115 and
                (len(same) == 1 or same[1][0] - same[0][0] > .018) and
                (self.target_points is None or same[0][1].points in (None, self.target_points))):
            self.lock = same[0][1]
            self.last_seen = now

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
            bearing = math.atan2(self.lock.lateral, self.lock.forward)
            heading = wrap(yaw + bearing)
            self._begin_scan(now, heading)
            return self._drive(0., 0., heading, yaw, rate)
        if now - self.last_seen > .26:
            self.advancing_to_lock = False
            return STOP
        command, aligned = orbit_command(self.lock, yaw, self.push_yaw, self.pile_radius)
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
        self.goal_seen_at = -math.inf
        self.near_back_edge = False
        self.deep_limit = None
        self.home_near = False
        self.pickup_visible = 0
        self._enter("deep_push", now)

    def _push_home(self, now, yaw, rate):
        goal = self.goals.get(self.team)
        if self.lock and now - self.last_seen < .26:
            self.home_near |= self.lock.forward <= .275 and abs(self.lock.lateral) <= .12
        if not self.home_near and now - self.last_seen >= .95:
            self._begin_scan(now, yaw)
            return self._drive(0., 0., yaw, yaw, rate)
        if goal is not None:
            self.goal_seen_at = now
            if goal.far is not None and goal.far < .35 and abs(goal.lateral) < .12:
                self.near_back_edge = True
        recent_goal = now - self.goal_seen_at < .9
        if ((recent_goal or self.near_back_edge) and self.wall is not None and self.wall <= .225):
            self._enter("retreat", now)
            return self._drive(-.17, 0., HOME, yaw, rate)
        if self.near_back_edge and self.deep_limit is None:
            self.deep_limit = now + 1.45
        if now - self.since >= 11. or (self.deep_limit is not None and now >= self.deep_limit):
            self._enter("retreat", now)
            return self._drive(-.17, 0., HOME, yaw, rate)
        lateral = float(np.clip(.65 * goal.lateral, -.085, .085)) if goal else 0.
        if (not self.home_near or not recent_goal) and now - self.last_seen < .26:
            lateral = float(np.clip(self.lock.lateral, -.08, .08)) if self.lock else 0.
        self.pickup_visible = 0
        if self.home_near and not self.near_back_edge and (goal is None or goal.forward > .55):
            pickup_lane, self.pickup_visible = return_pickup(
                self.disks, self.team, self.in_goals.get(self.team, ()))
            if self.pickup_visible:
                lateral = pickup_lane
        return self._drive(.12 if self.near_back_edge else .20, lateral, HOME, yaw, rate)

    def _side_push(self, now, yaw, rate):
        goal = self.goals.get(self.opponent)
        tracked = self.lock is not None and now - self.last_seen <= .25
        if tracked:
            self.side_near |= self.lock.forward <= .29 and abs(self.lock.lateral) <= .13
        room = goal is not None and goal.far is not None and goal.far > .29
        if tracked or room or not self.side_near:
            self.side_exit_after = None
        elif self.side_exit_after is None:
            self.side_exit_after = now + 1.65
        if now - self.since >= 8. or (self.side_exit_after is not None and now >= self.side_exit_after):
            self._enter("side_reacquire", now)
            return self._drive(-.12, 0., SIDE, yaw, rate)
        lateral = float(np.clip(self.lock.lateral, -.10, .10)) if tracked else 0.
        return self._drive(.15, lateral, SIDE, yaw, rate)

    def _recover(self, now, yaw, rate):
        candidate = opening_target(self.outside, self.team)
        if self.phase == "inspect_start":
            if candidate is None:
                if now - self.since >= .6:
                    self._enter("turn_zero", now)
                    return self._drive(0., 0., 0., yaw, rate)
                return STOP
            self.lock, self.last_seen = candidate, self.stamp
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
            self._enter("retreat", now)
            return self._drive(-.17, 0., HOME, yaw, rate)
        lane = float(np.clip(self.lock.lateral, -.14, .14)) if tracked else 0.
        return self._drive(.12, lane, self.repair_heading, yaw, rate)

    def act(self, obs):
        now, yaw, rate = obs["time_s"], obs["yaw_from_start_rad"], obs["gyro_z_rad_s"]
        if self.reset_id != obs["reset_id"]:
            self.reset_id = obs["reset_id"]
            self.vision.reset()
            self.stamp = None
            self.lock = None
            self.still_reference, self.last_motion = None, False
            self._enter("opening", now)
        stamp = obs["image_time_s"]
        if now >= MATCH_SECONDS or stamp is None or obs["rgb"] is None or now - stamp > .35:
            self.last_motion, self.still_reference = False, None
            return STOP
        fresh = stamp != self.stamp
        if fresh:
            self.stamp = stamp
            self.disks, self.goals, self.in_goals, self.outside, self.blocked, self.wall = (
                self.vision.inspect(obs["rgb"], self.team, debug=self.video_debug))
            if self.phase.startswith("orbit") or self.phase in ("side_push", "side_reacquire", "recover", "deep_push"):
                self._reassociate(now)
                if (self.phase == "orbit_home" and self.last_seen == now
                        and self.lock in self.in_goals.get(self.opponent, ())):
                    self._lock(self.lock, now, side_only=True)
                if self.phase.startswith("orbit"):
                    self._check_pile(now, yaw, obs["rgb"])

        if self.phase == "give_way":
            if now - self.since < .65:
                return self._drive(-.16, 0., self.escape_yaw, yaw, rate)
            self._begin_scan(now, self.escape_yaw)
        stalled = self.phase not in ("opening", "inspect_start", "seek", "give_way") and fresh and (
            self._stalled(now, yaw, obs["rgb"]))
        if (self.blocked and self.phase not in ("retreat", "turn_zero")) or stalled:
            self.escape_yaw = yaw
            self._enter("give_way", now)
            return self._drive(-.16, 0., yaw, yaw, rate)

        if self.phase == "opening":
            if self.wall is not None and self.wall <= .31:
                self.escape_yaw = yaw
                self._enter("give_way", now)
                return self._drive(-.16, 0., yaw, yaw, rate)
            if now - self.since < 2.:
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
            return self._side_push(now, yaw, rate)
        if self.phase == "side_reacquire":
            if now - self.since < .7:
                return self._drive(-.13, 0., SIDE, yaw, rate)
            if fresh:
                outside = (self.lock is not None and self.last_seen == now and self.opponent in self.goals
                           and self.lock not in self.in_goals.get(self.opponent, ()))
                self.aligned_frames = self.aligned_frames + 1 if outside else 0
            if self.aligned_frames >= 2:
                self._lock(self.lock, now)
                return self._orbit(now, yaw, rate, fresh)
            if now - self.since >= 1.3:
                self._begin_scan(now, yaw)
            return self._drive(0., 0., SIDE, yaw, rate)
        if self.phase == "deep_push":
            return self._push_home(now, yaw, rate)
        if self.phase == "retreat":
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
                self._enter("opening", now)
                return self._drive(.22, 0., 0., yaw, rate)
            return self._drive(0., 0., 0., yaw, rate)
        raise RuntimeError(f"Unknown orbit state {self.phase}")
