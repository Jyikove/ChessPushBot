"""Visual-servo state machine. Heading is the only vehicle pose state."""
import math

import cv2
import numpy as np

from core import wrap

from ..decision.routes import collection_target, sweep_target
from ..execution.drive import HeadingDrive, motor_action
from ..perception.vision import Vision
from ..settings import (
    CAPTURE_DISTANCE_M, CAPTURE_HOLD_S, HOME_HEADING, MATCH_SECONDS, SEARCH_HEADINGS,
)


class Policy:
    uses_wheel_odometry = False

    def __init__(self, setup):
        self.team = setup["side"]
        self.opponent = "B" if self.team == "A" else "A"
        self.vision = Vision(setup["camera"])
        self.reset_id = None
        self.phase = "search"

    def _enter(self, phase, now):
        self.phase = phase
        self.since = now

    def _reset(self, obs):
        self.reset_id = obs["reset_id"]
        self.vision.reset()
        self.stamp = None
        self.disks, self.goals, self.scoring, self.blocked = (), {}, {}, False
        self.search_index = 1
        self.cycles = 0
        self.capture_at = None
        self.target = None
        self.raid_side = 0
        self.reacquire = 0
        self.raid_history = 0
        self.finish_after = None
        self.still_reference = None
        self.last_motion = False
        self._enter("search", obs["time_s"])

    def _drive(self, forward, lateral, heading, yaw, rate, *, turn_gain=2.9, turn_limit=1.6):
        return self._steer(HeadingDrive(forward, lateral, heading, kp=turn_gain, limit=turn_limit), yaw, rate)

    def _steer(self, target, yaw, rate):
        turn = target.turn(yaw, rate)
        self.last_motion = math.hypot(target.forward, target.lateral) > .07 or abs(turn) > .25
        action = motor_action((target.forward, target.lateral), turn)
        # Keep the wire action unchanged. A later stop/recovery can replace it.
        self.steering_request = (action, target)
        return action

    def _stalled(self, now, yaw, image):
        if not self.last_motion or self.phase in ("yield", "reverse_after_push", "raid_exit"):
            self.still_reference = None
            return False
        gray = self.vision.motion_image(image)
        if float(gray.std()) < 8.:
            self.still_reference = None
            return False
        if self.still_reference is not None:
            since, previous_yaw, previous_image = self.still_reference
            if abs(wrap(yaw - previous_yaw)) < .035 and np.mean(cv2.absdiff(gray, previous_image) > 12) < .035:
                if now - since < 1.4:
                    return False
                self.still_reference = None
                return True
        self.still_reference = now, yaw, gray
        return False

    def _search_heading(self, home=False):
        offset = SEARCH_HEADINGS[self.search_index]
        # From either mirrored start the home goal sits toward the inside.
        return wrap(HOME_HEADING - offset if home else offset)

    def _next_look(self, now):
        self.search_index = (self.search_index + 1) % len(SEARCH_HEADINGS)
        self.since = now

    def _collect(self, headings, now, fresh):
        candidate = collection_target(self.disks, self.team)
        if candidate is None and self.phase == "collect" and self.target is not None:
            if self.capture_at is not None and now - self.capture_at >= CAPTURE_HOLD_S:
                self._enter("turn_home", now)
                return 0., 0., HOME_HEADING
            if now - self.seen_at < CAPTURE_HOLD_S + .1:
                return .11, 0., self.collect_heading
            self._enter("search", now)
            self.capture_at = None
        elif candidate is not None:
            if self.phase != "collect":
                self.collect_heading = headings
                self.capture_at = None
                self._enter("collect", now)
            if fresh:
                self.target, self.seen_at = candidate, now
                if candidate.forward <= CAPTURE_DISTANCE_M and abs(candidate.lateral) < .115:
                    if self.capture_at is None:
                        self.capture_at = now
                else:
                    self.capture_at = None
            if self.capture_at is not None and now - self.capture_at >= 1.2:
                self._enter("turn_home", now)
                return 0., 0., HOME_HEADING
            forward = float(np.clip(.55 * candidate.forward, .12, .26))
            return forward, float(np.clip(1.2 * candidate.lateral, -.20, .20)), headings
        if now - self.since >= 2.4:
            self._next_look(now)
        return .12, 0., self._search_heading()

    def _home(self, now, yaw):
        home = self.goals.get(self.team)
        if self.phase == "turn_home":
            if abs(wrap(HOME_HEADING - yaw)) <= .10:
                self.search_index = 0
                self._enter("find_home", now)
            return 0., 0., HOME_HEADING
        if self.phase == "find_home":
            if home is None:
                if now - self.since >= 2.1:
                    self._next_look(now)
                return .13, 0., self._search_heading(home=True)
            self._enter("deliver", now)
            self.finish_after = None
        if self.phase == "deliver":
            if home is not None:
                if home.forward <= .26 and abs(home.lateral) < .085 and self.finish_after is None:
                    self.finish_after = now + 1.25
                lateral = float(np.clip(home.lateral, -.19, .19))
                speed = .22 if abs(home.lateral) <= .16 else .085
            else:
                speed, lateral = (.11, 0.) if self.finish_after is not None else (0., 0.)
                if self.finish_after is None:
                    self._enter("find_home", now)
                    return .10, 0., self._search_heading(home=True)
            if self.finish_after is not None and now >= self.finish_after:
                self._enter("reverse_after_push", now)
                return -.18, 0., HOME_HEADING
            return speed, lateral, HOME_HEADING
        if (home is not None and home.forward >= .43) or now - self.since >= 1.3:
            self.cycles += 1
            self.search_index = 0
            self._enter("search", now)
            return 0., 0., 0.
        return -.19, 0., HOME_HEADING

    def _raid(self, now, fresh, yaw):
        goal = self.goals.get(self.opponent)
        targets = self.scoring.get(self.opponent, ())
        if self.phase == "raid_flank":
            if goal is None or now - self.since >= 7.:
                self._enter("search", now)
                self.raid_history = 0
                return -.12, 0., 0.
            c, s = math.cos(yaw), math.sin(yaw)
            # Rotate the currently visible goal vector, without translating
            # it or storing a position. Keep looking at the goal while flanking.
            ahead = c * goal.forward - s * goal.lateral
            side = s * goal.forward + c * goal.lateral
            if ahead <= .16 and self.raid_side * side >= .43:
                self.reacquire = 0
                self._enter("raid_turn", now)
                return 0., 0., self.raid_side * math.pi / 2
            forward = .14 if ahead > .16 else 0.
            lateral = -.16 * self.raid_side if self.raid_side * side < .43 else 0.
            return (c * forward + s * lateral, -s * forward + c * lateral,
                    math.atan2(side, max(.10, ahead)))
        if self.phase == "raid_turn":
            heading = self.raid_side * math.pi / 2
            if fresh and abs(wrap(heading - yaw)) < .16:
                self.reacquire = self.reacquire + 1 if targets else 0
                if self.reacquire >= 2:
                    self.finish_after = None
                    self.raid_edge_seen = False
                    self._enter("raid_push", now)
            if now - self.since >= 3.2:
                self._enter("raid_exit", now)
            return 0., 0., heading
        heading = self.raid_side * math.pi / 2
        if self.phase == "raid_push":
            if now - self.since >= 8.5:
                self._enter("raid_exit", now)
            else:
                aim = sweep_target(targets)
                if aim is not None:
                    self.finish_after = None
                    return (.17 if abs(aim) < .13 else .07,
                            float(np.clip(1.2 * aim, -.13, .13)), heading)
                # Close disks can vanish below the image while still on the
                # blade. Finish along the visible scoring strip to its exit.
                if goal is not None and goal.far is not None and goal.far > .28:
                    self.raid_edge_seen |= goal.far < .40
                    self.finish_after = None
                    return .16, 0., heading
                if self.finish_after is None:
                    self.finish_after = now + (1.75 if self.raid_edge_seen else .55)
                if now < self.finish_after:
                    return .12, 0., heading
                self._enter("raid_exit", now)
        if now - self.since >= .9:
            self.search_index = 0
            self.raid_history = 0
            self._enter("search", now)
            return 0., 0., 0.
        return -.16, 0., heading

    def act(self, obs):
        if self.reset_id != obs["reset_id"]:
            self._reset(obs)
        now, yaw, rate = obs["time_s"], obs["yaw_from_start_rad"], obs["gyro_z_rad_s"]
        stamp = obs["image_time_s"]
        if now >= MATCH_SECONDS or obs["rgb"] is None or stamp is None or now - stamp > .35:
            self.last_motion = False
            self.still_reference = None
            return motor_action((0., 0.), 0.)
        fresh = stamp != self.stamp
        if fresh:
            self.stamp = stamp
            self.disks, self.goals, self.scoring, self.blocked = self.vision.sense(obs["rgb"])

        if self.phase == "yield":
            if now - self.since < .65:
                return self._drive(-.16, self.escape_side * .10, yaw, yaw, rate)
            self._enter(self.resume_phase, now)
            self._next_look(now)
        stalled = fresh and self._stalled(now, yaw, obs["rgb"])
        if (self.blocked and self.phase != "reverse_after_push") or stalled:
            self.resume_phase = ("find_home" if self.phase in ("turn_home", "find_home", "deliver") else "search")
            self.escape_side = 1 if self.search_index % 2 == 0 else -1
            self._enter("yield", now)
            return self._drive(-.16, self.escape_side * .10, yaw, yaw, rate)

        if self.phase.startswith("raid_"):
            forward, lateral, heading = self._raid(now, fresh, yaw)
        elif self.phase in ("turn_home", "find_home", "deliver", "reverse_after_push"):
            forward, lateral, heading = self._home(now, yaw)
        else:
            if self.phase == "search" and abs(wrap(self._search_heading() - yaw)) > .65:
                return self._drive(0., 0., self._search_heading(), yaw, rate)
            if fresh and self.phase == "search":
                opponents = self.scoring.get(self.opponent, ())
                self.raid_history = self.raid_history + 1 if opponents else 0
                score = sum(disk.points or 1 for disk in opponents)
                if self.cycles and self.raid_history >= 2 and score >= 3 and MATCH_SECONDS - now >= 13.:
                    self.raid_side = 1 if self.goals[self.opponent].lateral > 0 else -1
                    self._enter("raid_flank", now)
                    return self._drive(0., 0., 0., yaw, rate)
            heading = self.collect_heading if self.phase == "collect" else self._search_heading()
            forward, lateral, heading = self._collect(heading, now, fresh)

        if abs(wrap(heading - yaw)) > .65:
            forward, lateral = 0., 0.
        return self._drive(forward, lateral, heading, yaw, rate)
