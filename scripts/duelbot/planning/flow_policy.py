"""The diagram's search, visual approach, side push or orbit, and delivery loop."""
import math

from core import wrap

from ..decision.routes import opening_target
from ..decision.timed_routes import CLOSEOUT_FROM, COLLECT_UNTIL, choose, stage
from ..execution.drive import motor_action
from ..settings import HOME_HEADING as HOME, MATCH_SECONDS, PUSH_IMPACT_DROP_M_S2, PUSH_IMPACT_MIN_M_S2
from .orbit import orbit_command
from .orbit_policy import Policy as OrbitPolicy, SIDE, STOP

SEARCH_ADVANCE_S = 2.
SEARCH_TURN_RAD_S = 2.70
APPROACH_ORBIT_M = .42
ORBIT_RADIUS_M = .30
ORBIT_TANGENT_M_S = .195
ORBIT_TURN_RAD_S = 1.30
OPENING_ADVANCE_S = 5.
OPENING_LEFT_HEADING = math.pi / 2


class Policy(OrbitPolicy):
    IN_PLACE_TURN_RAD_S = SEARCH_TURN_RAD_S

    def __init__(self, setup):
        super().__init__(setup)
        self.departing_home = False
        self.timed_strategy = setup.get("timed_strategy", False)
        self.intent = None
        self.denial_exit_frames = 0

    def _start_search(self, now, yaw, *, full=False, leaving_home=False):
        self.lock = None
        self.scan_lock = False
        self.raiding = False
        self.intent = None
        self.search_direction = self.rng.choice((-1, 1))
        self.search_yaw = yaw
        self.swept = 0.
        if leaving_home:
            self.departing_home = True
            self._enter("leave_home", now)
        else:
            self._enter("scan_full" if full else "scan_half", now)

    def _home_excluded(self):
        return self.in_goals.get(self.team, ())

    def _candidate(self, yaw):
        own_goal = self._home_excluded()
        candidates = [d for d in self.disks if d not in own_goal and d.forward >= .22
                      and (not self.departing_home
                           or math.cos(yaw + math.atan2(d.lateral, d.forward)) >= 0.)]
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
        return max(candidates, default=None, key=lambda d: d.forward)

    def _approach(self, now, yaw, rate, candidate):
        if candidate is not None:
            self.lock, self.last_seen = candidate, now
            self.target_points = candidate.points
        if self.lock is None or now - self.last_seen > .45:
            self._start_search(now, yaw)
            return motor_action((0., 0.), self.search_direction * SEARCH_TURN_RAD_S)
        disk = self.lock
        bearing = math.atan2(disk.lateral, disk.forward)
        if math.hypot(disk.forward, disk.lateral) <= APPROACH_ORBIT_M and abs(bearing) < .18:
            side = disk in self.in_goals.get(self.opponent, ())
            denial = (self.intent is not None and self.intent.disk==disk
                      and self.intent.intent=="DENY" and side)
            self._lock(disk, now, side_only=side, scan_target=True, yaw=yaw, raid=denial)
            self.denial_exit_frames = 0
            self.departing_home = False
            self.reversed_orbit = False
            return self._place(now, yaw, rate, False, False)
        return self._drive(.20 if abs(bearing) < .27 else 0., 0., wrap(yaw + bearing), yaw, rate)

    def _search(self, now, yaw, rate, candidate):
        if self.phase in ("leave_home", "scan_half", "scan_full"):
            self.swept += self.search_direction * wrap(yaw - self.search_yaw)
            self.search_yaw = yaw
        if self.phase == "leave_home":
            if self.swept < math.pi / 2:
                self.last_motion = True
                return motor_action((0., 0.), self.search_direction * SEARCH_TURN_RAD_S)
            self._enter("scan_half", now)
        if candidate is not None:
            self._enter("approach", now)
            return self._approach(now, yaw, rate, candidate)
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
            if abs(wrap(yaw)) > .09:
                return self._drive(0., 0., 0., yaw, rate)
            self._enter("advance", now)
        if now - self.since < SEARCH_ADVANCE_S:
            return self._drive(.22, 0., 0., yaw, rate)
        self._start_search(now, yaw, full=True)
        return motor_action((0., 0.), self.search_direction * SEARCH_TURN_RAD_S)

    def _place(self, now, yaw, rate, fresh, contact):
        timed_out = now - self.since >= 16.
        lost = now - self.last_seen > .65
        if (contact or timed_out) and self.phase == "orbit_home" and not self.reversed_orbit and not lost:
            self.orbit_direction *= -1
            self.reversed_orbit = True
            self._enter("orbit_home", now)
        elif lost or contact or timed_out:
            self._start_search(now, yaw)
            return self._search(now, yaw, rate, None)
        if now - self.last_seen > .26:
            self.last_motion = False
            return STOP
        command, aligned = orbit_command(
            self.lock, yaw, self.push_yaw, direction=self.orbit_direction,
            reference_radius=ORBIT_RADIUS_M, tangent_limit=ORBIT_TANGENT_M_S,
            turn_limit=ORBIT_TURN_RAD_S)
        if fresh:
            self.aligned_frames = self.aligned_frames + 1 if aligned else 0
        if self.aligned_frames >= 2:
            if self.phase == "orbit_side":
                self._enter("side_push", now)
            else:
                self._start_home_push(now)
            return STOP
        forward, lateral, turn = command
        self.last_motion = math.hypot(forward, lateral) > .04 or abs(turn) > .25
        return motor_action((forward, lateral), turn)

    def _hit(self, accel):
        impact = False
        for sample in accel:
            previous = self.last_accel_x
            self.last_accel_x = sample
            impact |= (previous is not None and sample <= -PUSH_IMPACT_MIN_M_S2
                       and previous - sample >= PUSH_IMPACT_DROP_M_S2)
        return impact

    def _begin_scan(self, now):
        # Deep delivery uses this when it loses the target before establishing possession.
        self._start_search(now, self.current_yaw)

    def _seek_target(self, now, yaw, rate, fresh):
        return self._search(now, yaw, rate, self._candidate(yaw) if fresh else None)

    def video_overlay(self):
        overlay = super().video_overlay()
        overlay["flowchart"] = True
        overlay["clock_stage"] = stage(self.now) if self.timed_strategy else "STANDARD"
        if self.intent is not None:
            overlay["intent"] = self.intent.intent
            overlay["target_eta_s"] = round(self.intent.seconds,1)
        if self.stamp is not None:
            overlay["home_goal_excluded"] = len(self.in_goals.get(self.team, ()))
        if self.phase in ("approach", "side_retreat") and self.lock is not None and self.stamp - self.last_seen <= .26:
            overlay["target"] = dict(pixel=self.lock.pixel, points=self.target_points)
        if self.phase == "orbit_home" and self.reversed_orbit:
            overlay["orbit_retry"] = True
        return overlay

    def act(self, obs):
        now, yaw, rate = obs["time_s"], obs["yaw_from_start_rad"], obs["gyro_z_rad_s"]
        self.now = now
        self.current_yaw = yaw
        if self.reset_id != obs["reset_id"]:
            first_start = self.reset_id is None
            self.reset_id = obs["reset_id"]
            self.vision.reset()
            self.stamp = None
            self.last_accel_x = None
            self.departing_home = False
            self.still_reference, self.last_motion = None, False
            if first_start:
                self.lock = None
                self._enter("opening_forward", now)
            else:
                self._start_search(now, yaw)
        stamp = obs["image_time_s"]
        if now >= MATCH_SECONDS or stamp is None or obs["rgb"] is None or now - stamp > .35:
            self.last_motion, self.still_reference = False, None
            return STOP
        fresh = stamp != self.stamp
        if fresh:
            self.stamp = stamp
            self.disks, self.goals, self.in_goals, _, self.wall = self.vision.inspect(
                obs["rgb"], self.team, debug=self.video_debug, wide_detection=True, fill_own_goal=True)
            if self.phase in ("orbit_home", "orbit_side", "side_push", "deep_push"):
                self._reassociate(now, yaw)
                if self.phase.startswith("orbit") and self.lock in self.in_goals.get(self.team, ()):
                    self._start_search(now, yaw)
        impact = self._hit(obs.get("accel_x_m_s2", ()))
        if self.phase == "opening_forward":
            if now - self.since < OPENING_ADVANCE_S:
                return self._drive(.22, 0., 0., yaw, rate)
            self._enter("opening_left", now)
        if self.phase == "opening_left":
            if abs(wrap(OPENING_LEFT_HEADING - yaw)) > math.radians(5.) or abs(rate) > .28:
                return self._drive(0., 0., OPENING_LEFT_HEADING, yaw, rate)
            self._start_search(now, yaw)
        if self.phase in ("leave_home", "scan_half", "scan_full", "face_zero", "advance"):
            return self._seek_target(now, yaw, rate, fresh)
        if self.phase == "approach":
            return self._approach(now, yaw, rate, self._candidate(yaw) if fresh else None)
        if self.phase.startswith("orbit"):
            near_wall = self.wall is not None and self.wall < .28
            stalled = fresh and self._stalled(now, yaw, obs["rgb"])
            contact = now - self.since >= .45 and (stalled or (near_wall and impact))
            return self._place(now, yaw, rate, fresh, contact)
        if self.phase == "side_push":
            if self.raiding and fresh:
                exited = (self.last_seen==now and self.lock is not None and self.opponent in self.goals
                          and self.lock not in self.in_goals.get(self.opponent, ()))
                self.denial_exit_frames = self.denial_exit_frames + 1 if exited else 0
            if (self.denial_exit_frames>=2 or (now - self.since >= .40 and impact)
                    or now - self.since >= 4.):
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
            if abs(wrap(HOME - yaw)) > .09:
                return self._drive(0., 0., HOME, yaw, rate)
            self._start_home_push(now)
            # The side route returns home even when the pushed disk is below the camera.
            self.home_near = True
        if self.phase == "deep_push":
            return self._push_home(now, yaw, rate, obs.get("accel_x_m_s2", ()))
        if self.phase == "retreat":
            if now - self.since < 1.4:
                return self._drive(-.20, 0., HOME, yaw, rate)
            self._start_search(now, yaw, leaving_home=True)
            return self._search(now, yaw, rate, None)
        raise RuntimeError(f"Unknown diagram phase {self.phase}")
