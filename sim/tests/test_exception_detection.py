"""Exercise timed and evidence-based reports, including missing evidence."""
import math
from pathlib import Path
from queue import Empty
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SIM = Path(__file__).resolve().parents[1]
SCRIPTS = SIM.parent / "scripts"
sys.path[:0] = [str(SIM / "runtime"), str(SCRIPTS)]

from chessbot.watchdog import ExceptionMonitor, load_profiles
from duelbot.modeling.observations import Disk, Goal
from duelbot.perception.orbit_vision import OrbitVision
from duelbot.planning import flow_policy, orbit_policy


class ExceptionDetectionTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.profiles = load_profiles()

    def monitor(self, profile):
        return ExceptionMonitor(self.profiles[profile], clock=lambda: self.now, simulated=True)

    def reports_at(self, monitor, now):
        self.now = now
        monitor.synchronize()
        return monitor.drain()

    def test_every_configured_state_has_a_deadline(self):
        for profile, config in self.profiles.items():
            for state, (limit, waiting_for) in config["states"].items():
                with self.subTest(profile=profile, state=state), self.monitor(profile) as monitor:
                    self.now = 0.
                    monitor.transition(state)
                    self.assertEqual(self.reports_at(monitor, limit - .001), [])
                    [report] = self.reports_at(monitor, limit)
                    self.assertEqual((report.code, report.state, report.waiting_for),
                                     ("STATE_TIMEOUT", state, waiting_for))
                    self.assertEqual((report.elapsed_s, report.clock, report.cause),
                                     (limit, "simulation", "unknown"))
                    self.assertEqual(self.reports_at(monitor, limit + 2), [])

    def test_worker_reports_while_state_machine_is_blocked(self):
        profile = {"states": {"PUSH": [.05, "push_done"]}, "actions": {}}
        with ExceptionMonitor(profile) as monitor:
            monitor.transition("PUSH")
            report = monitor.reports.get(timeout=2)
            self.assertEqual((report.kind, report.code, report.scope),
                             ("Exception", "STATE_TIMEOUT", "PUSH"))
            self.assertGreaterEqual(report.detected_s, report.deadline_s)
            self.assertGreaterEqual(report.reported_s, report.detected_s)
            with self.assertRaises(Empty):
                monitor.reports.get(timeout=.05)

    def test_normal_exit_and_late_exit_keep_the_correct_state_identity(self):
        with self.monitor("reactive") as monitor:
            monitor.transition("SEARCH_PIECE")
            self.now = 2.
            monitor.transition("APPROACH_PIECE")
            self.assertEqual(self.reports_at(monitor, 8.), [])
            self.now = 10.
            monitor.transition("VERIFY_CAPTURE")
            [report] = self.reports_at(monitor, 10.)
            self.assertEqual(report.state, "APPROACH_PIECE")
            self.assertEqual(report.entered_s, 2.)
            monitor.transition("APPROACH_PIECE")
            [new_report] = self.reports_at(monitor, 18.)
            self.assertNotEqual(report.state_instance_id, new_report.state_instance_id)

    def test_wall_blocked_orbit_retry_preserves_original_deadline(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 77})
        with policy.start_exception_monitor(lambda: self.now) as monitor:
            target = Disk(.35, 0., (300., 290.), "B", 10)
            policy._lock(target, 0., side_only=False, yaw=0.)
            policy.reversed_orbit = False
            for t, contact in ((2., False), (8., True), (14., False)):
                self.now = policy.last_seen = t
                policy._place(t, math.radians(135), 0., False, contact, wall_blocked=contact)
                self.assertEqual(policy.phase, "orbit_home")
                self.assertEqual(self.reports_at(monitor, t), [])
            self.assertTrue(policy.reversed_orbit)
            self.assertEqual(policy.since, 8.)
            self.assertEqual(policy.orbit_started_s, 0.)
            [report] = self.reports_at(monitor, 16.)
            self.assertEqual((report.code, report.scope, report.state, report.entered_s),
                             ("ACTION_TIMEOUT", "orbit_piece", "orbit_home", 0.))
            self.assertEqual(self.reports_at(monitor, 17.), [])
            policy.last_seen = self.now
            policy._place(17., math.radians(135), 0., False, False)
            self.assertEqual(policy.phase, "scan_half")

    def test_search_repeats_without_each_state_timing_out(self):
        with self.monitor("flow") as monitor:
            monitor.transition("scan_half", "seek_and_approach_piece")
            # Repeated legitimate search transitions do not prove a target was found.
            for time, phase in ((1., "face_zero"), (2., "advance"), (4., "scan_full"),
                                (7., "scan_half"), (10., "face_zero"), (12., "advance"),
                                (14., "scan_full")):
                self.now = time
                monitor.transition(phase, "seek_and_approach_piece")
                self.assertEqual(self.reports_at(monitor, time), [])
            [report] = self.reports_at(monitor, 15.)
            self.assertEqual((report.code, report.scope),
                             ("ACTION_TIMEOUT", "seek_and_approach_piece"))

    def test_missing_goal_without_impact_reports_before_push_timeout(self):
        with patch.object(orbit_policy, "OrbitVision") as vision:
            vision.return_value.inspect.return_value = ((), {}, {}, (), None)
            policy = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 77})
        with policy.start_exception_monitor(lambda: self.now) as monitor:
            policy.reset_id, policy.stamp = 0, None
            policy.lock, policy.last_seen = None, 0.
            policy._start_home_push(0.)
            policy.home_near = True
            for i in range(1, 29):
                self.now = i / 2
                action = policy.act(dict(
                    time_s=self.now, image_time_s=self.now, rgb=np.zeros((8, 8, 3), np.uint8),
                    reset_id=0, yaw_from_start_rad=flow_policy.HOME, gyro_z_rad_s=0.,
                    accel_x_m_s2=(0.,) * 10))
                if i < 28:
                    self.assertEqual(policy.phase, "push_back")
                    self.assertTrue(all(pwm > 0 for pwm in action["motor_pwm"]))
                    reports = self.reports_at(monitor, self.now)
                    self.assertEqual([r.exception_name for r in reports],
                                     ["SCORE_ZONE_SEARCH_TIMEOUT"] if i == 20 else [])
            self.assertEqual(policy.phase, "retreat")
            [report] = self.reports_at(monitor, 14.)
            self.assertEqual((report.code, report.state, report.cause),
                             ("STATE_TIMEOUT", "push_back", "unknown"))
            self.assertEqual(report.exception_name, "PUSH_TIMEOUT")

    def test_match_reset_restarts_action_and_state_deadlines(self):
        with self.monitor("flow") as monitor:
            monitor.transition("scan_full", "seek_and_approach_piece")
            self.now = 6.
            monitor.transition("scan_half", "seek_and_approach_piece", reset=True)
            self.assertEqual(self.reports_at(monitor, 7.), [])
            [report] = self.reports_at(monitor, 11.)
            self.assertEqual((report.state, report.entered_s), ("scan_half", 6.))
            self.assertEqual(self.reports_at(monitor, 15.), [])
            [report] = self.reports_at(monitor, 21.)
            self.assertEqual((report.code, report.entered_s), ("ACTION_TIMEOUT", 6.))

    def flow_session(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 77})
        policy.vision.floor_advance.return_value = None
        policy.vision._piece_center.side_effect = lambda disk: (disk.forward, disk.lateral)
        policy.reset_id, policy.stamp = 0, None
        policy.still_reference, policy.last_motion = None, False
        policy._stalled = lambda *_: False
        return policy, self.enterContext(policy.start_exception_monitor(lambda: self.now))

    def tick(self, policy, monitor, t, *, disks=(), goals=None, memberships=None, yaw=0., rate=0., accel=()):
        self.now = t
        policy.vision.inspect.return_value = (disks, goals or {}, memberships or {}, (), None)
        policy.act(dict(time_s=t, image_time_s=t, rgb=np.zeros((8, 8, 3), np.uint8),
                        reset_id=0, yaw_from_start_rad=yaw, gyro_z_rad_s=rate,
                        accel_x_m_s2=accel))
        return self.reports_at(monitor, t)

    def test_named_deadlines_keep_generic_codes_and_evidence(self):
        cases = [
            ("approach", None, 8., "APPROACH_TIMEOUT"),
            ("opening_left", None, 5., "TURN_TIMEOUT"),
            ("orbit_home", "orbit_piece", 16., "ORBIT_TIMEOUT"),
            ("scan_half", "seek_and_approach_piece", 15., "SEARCH_TIMEOUT"),
            ("retreat", None, 2.5, "RETREAT_CLEARANCE_TIMEOUT"),
        ]
        for state, action, seconds, name in cases:
            with self.subTest(name=name), self.monitor("flow") as monitor:
                self.now = 0.
                monitor.transition(state, action)
                monitor.annotate(action=bool(action), source="test")
                reports = self.reports_at(monitor, seconds)
                found = [r for r in reports if r.exception_name == name and r.evidence]
                self.assertEqual([r.code for r in found],
                                 ["ACTION_TIMEOUT" if action else "STATE_TIMEOUT"])
                self.assertEqual(found[0].evidence, {"source": "test"})

    def test_opening_and_motion_alerts_require_valid_floor_flow(self):
        for reading, expected in [
            (None, set()), (.04, set()),
            (0., {"MOTION_NO_PROGRESS", "OPENING_ADVANCE_UNCONFIRMED"}),
            (-.04, {"MOTION_NO_PROGRESS", "OPENING_ADVANCE_UNCONFIRMED"}),
        ]:
            with self.subTest(reading=reading):
                self.now = 0.
                policy, monitor = self.flow_session()
                policy.vision.floor_advance.return_value = reading
                policy._enter("opening_forward", self.now)
                names = []
                for n in range(26):
                    names.extend(r.exception_name for r in self.tick(policy, monitor, n / 5))
                self.assertEqual(set(names), expected)
                self.assertEqual(len(names), len(expected))
                self.assertEqual(policy.phase, "opening_left")

    def test_turn_oscillation_needs_multiple_reversals_and_reports_once(self):
        policy, monitor = self.flow_session()
        policy._enter("opening_left", 0.)
        reports = []
        for i in range(6):
            yaw = math.pi / 2 + math.radians(6.) * (-1)**i
            reports.extend(self.tick(policy, monitor, i / 5, yaw=yaw))
        [report] = reports
        self.assertEqual(report.exception_name, "TURN_OSCILLATION")
        self.assertEqual(report.evidence["reversals"], 3)
        self.assertEqual(policy.phase, "opening_left")

    def test_turn_reports_repeated_departures_on_same_side_of_target(self):
        policy, monitor = self.flow_session()
        policy._enter("opening_left", 0.)
        reports = []
        for i in range(6):
            yaw = math.pi / 2 - math.radians(6. if i % 2 else 4.)
            reports.extend(self.tick(policy, monitor, i / 5, yaw=yaw, rate=.5))
        [report] = reports
        self.assertEqual(report.exception_name, "TURN_OSCILLATION")
        self.assertEqual((report.evidence["reversals"], report.evidence["tolerance_departures"]),
                         (0, 3))

    def test_relock_loop_distinguishes_confirmed_loss_from_short_dropout(self):
        policy, monitor = self.flow_session()
        target = Disk(.65, 0., (290., 250.), "A", 5)
        policy._start_search(0., 0.)
        for attempt in range(4):
            t = float(attempt)
            reports = self.tick(policy, monitor, t, disks=(target,))
            expected = ["TARGET_RELOCK_LOOP"] if attempt == 3 else []
            self.assertEqual([r.exception_name for r in reports], expected)
            self.assertEqual(self.tick(policy, monitor, t + .2), [])
            [report] = self.tick(policy, monitor, t + .6)
            self.assertEqual(report.exception_name, "TARGET_LOST")
            self.assertEqual(policy.phase, "scan_half")

    def test_orbit_region_conflict_requires_consecutive_frames_for_same_lock(self):
        policy, monitor = self.flow_session()
        disk = Disk(.35, 0., (300., 250.), "A", 5)
        rival = Goal("B", .24, 0., .65)
        policy._lock(disk, 0., yaw=0.)
        policy.reversed_orbit = False
        for t, hits in ((.2, (disk,)), (.4, ()), (.6, (disk,))):
            self.assertEqual(self.tick(policy, monitor, t, disks=(disk,), goals={"B": rival},
                                       memberships={"B": hits}), [])
        [report] = self.tick(policy, monitor, .8, disks=(disk,), goals={"B": rival},
                             memberships={"B": (disk,)})
        self.assertEqual(report.exception_name, "ORBIT_ROUTE_CONFLICT")
        self.assertEqual(policy.phase, "side_extract")

    def test_side_extract_deadline_matches_the_entered_route(self):
        for route, limit in (("own_upper_start", 15.), ("own_start_unknown", 15.),
                             ("own_lower_start", 15.), ("rear_space", 10.)):
            with self.subTest(route=route):
                self.now = 0.
                with patch.object(orbit_policy, "OrbitVision"):
                    policy = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 77})
                policy.goals = {}
                with policy.start_exception_monitor(lambda: self.now) as monitor:
                    disk = Disk(.35, 0., (300., 250.), "A", 5)
                    policy._begin_side_extract(disk, 0., 0., {}, route)
                    self.assertEqual(policy.extract_deadline, limit)
                    self.assertEqual(self.reports_at(monitor, limit - .001), [])
                    [report] = self.reports_at(monitor, limit)
                    self.assertEqual((report.exception_name, report.timeout_s),
                                     ("SIDE_EXTRACT_TIMEOUT", limit))

    def test_already_scored_is_reported_before_existing_policy_releases_lock(self):
        policy, monitor = self.flow_session()
        disk = Disk(.36, 0., (300., 250.), "A", 5)
        own = Goal("A", .24, 0., .65)
        policy._lock(disk, 0., yaw=0.)
        policy.reversed_orbit = False
        [report] = self.tick(policy, monitor, .2, disks=(disk,), goals={"A": own},
                             memberships={"A": (disk,)})
        self.assertEqual((report.exception_name, report.state), ("TARGET_ALREADY_SCORED", "orbit_home"))
        self.assertEqual(policy.phase, "scan_half")

    def test_wrong_score_zone_reports_only_when_alternate_region_repeats(self):
        policy, monitor = self.flow_session()
        policy._enter("face_home", 0.)
        contradiction = {"observed_region": "start_strip", "label_support": .92}
        for t, cue in ((.2, contradiction), (.4, None), (.6, contradiction)):
            policy.vision.goal_contradiction = cue
            self.assertEqual(self.tick(policy, monitor, t), [])
        [report] = self.tick(policy, monitor, .8)
        self.assertEqual(report.exception_name, "SCORE_ZONE_CONFLICT")
        self.assertEqual(report.evidence["observed_region"], "start_strip")

    def test_goal_conflict_requires_spatial_support_in_the_selected_entrance_region(self):
        vision = OrbitVision.__new__(OrbitVision)
        vision.floor_x = np.arange(.20, 1.50, .015)
        vision.floor_y = np.arange(-.7, .70, .015)
        fx, fy = np.meshgrid(vision.floor_x, vision.floor_y)
        vision.valid = np.ones_like(fx, dtype=bool)
        goal = Goal("A", .42, 0., .81)
        near = (fx > .44) & (fx < .62) & (abs(fy) < .18)
        self.assertIsNone(vision.conflicting_region(goal, {"start_strip": np.roll(near, 40, axis=1)}, "test"))
        evidence = vision.conflicting_region(goal, {"start_strip": near}, "test")
        self.assertEqual(evidence["observed_region"], "start_strip")
        self.assertGreaterEqual(evidence["label_support"], .85)

    def test_push_completion_conflict_and_retreat_clearance(self):
        policy, monitor = self.flow_session()
        disk = Disk(.25, 0., (300., 250.), "A", 5)
        goal = Goal("A", .43, 0., .68)
        home = flow_policy.HOME
        policy._lock(disk, 0., yaw=home)
        policy._start_home_push(0.)
        policy.home_near = policy.goal_entry_seen = True
        self.assertEqual(self.tick(policy, monitor, .2, disks=(disk,), goals={"A": goal}, yaw=home), [])
        for t in (.3, .4):
            self.assertEqual(self.tick(policy, monitor, t, disks=(disk,), goals={"A": goal},
                                       yaw=home, accel=(0.,) * 10), [])
        self.assertEqual(self.tick(policy, monitor, .5, disks=(disk,), goals={"A": goal},
                                   yaw=home, accel=(0.,) * 7 + (-3.,) * 3), [])
        self.assertEqual(policy.phase, "retreat")
        self.assertEqual(self.tick(policy, monitor, .7, goals={"A": goal}, yaw=home), [])
        self.assertEqual(self.tick(policy, monitor, .9, disks=(disk,), goals={"A": goal}, yaw=home), [])
        [report] = self.tick(policy, monitor, 1.1, disks=(disk,), goals={"A": goal}, yaw=home)
        self.assertEqual(report.exception_name, "PUSH_COMPLETION_CONFLICT")
        [report] = self.tick(policy, monitor, 1.9, yaw=home)
        self.assertEqual(report.exception_name, "RETREAT_CLEARANCE_TIMEOUT")
        self.assertEqual(report.evidence["clearance"], "unconfirmed")


if __name__ == "__main__":
    unittest.main()
