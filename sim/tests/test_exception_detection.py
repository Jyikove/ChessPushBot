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
sys.path[:0] = [str(SIM), str(SIM / "runtime"), str(SCRIPTS)]

from chessbot.watchdog import ExceptionMonitor, load_profiles
from duelbot.modeling.observations import Disk, Goal
from duelbot.perception.orbit_vision import EndGeometry, OrbitVision
from duelbot.planning import flow_policy, orbit_policy
from duelbot.planning.diagnostics import FlowDiagnostics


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

    def test_command_comparison_uses_measured_body_motion(self):
        forward = (160,) * 4
        left = (-160, 160, 160, -160)
        turn = (-120, 120, -120, 120)
        stopped = (0,) * 4
        for pwm, velocity, rate, expected in (
            (forward, (0., .12), 0., "translation_wrong_direction"),
            (left, (0., -.14), 0., "translation_wrong_direction"),
            (forward, (.04, 0.), 0., "translation_too_slow"),
            (forward, (0., 0.), 0., "translation_stalled"),
            (turn, None, -.6, "turn_reversed"),
            (turn, None, 0., "turn_stalled"),
            (stopped, (.13, 0.), 0., "uncommanded_translation"),
            (forward, (.16, 0.), .6, "uncommanded_rotation"),
            (forward, (.16, 0.), 0., None),
            (left, (0., .15), 0., None),
            (forward, None, 0., None),
        ):
            with self.subTest(expected=expected, pwm=pwm), self.monitor("flow") as monitor:
                self.now = 0.
                monitor.transition("orbit_behind_piece", "orbit_piece")
                d = FlowDiagnostics(monitor)
                reports = []
                for i in range(12):
                    t = i * .2
                    d.record_command(t, pwm)
                    motion = None if velocity is None else (-.2*velocity[0], -.2*velocity[1], -.2*rate)
                    d.compare_motion(t, t+.2, rate*.2, motion)
                    reports.extend(self.reports_at(monitor, t+.2))
                self.assertEqual([r.evidence["reasons"] for r in reports], [[expected]] if expected else [])
                if expected:
                    self.assertAlmostEqual(reports[0].evidence["verified_s"], 1.6)

    def test_compensating_commands_do_not_look_like_an_idle_vehicle(self):
        with self.monitor("flow") as monitor:
            monitor.transition("approach_target", "seek_and_approach_piece")
            d = FlowDiagnostics(monitor)
            for i in range(12):
                t = .2 * i
                d.record_command(t, (160,) * 4)
                d.record_command(t+.1, (-160,) * 4)
                d.compare_motion(t, t+.2, 0., (-.03, 0., 0.))
            self.assertFalse(self.reports_at(monitor, 2.4))

    def test_vehicle_deadlock_needs_opponent_command_and_continuous_low_motion(self):
        scene = np.full((240, 320, 3), 170, np.uint8)
        for y in range(28, 97, 12):
            for x in range(18, 90, 12):
                scene[y:y+3, x:x+3] = 45
        opponent = scene.copy()
        opponent[55:120, 123:213] = (30, 64, 85)
        opponent[120:143, 93:248] = (174, 96, 32)
        for case, frame, speed, pwm, yaw_rate in (
            ("blocked", opponent, 0., 150, 0.),
            ("background_fallback", opponent, None, 150, 0.),
            ("wall_without_car", scene, 0., 150, 0.),
            ("still_moving", opponent, .09, 150, 0.),
            ("turning", opponent, 0., 150, .3),
            ("no_drive", opponent, 0., 0, 0.),
        ):
            with self.subTest(case=case), self.monitor("flow") as monitor:
                self.now = 0.
                monitor.transition("push_toward_goal", "deliver_home")
                diagnostic = FlowDiagnostics(monitor)
                diagnostic.command = (pwm,) * 4
                reports = []
                for step in range(10):
                    self.now = step / 5
                    diagnostic.floor_velocity_m_s = speed
                    diagnostic.vehicle_deadlock(self.now, yaw_rate * self.now, frame)
                    reports += self.reports_at(monitor, self.now)
                if case in ("blocked", "background_fallback"):
                    [report] = reports
                    self.assertEqual(report.code, "VEHICLE_DEADLOCK")
                    self.assertAlmostEqual(report.detected_s, 1.2)
                    method = "stationary_floor_flow" if speed is not None else "stationary_background"
                    self.assertEqual(report.evidence["method"], method)
                else:
                    self.assertEqual(reports, [])

    def test_fused_vehicle_deadlock_needs_encounter_and_motion_evidence(self):
        turn = (-120,120,-120,120)
        left = (-160,160,160,-160)
        for case, pwm, measured, wall, expected in (
                ("visible_sideways", left, (-.03,0.,0.), None, "visible_opponent_mismatch"),
                ("tracking_normally", left, (0.,-.03,0.), None, None),
                ("slip_without_opponent", left, (-.03,0.,0.), None, None),
                ("turned_away", turn, None, None, "suspected_side_contact"),
                ("near_wall", turn, None, .20, None),
                ("no_sighting", turn, None, None, None)):
            with self.subTest(case=case), self.monitor("flow") as monitor:
                monitor.transition("orbit_behind_piece", "orbit_piece")
                d = FlowDiagnostics(monitor)
                scene = np.full((240,320,3), 170, np.uint8)
                car = scene.copy()
                car[55:120,123:213] = (30,64,85)
                car[120:143,93:248] = (174,96,32)
                reports = []
                for i in range(11):
                    t = i*.2
                    visible = case not in ("slip_without_opponent","no_sighting") and (
                        case in ("visible_sideways","tracking_normally") or i < 2)
                    yaw = 1.2 if i >= 2 and case in ("turned_away","near_wall") else 0.
                    if i:
                        d.compare_motion(t-.2,t,1.2 if i==2 and yaw else 0.,measured)
                    d.record_command(t, pwm)
                    d.vehicle_deadlock(t, yaw, car if visible else scene,phase="orbit_behind_piece",wall_m=wall)
                    reports.extend(self.reports_at(monitor,t))
                events = [r for r in reports if r.code=="VEHICLE_DEADLOCK"]
                self.assertEqual([r.evidence["method"] for r in events], [expected] if expected else [])
                if case=="visible_sideways":
                    self.assertAlmostEqual(events[0].evidence["verified_s"], .6)

    def test_oblique_blockage_needs_drive_and_visible_stationary_background(self):
        rng = np.random.default_rng(23)
        scene = np.repeat(rng.integers(135, 215, (240, 320, 1), dtype=np.uint8), 3, axis=2)
        for pwm, rate, texture, expected in (
                ((-120, 120, 120, -120), 0., True, True),
                ((-140, -90, -120, -110), 0., True, True),
                ((-100, 100, -100, 100), .5, True, False),
                ((-100, 100, -100, 100), 0., False, True),
                ((0, 0, 0, 0), 0., True, False),
                ((-120, 120, 120, -120), 0., False, False)):
            with self.subTest(pwm=pwm, rate=rate, texture=texture), self.monitor("flow") as monitor:
                self.now = 0.
                monitor.transition("orbit_behind_piece", "orbit_piece")
                d = FlowDiagnostics(monitor)
                d.command = pwm
                frame = scene if texture else np.full_like(scene, 120)
                reports = []
                for i in range(12):
                    self.now = i * .2
                    d.check_blocked_motion(self.now, self.now * rate, frame)
                    reports.extend(self.reports_at(monitor, self.now))
                self.assertEqual([r.code for r in reports], ["DRIVE_BLOCKED_UNKNOWN"] if expected else [])

    def test_stall_retry_reports_only_with_motion_command_and_no_progress(self):
        import cv2

        rng = np.random.default_rng(81)
        frame = np.repeat(rng.integers(135, 215, (240, 320, 1), dtype=np.uint8), 3, axis=2)
        for pwm, pixels_per_frame, expected in (
                ((90, 90, 90, 90), 0., True),
                ((90, 90, 90, 90), .5, False),
                ((0, 0, 0, 0), 0., False)):
            with self.subTest(pwm=pwm, motion=pixels_per_frame), self.monitor("flow") as monitor:
                self.now = 0.
                monitor.transition("push_into_goal", "deliver_home")
                d = FlowDiagnostics(monitor)
                d.command = pwm
                reports = []
                for i in range(9):
                    self.now = i * .2
                    shift = np.float32([[1., 0., pixels_per_frame * i], [0., 1., 0.]])
                    image = cv2.warpAffine(frame, shift, (320, 240), borderMode=cv2.BORDER_REFLECT)
                    d.check_blocked_motion(self.now, 0., image, retry_action=True)
                    reports.extend(self.reports_at(monitor, self.now))
                self.assertEqual([r.code for r in reports], ["ACTION_STALLED"] if expected else [])

    def test_slow_ground_motion_under_a_strong_command_retries_early(self):
        with self.monitor("flow") as monitor:
            self.now = 0.
            monitor.transition("orbit_behind_piece", "orbit_piece")
            d = FlowDiagnostics(monitor)
            frame = np.full((240, 320, 3), 130, dtype=np.uint8)
            pwm = (-100, 100, 100, -100)
            d.record_command(0., pwm)
            reports = []
            for i in range(1, 6):
                start, self.now = (i - 1) * .15, i * .15
                d.compare_motion(start, self.now, .009, (0., -.0045, 0.))
                d.check_blocked_motion(self.now, i * .009, frame, retry_action=True)
                reports.extend(self.reports_at(monitor, self.now))
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0].exception_name, "ACTION_STALLED")
            self.assertEqual(reports[0].evidence["method"], "low_progress_under_command")
            self.assertAlmostEqual(reports[0].evidence["verified_s"], .75)

    def test_escape_background_rejects_pure_yaw_and_unobserved_motion(self):
        import cv2
        import json
        from duelbot.perception.opponent_vehicle import lateral_background
        from duelbot.perception.vision import Vision
        vision = Vision(json.loads((SIM / "resources/camera/camera_profile.json").read_text()))
        rng = np.random.default_rng(77)
        before = rng.uniform([35, 25], [275, 110], (35, 2))
        uv = cv2.undistortPoints((2 * before).reshape(-1, 1, 2), vision.intrinsics,
                                 vision.distortion).reshape(-1, 2)
        rays = np.column_stack((uv, np.ones(len(uv)))) @ vision.optical_to_car.T
        angle = .065
        c, s = math.cos(angle), math.sin(angle)
        yaw_only = rays @ np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
        def classify(points):
            pixels, _ = cv2.projectPoints(points @ vision.optical_to_car, np.zeros(3), np.zeros(3),
                                          vision.intrinsics, vision.distortion)
            with patch("duelbot.perception.opponent_vehicle._background_tracks",
                       return_value=(before, pixels.reshape(-1, 2) / 2)):
                return lateral_background(None, None, 1, angle, vision)
        self.assertNotEqual(classify(yaw_only), "moving")
        self.assertEqual(classify(yaw_only - (0., .04, 0.)), "moving")
        with patch("duelbot.perception.opponent_vehicle._background_tracks", return_value=None):
            self.assertIsNone(lateral_background(None, None, 1, 0., vision))

    def test_blade_clearance_requires_visible_blade_on_expected_side(self):
        import json
        from duelbot.perception.opponent_vehicle import blade_clear_of_heading
        from duelbot.perception.vision import Vision
        vision = Vision(json.loads((SIM / "resources/camera/camera_profile.json").read_text()))
        self.assertFalse(blade_clear_of_heading(None, 0., 1, vision))
        self.assertFalse(blade_clear_of_heading((100, 125, 150, 72), 0., 1, vision))
        box = (248, 125, 68, 72)
        self.assertTrue(blade_clear_of_heading(box, 0., 1, vision))
        self.assertFalse(blade_clear_of_heading(box, 0., -1, vision))
        self.assertFalse(blade_clear_of_heading(box, .6, 1, vision))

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
            for t, contact in ((1., False), (3., True), (6.9, False)):
                self.now = policy.last_seen = t
                policy._place(t, math.radians(135), 0., False, contact, wall_blocked=contact)
                self.assertEqual(policy.phase, "orbit_behind_piece")
                self.assertEqual(self.reports_at(monitor, t), [])
            self.assertTrue(policy.reversed_orbit)
            self.assertEqual(policy.since, 3.)
            self.assertEqual(policy.orbit_started_s, 0.)
            [report] = self.reports_at(monitor, 7.)
            self.assertEqual((report.code, report.scope, report.state, report.entered_s),
                             ("ACTION_TIMEOUT", "orbit_piece", "orbit_behind_piece", 0.))
            self.assertEqual(self.reports_at(monitor, 7.1), [])
            policy.last_seen = self.now
            policy._place(7.1, math.radians(135), 0., False, False)
            self.assertEqual(policy.phase, "scan")

    def test_search_repeats_without_each_state_timing_out(self):
        with self.monitor("flow") as monitor:
            monitor.transition("scan", "seek_and_approach_piece")
            # Repeated legitimate search transitions do not prove a target was found.
            for time, phase in ((1., "turn_to_patrol"), (2., "patrol_forward"), (4., "scan"),
                                (17., "turn_to_patrol"), (19., "patrol_forward"),
                                (21., "scan")):
                self.now = time
                monitor.transition(phase, "seek_and_approach_piece")
                self.assertEqual(self.reports_at(monitor, time), [])
            [report] = self.reports_at(monitor, 38.)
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
                    self.assertEqual(policy.phase, "push_toward_goal")
                    if i % 3 == 0:  # 1.5 s between observation windows
                        self.assertEqual(action, flow_policy.STOP)
                        self.assertTrue(policy.push_view.observing)
                    else:
                        self.assertTrue(all(pwm > 0 for pwm in action["motor_pwm"]))
                    reports = self.reports_at(monitor, self.now)
                    self.assertEqual([r.exception_name for r in reports],
                                     ["SCORE_ZONE_SEARCH_TIMEOUT"] if i == 20 else [])
            self.assertEqual(policy.phase, "reverse_after_push")
            [report] = self.reports_at(monitor, 14.)
            self.assertEqual((report.code, report.state, report.cause),
                             ("STATE_TIMEOUT", "push_toward_goal", "unknown"))
            self.assertEqual(report.exception_name, "PUSH_TIMEOUT")

    def test_match_reset_restarts_action_and_state_deadlines(self):
        with self.monitor("flow") as monitor:
            monitor.transition("scan", "seek_and_approach_piece")
            self.now = 6.
            monitor.transition("scan", "seek_and_approach_piece", reset=True)
            self.assertEqual(self.reports_at(monitor, 7.), [])
            self.assertEqual(self.reports_at(monitor, 17.), [])
            [report] = self.reports_at(monitor, 27.)
            self.assertEqual((report.state, report.entered_s), ("scan", 6.))
            self.assertEqual(self.reports_at(monitor, 38.), [])
            [report] = self.reports_at(monitor, 44.)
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
            ("approach_target", None, 8., "APPROACH_TIMEOUT"),
            ("turn_left_90", None, 5., "TURN_TIMEOUT"),
            ("orbit_behind_piece", "orbit_piece", 7., "ORBIT_TIMEOUT"),
            ("scan", "seek_and_approach_piece", 38., "SEARCH_TIMEOUT"),
            ("reverse_after_push", None, 2.5, "RETREAT_CLEARANCE_TIMEOUT"),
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
                policy._enter("drive_from_start", self.now)
                names = []
                for n in range(26):
                    names.extend(r.exception_name for r in self.tick(policy, monitor, n / 5))
                self.assertEqual(set(names), expected)
                self.assertEqual(len(names), len(expected))
                self.assertEqual(policy.phase, "turn_left_90")

    def test_turn_oscillation_needs_multiple_reversals_and_reports_once(self):
        policy, monitor = self.flow_session()
        policy._enter("turn_left_90", 0.)
        reports = []
        for i in range(6):
            yaw = math.pi / 2 + math.radians(12.) * (-1)**i
            reports.extend(self.tick(policy, monitor, i / 5, yaw=yaw))
        [report] = reports
        self.assertEqual(report.exception_name, "TURN_OSCILLATION")
        self.assertEqual(report.evidence["reversals"], 3)
        self.assertEqual(policy.phase, "turn_left_90")

    def test_turn_reports_repeated_departures_on_same_side_of_target(self):
        policy, monitor = self.flow_session()
        policy._enter("turn_left_90", 0.)
        reports = []
        for i in range(6):
            self.now = i / 5
            yaw = math.pi / 2 - math.radians(12. if i % 2 else 8.)
            policy.diagnostics.turn(yaw, math.pi / 2, 10.)
            reports.extend(self.reports_at(monitor, self.now))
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
            self.assertEqual(policy.phase, "scan")

    def test_orbit_continues_through_repeated_opponent_goal_observations(self):
        policy, monitor = self.flow_session()
        disk = Disk(.35, 0., (300., 250.), "A", 5)
        rival = Goal("B", .24, 0., .65)
        policy._lock(disk, 0., yaw=0.)
        policy.reversed_orbit = False
        for t, hits in ((.2, (disk,)), (.4, ()), (.6, (disk,))):
            self.assertEqual(self.tick(policy, monitor, t, disks=(disk,), goals={"B": rival},
                                       memberships={"B": hits}), [])
        self.assertEqual(self.tick(policy, monitor, .8, disks=(disk,), goals={"B": rival},
                                   memberships={"B": (disk,)}), [])
        self.assertEqual(policy.phase, "orbit_behind_piece")
        self.tick(policy, monitor, 1., disks=(disk,), goals={"B": rival}, memberships={"B": (disk,)})
        self.assertEqual(policy.phase, "orbit_behind_piece")

    def test_already_scored_is_reported_before_existing_policy_releases_lock(self):
        policy, monitor = self.flow_session()
        disk = Disk(.36, 0., (300., 250.), "A", 5)
        own = Goal("A", .24, 0., .65)
        policy._lock(disk, 0., yaw=0.)
        policy.reversed_orbit = False
        [report] = self.tick(policy, monitor, .2, disks=(disk,), goals={"A": own},
                             memberships={"A": (disk,)})
        self.assertEqual((report.exception_name, report.state), ("TARGET_ALREADY_SCORED", "orbit_behind_piece"))
        self.assertEqual(policy.phase, "scan")

    def test_wrong_score_zone_reports_only_when_alternate_region_repeats(self):
        policy, monitor = self.flow_session()
        policy._lock(Disk(.25, 0., (300., 250.), None, None), 0., yaw=math.pi)
        policy._start_home_push(0.)
        policy.home_near = True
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

    def test_crowded_goal_requires_occupancy_and_sustained_lack_of_progress(self):
        for label, occupancy, distances, entry, flow, expected in (
                ("blocked by pile", (.39, .31, .65), [.32]*5, True, None, True),
                ("wall only", (.04, .66, .67), [.32]*5, True, None, False),
                ("pile still advancing", (.39, .31, .65), [.40,.37,.34,.31,.28], True, None, False),
                ("unconfirmed entry at near wall", (.39, .31, .65), [.32]*5, False, None, True),
                ("unconfirmed entry at far wall", (.39, .31, .65), [.44]*5, False, None, False),
                ("unconfirmed entry without wall", (.60, .05, .63), [None]*5, False, 0., False),
                ("hidden wall and stalled floor", (.60, .05, .63), [None]*5, True, 0., True),
                ("hidden wall and unknown motion", (.60, .05, .63), [None]*5, True, None, False)):
            with self.subTest(label=label), patch.object(orbit_policy, "OrbitVision"):
                policy = flow_policy.Policy({"side": "A", "camera": {}})
                policy._start_home_push(0.)
                source = "push_into_goal" if entry else "push_toward_goal"
                policy._enter(source, 0.)
                policy.goal_entry_seen = entry
                policy.forward_commanded = True
                policy.vision.push_occupancy = dict(zip(("pieces", "wall", "combined"), occupancy))
                policy.diagnostics = SimpleNamespace(floor_velocity_m_s=flow)
                policy._enter = lambda phase, _: setattr(policy, "phase", phase)
                for index, (stamp, end) in enumerate(zip((.8, .95, 1.1, 1.29, 1.3), distances)):
                    policy.stamp = stamp
                    policy.vision.wall_offsets.return_value = {} if end is None else {(0, -1): end}
                    policy._confirm_crowded_home(policy.stamp, flow_policy.HOME, 0.)
                    destination = "reverse_after_push" if entry else "back_off_wall"
                    self.assertEqual(policy.phase, destination if expected and index == 4 else source)
                if expected:
                    self.assertEqual(policy.push_result["reason"], "crowded_goal_blocked")
                    self.assertIs(policy.push_result["entry_confirmed"], entry)

    def test_crowded_end_seam_overrides_far_wall_without_claiming_entry(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy._start_home_push(0.)
        policy._enter("push_toward_goal", 0.)
        policy.forward_commanded = True
        policy.vision.wall_offsets.return_value = {(0, -1): .63}
        policy.vision.crowded_end_range = .31
        policy.vision.push_occupancy = dict(pieces=.27, wall=.32, combined=.59)
        policy.diagnostics = SimpleNamespace(floor_velocity_m_s=None)
        policy._enter = lambda phase, _: setattr(policy, "phase", phase)
        for stamp in (.8, 1., 1.2, 1.29):
            policy.stamp = stamp
            self.assertIsNone(policy._confirm_crowded_home(stamp, flow_policy.HOME, 0.))
        self.assertIsNone(policy._confirm_crowded_home(1.9, flow_policy.HOME, 0.))
        policy.stamp = 1.3
        policy._confirm_crowded_home(1.6, flow_policy.HOME, 0.)
        self.assertEqual(policy.phase, "back_off_wall")
        self.assertFalse(policy.push_result["entry_confirmed"])
        self.assertEqual(policy.push_result["depth_source"], "occluded_wall_seam")

    def test_planned_push_stops_exclude_stationary_time_from_wall_evidence(self):
        for hidden in (False, True):
            self.now = 0.
            with self.subTest(hidden=hidden), self.monitor("flow") as monitor:
                monitor.transition("push_toward_goal", "deliver_home")
                d = FlowDiagnostics(monitor)
                for i in range(2, 29):
                    self.now = i / 10
                    # STOP at t=1.0 and 2.3, followed by three stationary intervals.
                    observing = 11 <= i <= 13 or 24 <= i <= 26
                    d.record_command(self.now - .1, (0 if observing else 100,) * 4)
                    wall = None if hidden and i > 2 else .24
                    d.floor_velocity_m_s = None if observing or i in (14, 27) else 0.
                    if i == 12:
                        d.entered("push_toward_goal", "push_into_goal")
                    d.wall_push(self.now, 0., 0., None, True, wall, (), None, None,
                                push_observing=observing)
                    reports = self.reports_at(monitor, self.now)
                    if i < 28:
                        self.assertFalse(reports)
                [event] = reports
                self.assertEqual(event.code, "WALL_PUSH_BLOCKED")
                method = "near_wall_stationary_floor_flow" if hidden else "stationary_wall_range"
                self.assertEqual(event.evidence["method"], method)
                self.assertEqual(event.evidence["elapsed_s"], 2.)

    def test_planned_push_stops_preserve_original_impact_timestamp(self):
        with self.monitor("flow") as monitor:
            monitor.transition("push_into_goal", "deliver_home")
            d = FlowDiagnostics(monitor)
            image = np.zeros((8, 8), np.uint8)
            vision = SimpleNamespace(motion_image=lambda frame: frame)
            for i in range(10, 42):
                self.now = i / 10
                observing = 11 <= i <= 13 or 24 <= i <= 26 or 37 <= i <= 39
                d.record_command(self.now - .1, (0 if observing else 100,) * 4)
                impact = SimpleNamespace(min_m_s2=-4.) if i == 15 else None
                d.wall_push(self.now, 0., 0., image, True, .23 if impact else None,
                            (0.,), impact, vision, push_observing=observing)
                reports = self.reports_at(monitor, self.now)
                if i < 41:
                    self.assertFalse(reports)
            [event] = reports
            self.assertEqual(event.code, "WALL_PUSH_BLOCKED")
            self.assertEqual(event.evidence["impact_s"], 1.5)
            self.assertEqual(event.evidence["elapsed_s"], 2.)

    def test_ordinary_stop_or_turn_still_clears_wall_evidence(self):
        for observing, rate in ((False, 0.), (True, .3)):
            self.now = 0.
            with self.subTest(observing=observing, rate=rate), self.monitor("flow") as monitor:
                monitor.transition("push_toward_goal", "deliver_home")
                d = FlowDiagnostics(monitor)
                for i in range(1, 30):
                    self.now = i / 10
                    d.record_command(self.now - .1, (0 if i == 12 else 100,) * 4)
                    d.wall_push(self.now, 0., rate if i == 12 else 0., None, True, .24,
                                (), None, None, push_observing=observing and i == 12)
                self.assertFalse(self.reports_at(monitor, self.now))

    def test_ultrasonic_finish_combines_fresh_range_and_occupancy(self):
        for available, distance, share, pieces, moving, expected in (
                (True, None, .51, .40, True, True),
                (True, 170, .51, .25, True, True),
                (True, 171, .51, .25, True, False),
                (True, 170, .50, .25, True, False),
                (True, 170, .65, .401, True, False),
                (True, 153, .614247, .614247, True, False),
                (False, None, .80, .25, True, False),
                (True, None, .80, .25, False, False)):
            with self.subTest(available=available, distance=distance, share=share, pieces=pieces,
                              moving=moving), patch.object(orbit_policy, "OrbitVision"):
                policy = flow_policy.Policy({"side": "A", "camera": {}, "ultrasonic_push_finish": True})
                policy._start_home_push(0.)
                policy.forward_commanded = moving
                policy.vision.push_occupancy = {"combined": share, "pieces": pieces, "wall": share - pieces}
                stop = policy._ultrasonic_home_end(1., {"ultrasonic_available": available,
                                                        "ultrasonic_mm": distance})
                self.assertEqual(stop, flow_policy.STOP if expected else None)
                self.assertEqual(policy.phase, "reverse_after_push" if expected else "push_toward_goal")

    def test_dense_wall_gap_completes_solo_push_only_after_stall(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}, "solo_collection": True})
        policy._start_home_push(0.)
        policy.forward_commanded = True
        policy.vision.crowded_gap_range = .425
        policy.vision.wall_offsets.return_value = {(0, -1): .64}
        policy.vision.end_geometry = {-1: EndGeometry(-1)}
        policy.vision.push_occupancy = dict(pieces=.74, wall=.05, combined=.79)
        policy.diagnostics = SimpleNamespace(floor_velocity_m_s=.06)
        for time in (.7, .9, 1.1, 1.3):
            policy.stamp = time
            self.assertIsNone(policy._confirm_crowded_home(time, flow_policy.HOME, 0.))
        policy.diagnostics.floor_velocity_m_s = 0.
        for time in (1.5, 1.7, 1.9, 1.99):
            policy.stamp = time
            self.assertIsNone(policy._confirm_crowded_home(time, flow_policy.HOME, 0.))
        self.assertFalse(policy.home_confirmation_done)
        policy.stamp = 2.
        policy._confirm_crowded_home(2., flow_policy.HOME, 0.)
        self.assertEqual(policy.phase, "reverse_after_push")
        self.assertEqual(policy.push_result["reason"], "crowded_end_goal_unconfirmed")
        self.assertEqual(policy.push_result["depth_source"], "crowded_wall_gap")

    def test_home_pile_protection_holds_through_goal_occlusion_before_reversing(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy._start_home_push(0.)
        home = flow_policy.HOME
        policy.current_yaw = home
        policy.goals = {"A": Goal("A", .04, -.25)}
        policy.in_goals = {"A": (Disk(.31, -.04, (320., 270.), "A", 3),
                                 Disk(.29, -.10, (410., 280.), "A", 5))}
        policy.vision.wall_offsets.return_value = {(0, -1): .45}
        policy.vision.push_occupancy = {"pieces": .15, "combined": .20}
        self.assertEqual(policy._protect_home_pile(1., home, True), flow_policy.STOP)
        self.assertEqual(policy.phase, "push_toward_goal")
        self.assertEqual(policy._protect_home_pile(1.1, home, False), flow_policy.STOP)
        policy.goals, policy.in_goals = {}, {}
        policy.vision.wall_offsets.return_value = {(0, -1): .36}
        policy.vision.push_occupancy = {"pieces": .45, "combined": .72}
        yaw = home - .08
        self.assertEqual(policy._protect_home_pile(1.2, yaw, True), flow_policy.STOP)
        self.assertEqual(policy.phase, "reverse_after_push")
        self.assertEqual(policy.protected_retreat_heading, yaw)
        self.assertEqual(policy.push_result["reason"], "protect_scored_pile")

    def test_home_pile_protection_allows_an_aligned_open_entry(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy._start_home_push(0.)
        policy.goals, policy.in_goals = {"A": Goal("A", .10, 0.)}, {}
        policy.vision.wall_offsets.return_value = {(0, -1): .43}
        policy.vision.push_occupancy = {"pieces": .10, "combined": .20}
        self.assertIsNone(policy._protect_home_pile(1., flow_policy.HOME, True))

    def test_push_end_needs_visual_depth_even_with_impact(self):
        home = flow_policy.HOME
        pulse = orbit_policy.BrakingPulse(-2.5, -2.5, -3.)
        for label, depth, impact, entry, expected in (
                ("visual alone", .25, None, True, True),
                ("assisted", .28, pulse, True, True),
                ("distance too large for visual alone", .28, None, True, False),
                ("impact away from end", .45, pulse, True, False),
                ("impact without an entry", .25, pulse, False, False),
                ("impact without a visual range", None, pulse, True, False),
                ("rear of fitted goal", .25, None, True, True),
                ("contradictory zone", .25, pulse, True, False)):
            with self.subTest(label=label), patch.object(orbit_policy, "OrbitVision"):
                policy = flow_policy.Policy({"side": "A", "camera": {}})
                policy._lock(Disk(.25, 0., (300., 250.), "A", 5), 0., yaw=home)
                policy._start_home_push(0.)
                policy._enter("push_into_goal", 0.)
                policy.home_near = True
                policy.goal_entry_seen = entry
                policy.goals = {}
                policy.vision.home_finish_paint = False
                policy.vision.wall_offsets.return_value = {} if depth is None else {(0, -1): depth}
                if label == "rear of fitted goal":
                    policy.vision.end_geometry = {-1: EndGeometry(-1, depth, 0., True)}
                    policy.vision.wall_offsets.return_value = {}
                if label == "contradictory zone":
                    policy.vision.goal_contradiction = {"observed_region": "start_strip"}
                policy.forward_commanded = True
                policy.stamp = .8
                policy._push_home(.8, home, 0., impact)
                policy._push_home(.99, home, 0.)
                self.assertIsNone(policy.push_result)
                policy.stamp = 1.
                policy._push_home(1., home, 0.)
                self.assertEqual(policy.phase, "reverse_after_push" if expected else "push_into_goal")
                if expected:
                    self.assertEqual(policy.push_result["reason"], "visual_end_reached")
                    self.assertEqual("impact_min_m_s2" in policy.push_result, impact is not None)
                    depth_source = "goal_geometry" if label == "rear of fitted goal" else "wall_seam"
                    self.assertEqual(policy.push_result["depth_source"], depth_source)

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
        self.assertEqual(policy.phase, "push_into_goal")
        policy.vision.wall_offsets.return_value = {(0, -1): .50}
        self.assertEqual(self.tick(policy, monitor, .7, disks=(disk,), goals={"A": goal}, yaw=home), [])
        self.assertEqual(policy.phase, "push_into_goal")
        policy.vision.wall_offsets.return_value = {(0, -1): .25}
        self.assertEqual(self.tick(policy, monitor, .9, disks=(disk,), goals={"A": goal}, yaw=home), [])
        self.assertEqual(policy.phase, "push_into_goal")
        self.assertEqual(self.tick(policy, monitor, 1.1, disks=(disk,), goals={"A": goal}, yaw=home), [])
        self.assertEqual(policy.push_result["reason"], "visual_end_reached")
        self.assertEqual(policy.phase, "reverse_after_push")
        self.assertEqual(self.tick(policy, monitor, 1.3, goals={"A": goal}, yaw=home), [])
        self.assertEqual(self.tick(policy, monitor, 1.5, disks=(disk,), goals={"A": goal}, yaw=home), [])
        [report] = self.tick(policy, monitor, 1.7, disks=(disk,), goals={"A": goal}, yaw=home)
        self.assertEqual(report.exception_name, "PUSH_COMPLETION_CONFLICT")
        [report] = self.tick(policy, monitor, 2.5, yaw=home)
        self.assertEqual(report.exception_name, "RETREAT_CLEARANCE_TIMEOUT")
        self.assertEqual(report.evidence["clearance"], "unconfirmed")


if __name__ == "__main__":
    unittest.main()
