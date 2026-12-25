"""Fault injection through the flow strategy's normal act and exception queue."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM / "runtime"), str(SIM.parent / "scripts")]

from duelbot.modeling.observations import Disk, Goal
from duelbot.planning import flow_policy, orbit_policy
from duelbot.planning.recovery import PRIORITY


class FlowRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        with patch.object(orbit_policy, "OrbitVision"):
            self.policy = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 77})
        policy = self.policy
        policy.reset_id, policy.stamp = 0, None
        policy.still_reference, policy.last_motion = None, False
        policy._stalled = lambda *_: False
        self.monitor = self.enterContext(policy.start_exception_monitor(lambda: self.now, handle_exceptions=True))
        self.target = Disk(.37, 0., (300., 240.), "A", 5)
        self.home = Goal("A", .52, 0., .76)
        self.image = np.zeros((8, 8, 3), dtype=np.uint8)
        policy.vision.floor_advance.return_value = None

    def phase(self, phase):
        p = self.policy
        p._start_search(0., 0.)
        p._set_approach_target(self.target, 0., 0.)
        if phase == "push_toward_goal":
            p._start_home_push(0.)
            p.home_near = True
        elif phase.startswith("orbit"):
            p._lock(self.target, 0., yaw=0.)
            p.reversed_orbit = False
        else:
            p._enter(phase, 0.)

    def tick(self, now, *, yaw=0., rate=0., disks=(), goals=None, signals=(), wall=.60, accel=(),
             image_time=None, memberships=None):
        self.now = now
        for name, evidence in signals:
            self.monitor.signal(name, **evidence)
        self.policy.vision.inspect.return_value = (disks, goals or {}, memberships or {}, (), wall)
        action = self.policy.act(dict(
            time_s=now, image_time_s=now if image_time is None else image_time, rgb=self.image, reset_id=0,
            yaw_from_start_rad=yaw, gyro_z_rad_s=rate, accel_x_m_s2=accel))
        _, logs = self.policy.drain_exception_tick()
        return action, logs

    def test_opening_holds_start_heading_for_three_seconds_at_any_speed(self):
        self.policy.travel_seconds = lambda *_: .01
        for yaw in (.12, -.12):
            self.phase("drive_from_start")
            for now in (.1, .2, 2.99):
                self.policy.stamp = now
                action, _ = self.tick(now, yaw=yaw)
                self.assertEqual(self.policy.phase, "drive_from_start")
                fl, fr, rl, rr = action["motor_pwm"]
                self.assertGreater((fl + rl - fr - rr) * yaw, 0.)
                self.assertLess(self.policy.opening_integral * yaw, 0.)
            self.policy.stamp = 3.
            self.tick(3., yaw=yaw)
            self.assertEqual(self.policy.phase, "turn_left_90")

    def test_vehicle_escape_missing_evidence_keeps_direction_and_deadline(self):
        self.phase("push_toward_goal")
        self.policy.recovery.enabled |= {"VEHICLE_DEADLOCK"}
        report = ("VEHICLE_DEADLOCK", {"opponent_box_xywh": [10, 110, 280, 30]})
        action, _ = self.tick(2., signals=[report])
        self.assertLess(sum(action["motor_pwm"]), 0)
        left = lambda pwm: -pwm[0] + pwm[1] + pwm[2] - pwm[3]
        first, _ = self.tick(2.4)
        second, _ = self.tick(3.2)
        self.assertGreater(left(first["motor_pwm"]) * left(second["motor_pwm"]), 0)
        self.assertEqual(self.policy.push_started_at, 0.)
        self.tick(3.9)
        self.assertEqual(self.policy.recovery.active.phase, "recheck_goal_entry")
        _, logs = self.tick(5.3)
        self.assertEqual(self.policy.phase, "scan")
        self.assertTrue(any(row.get("reason") == "lane_or_payload_unconfirmed" for row in logs))

    def test_side_block_unloads_against_the_requested_lateral_motion(self):
        self.phase("orbit_behind_piece")
        self.policy.recovery.enabled |= {"DRIVE_BLOCKED_UNKNOWN"}
        report = ("DRIVE_BLOCKED_UNKNOWN", {"forward_pwm": 0., "lateral_pwm": 110., "turn_pwm": 0.})
        action, logs = self.tick(2., signals=[report])
        fl, fr, rl, rr = action["motor_pwm"]
        self.assertLess(-fl + fr + rl - rr, 0)
        self.assertEqual(sum(action["motor_pwm"]), 0)
        self.assertTrue(any(r["disposition"] == "handled" for r in logs))
        self.assertFalse(self.policy.recovery.escape_straddled)

    def assert_stalled_action_retried(self, source):
        p = self.policy
        deadline = p.stall_retry_deadline()
        lock = p.lock
        action, logs = self.tick(1., signals=[("ACTION_STALLED", {})])
        self.assertTrue(all(pwm < 0 for pwm in action["motor_pwm"]), logs)
        self.assertTrue(p.stall_full_power(1.))
        self.assertEqual(logs[0]["reason"], "reverse_then_retry")
        action, _ = self.tick(1.49)
        self.assertTrue(all(pwm < 0 for pwm in action["motor_pwm"]))
        action, logs = self.tick(1.50)
        self.assertEqual(action, flow_policy.STOP)
        self.assertIsNone(p.recovery.active)
        self.assertEqual(p.phase, source)
        self.assertIs(p.lock, lock)
        self.assertEqual(p.stall_retry_deadline(), deadline)
        self.assertTrue(p.stall_full_power(1.75))
        self.assertFalse(p.stall_full_power(2.))
        self.assertEqual(logs[-1]["reason"], "original_action_resumed")

    def test_custom_timing_updates_motion_and_watchdog_together(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}, "opening": {
                "timing_leave_home": 2.2, "timing_leave_home_timeout": 5.,
                "timing_orbit_timeout": 6., "timing_push_timeout": 19.,
                "timing_scan_dwell": .8, "timing_stall_backoff": .7,
            }})
        policy._start_search(0., 0., leaving_home=True)
        with patch.object(policy, "_drive", return_value={"motor_pwm": (1, 1, 1, 1)}):
            self.assertGreater(sum(policy._leave_home(0., 0., 0.)["motor_pwm"]), 0)
            self.assertGreater(sum(policy._leave_home(2.19, 0., 0.)["motor_pwm"]), 0)
        self.assertEqual(policy._leave_home(2.2, 0., 0.), flow_policy.STOP)
        self.assertEqual(policy.phase, "scan")
        scan = policy._search_scan(0.)
        self.assertTrue(scan.stopped(3., 0., 0.))
        self.assertFalse(scan.ready(3.7))
        self.assertTrue(scan.ready(3.8))
        monitor = self.enterContext(policy.start_exception_monitor(lambda: self.now, handle_exceptions=True))
        self.assertEqual(monitor.profile["states"]["leave_goal_area"][0], 5.)
        self.assertEqual(monitor.profile["actions"]["orbit_piece"][0], 6.)
        self.assertEqual(monitor.profile["states"]["push_toward_goal"][0], 19.)
        self.assertEqual(policy.recovery.cfg["stall_backoff_s"], .7)

    def test_stalled_push_retries_in_place(self):
        self.phase("push_toward_goal")
        self.policy._enter("push_into_goal", 0.)
        self.assert_stalled_action_retried("push_into_goal")

    def test_solo_push_without_entry_or_wall_geometry_keeps_pushing(self):
        p = self.policy
        p.solo_collection = True
        self.phase("push_toward_goal")
        p.vision.wall_offsets.return_value = {}
        with patch.object(p, "_home_excluded", return_value=()):
            for stamp in (.4, .8, 1.31, 5.8, 11.8, 12., 12.31):
                action, _ = self.tick(stamp, yaw=flow_policy.HOME, disks=(self.target,))
                if stamp == 12.:
                    self.assertEqual(action, flow_policy.STOP)
                    self.assertTrue(p.push_view.observing)
                    continue
                self.assertGreater(sum(action["motor_pwm"]), 0)
        self.assertIsNone(p.home_wall_look_since)
        self.assertFalse(p.home_confirmation_done)
        self.assertEqual(p.phase, "push_toward_goal")

    def test_opening_keeps_current_piece_and_enters_orbit(self):
        self.phase("approach_target")
        p = self.policy
        p.solo_collection = p.opening_collection = True
        p.goals = p.in_goals = {}
        p.disks = (self.target,)
        p.stamp = p.last_seen = .2
        with (patch.object(p, "_reassociate", return_value=self.target),
              patch.object(p, "_home_excluded", return_value=()),
              patch.object(p, "_candidate") as candidate):
            p._approach(.2, 0., 0., fresh=True)
            candidate.assert_not_called()
        self.assertIs(p.lock, self.target)
        self.assertEqual(p.phase, "orbit_behind_piece")
        p._start_home_push(.4)
        self.assertFalse(p.opening_collection)
        self.assertEqual(p.phase, "push_toward_goal")

    def test_solo_approach_slows_as_the_piece_gets_closer(self):
        self.phase("approach_target")
        p = self.policy
        p.solo_collection = p.opening_collection = True
        speeds = []
        with patch.object(p, "_drive", return_value=flow_policy.STOP) as drive:
            for distance in (.90, .60, .45):
                p.lock = Disk(distance, 0., (300., 240.), "A", 5)
                p.stamp = p.last_seen = .2
                p._approach(.2, 0., 0.)
                speeds.append(drive.call_args.args[0])
        self.assertEqual(speeds[0], .18)
        self.assertGreater(speeds[0], speeds[1])
        self.assertGreater(speeds[1], speeds[2])
        self.assertGreater(speeds[2], 0.)

    def test_solo_push_confirms_once_at_fifty_cm_then_keeps_pushing(self):
        p = self.policy
        p.solo_collection = True
        self.phase("push_toward_goal")
        p.vision.wall_offsets.return_value = {(0, -1): .55, (1, 1): .38}
        p.vision.home_finish_paint = False
        p.vision.end_geometry = {-1: SimpleNamespace(goal_seen=False)}
        with patch.object(p, "_home_excluded", return_value=()):
            command, _ = self.tick(.7, yaw=flow_policy.HOME, goals={"A": self.home})
            self.assertGreater(sum(command["motor_pwm"]), 0)
            self.assertFalse(p.goal_entry_seen)
            p.vision.wall_offsets.return_value[(0, -1)] = .50
            for stamp in (1., 1.4):
                command, _ = self.tick(stamp, yaw=flow_policy.HOME)
                self.assertEqual(command, flow_policy.STOP)
            for stamp in (1.51, 1.8, 2.1, 2.31):
                command, _ = self.tick(stamp, yaw=flow_policy.HOME)
                if stamp == 1.51:
                    self.assertTrue(p.home_confirmation_done)
                    self.assertTrue(p.push_view.observing)
                    self.assertEqual(command, flow_policy.STOP)
                    continue
                self.assertGreater(sum(command["motor_pwm"]), 0)
        self.assertTrue(p.home_confirmation_done)
        self.assertFalse(p.goal_entry_seen)
        self.assertIsNone(p.home_wall_look_since)

    def test_solo_push_back_stops_on_confirmed_visual_depth_without_entry(self):
        p = self.policy
        p.solo_collection = True
        self.phase("push_toward_goal")
        p.vision.wall_offsets.return_value = {(0, -1): .24}
        p.vision.home_finish_paint = True
        p.vision.end_geometry = {-1: SimpleNamespace(goal_seen=False)}
        with patch.object(p, "_home_excluded", return_value=()):
            action, _ = self.tick(.7, yaw=flow_policy.HOME, disks=(self.target,))
            self.assertEqual(action, flow_policy.STOP)
            action, _ = self.tick(1.21, yaw=flow_policy.HOME, disks=(self.target,))
            self.assertEqual(action, flow_policy.STOP)
            action, _ = self.tick(1.4, yaw=flow_policy.HOME, disks=(self.target,))
        self.assertLess(sum(action["motor_pwm"]), 0)
        self.assertEqual(p.phase, "reverse_after_push")
        self.assertEqual(p.push_result["reason"], "visual_end_reached")
        self.assertFalse(p.goal_entry_seen)

    def test_solo_push_back_finishes_at_measured_wall_without_goal(self):
        p = self.policy
        p.solo_collection = True
        self.phase("push_toward_goal")
        p.vision.wall_offsets.return_value = {(0, -1): .24}
        p.vision.home_finish_paint = False
        p.vision.end_geometry = {-1: SimpleNamespace(goal_seen=False)}
        with patch.object(p, "_home_excluded", return_value=()):
            for stamp in (.7, 1.21, 1.4):
                action, _ = self.tick(stamp, yaw=flow_policy.HOME, disks=(self.target,))
        self.assertLess(sum(action["motor_pwm"]), 0)
        self.assertEqual(p.phase, "reverse_after_push")
        self.assertEqual(p.push_result["reason"], "wall_end_goal_unconfirmed")
        self.assertFalse(p.goal_entry_seen)

    def test_solo_push_does_not_abort_when_the_goal_or_payload_disappears(self):
        p = self.policy
        p.solo_collection = True
        self.phase("push_toward_goal")
        p.home_near = False
        p.vision.wall_offsets.return_value = {(0, -1): .46}
        p.vision.home_finish_paint = False
        p.vision.end_geometry = {-1: SimpleNamespace(goal_seen=False)}
        entrance = {"A": Goal("A", .25, 0., .46)}
        with patch.object(p, "_home_excluded", return_value=()):
            self.tick(.8, yaw=flow_policy.HOME, goals=entrance)
            action, _ = self.tick(1.31, yaw=flow_policy.HOME, goals=entrance)
            self.assertEqual(p.phase, "push_into_goal")
            self.assertGreater(sum(action["motor_pwm"]), 0)
            for stamp in (1.5, 1.8, 2.1, 2.31):
                action, _ = self.tick(stamp, yaw=flow_policy.HOME)
                self.assertIn(p.phase, p.HOME_PUSH_PHASES)
                if stamp == 1.5:
                    self.assertTrue(p.push_view.observing)
                    self.assertEqual(action, flow_policy.STOP)
                else:
                    self.assertGreater(sum(action["motor_pwm"]), 0)

    def test_low_orbit_yaw_drives_one_second_then_turns_in_place_before_push(self):
        self.phase("orbit_behind_piece")
        p = self.policy
        for i in range(20):
            self.tick(i / 10., yaw=math.radians(.8*i), disks=(self.target,))
            self.assertEqual(p.phase, "orbit_behind_piece")
        for t in (2., 2.1, 2.5, 2.99):
            action, _ = self.tick(t, yaw=math.radians(16.), disks=(self.target,) if t == 2. else ())
            self.assertEqual(p.phase, "drive_before_turn")
            self.assertTrue(all(x > 0 for x in action["motor_pwm"]))
        self.assertAlmostEqual(p.fallback_span_deg, 16.)
        action, _ = self.tick(3., yaw=math.radians(16.))
        self.assertEqual(p.phase, "turn_to_goal_180")
        self.assertEqual(sum(action["motor_pwm"]), 0)
        self.assertTrue(any(action["motor_pwm"]))
        self.tick(3.9, yaw=math.radians(-179.), rate=-.6)
        self.assertEqual(p.phase, "turn_to_goal_180")
        self.tick(4., yaw=math.radians(-176.))
        self.assertEqual(p.phase, "push_toward_goal")
        self.assertEqual(p.push_started_at, 4.)
        action, _ = self.tick(4.1, yaw=math.pi)
        self.assertGreater(sum(action["motor_pwm"]), 0)

    def test_orbit_yaw_span_wraps_and_uses_extrema_instead_of_endpoint_change(self):
        window = flow_policy.OrbitYawWindow()
        for t, yaw in ((0.,179.), (.4,-179.), (1.,159.), (2.,179.)):
            window.add(t, math.radians(yaw))
        self.assertAlmostEqual(math.degrees(window.span), 22.)
        self.assertFalse(window.triggered)
        window.add(3., math.radians(179.))
        self.assertAlmostEqual(math.degrees(window.span), 20.)
        self.assertFalse(window.triggered)
        window.add(3.1, math.radians(-179.))
        self.assertFalse(window.triggered)
        window.add(3.5, math.radians(-179.))
        self.assertTrue(window.triggered)

    def test_orbit_stop_restarts_yaw_window(self):
        self.phase("orbit_behind_piece")
        for i in range(16):
            self.tick(i / 10., yaw=math.radians(.8*i), disks=(self.target,))
        self.policy._remember_command(flow_policy.STOP)
        for i in range(16, 36):
            self.tick(i / 10., yaw=math.radians(.8*i), disks=(self.target,))
            self.assertEqual(self.policy.phase, "orbit_behind_piece")
        self.tick(3.6, yaw=math.radians(28.8), disks=(self.target,))
        self.assertEqual(self.policy.phase, "drive_before_turn")

    def test_orbit_uses_headings_between_control_frames(self):
        self.phase("orbit_behind_piece")
        for i in range(20):
            self.tick(i / 10., yaw=math.radians(.8*i), disks=(self.target,))
        self.now = 2.
        self.policy.act(dict(time_s=2., image_time_s=2., rgb=self.image, reset_id=0,
                             yaw_from_start_rad=math.radians(16.), gyro_z_rad_s=0.,
                             yaw_samples=[(1.93, math.radians(21.)), (1.99, 0.)]))
        self.assertEqual(self.policy.phase, "orbit_behind_piece")
        self.assertAlmostEqual(math.degrees(self.policy.orbit_yaw.span), 21.)

    def test_generic_stall_retry_still_preempts_low_yaw(self):
        self.phase("orbit_behind_piece")
        p = self.policy
        for i in range(8):
            self.tick(i / 10., disks=(self.target,))
        action, _ = self.tick(.8, disks=(self.target,))
        self.assertEqual(p.recovery.active.phase, "reverse_to_retry")
        self.assertTrue(all(x < 0 for x in action["motor_pwm"]))
        self.assertFalse(p.orbit_yaw.samples)
        for i in range(9, 34):
            self.tick(i / 10., disks=(self.target,))
            self.assertEqual(p.phase, "orbit_behind_piece")
        self.tick(3.4, disks=(self.target,))
        self.assertEqual(p.phase, "drive_before_turn")

    def test_fallback_turn_timeout_never_pushes_at_wrong_heading(self):
        self.phase("orbit_behind_piece")
        for i in range(21):
            self.tick(i / 10., yaw=math.radians(.8*i), disks=(self.target,))
        self.tick(3., yaw=math.radians(16.))
        self.assertEqual(self.policy.phase, "turn_to_goal_180")
        action, _ = self.tick(8., yaw=math.radians(80.))
        self.assertEqual(self.policy.phase, "scan")
        self.assertEqual(action, flow_policy.STOP)

    def test_stalled_orbit_retries_in_place(self):
        self.phase("orbit_behind_piece")
        self.assert_stalled_action_retried("orbit_behind_piece")

    def test_orbit_leaves_on_seven_second_deadline_with_a_visible_target(self):
        self.phase("orbit_behind_piece")
        self.policy.last_seen = 6.9
        self.tick(6.9, disks=(self.target,))
        self.assertEqual(self.policy.phase, "orbit_behind_piece")
        self.policy.last_seen = 7.
        action, logs = self.tick(7., disks=(self.target,))
        self.assertEqual(action, flow_policy.STOP)
        self.assertEqual(self.policy.phase, "scan")
        self.assertTrue(any(row["name"] == "ORBIT_TIMEOUT" for row in logs))

    def test_vehicle_escape_switches_only_once_with_stationary_floor(self):
        self.phase("push_toward_goal")
        self.policy.recovery.enabled |= {"VEHICLE_DEADLOCK"}
        self.policy.vision.floor_motion.return_value = (0., 0., 0.)
        self.tick(2., signals=[("VEHICLE_DEADLOCK", {"opponent_box_xywh": [10, 110, 280, 30]})])
        directions = []
        for t in (2.4, 2.6, 2.8, 3., 3.2, 3.4, 3.6, 3.8):
            self.policy.lock_floor_frame = (t, t, 0., None)
            self.tick(t)
            directions.append(self.policy.recovery.escape_direction)
        self.assertEqual(directions, [-1, -1, -1, -1, 1, 1, 1, 1])

    def test_lateral_motion_alone_cannot_release_vehicle_deadlock(self):
        self.phase("push_toward_goal")
        self.policy.recovery.enabled |= {"VEHICLE_DEADLOCK"}
        self.policy.vision.floor_motion.return_value = (0., 0., 0.)
        self.tick(2., signals=[("VEHICLE_DEADLOCK", {"opponent_box_xywh": [10, 110, 280, 30]})])
        self.policy.escape_rgb = self.image
        with (patch("duelbot.planning.recovery.lateral_background", return_value="moving"),
              patch("duelbot.planning.recovery.blade_clear_of_heading", return_value=False)):
            for t in (2.4, 2.6, 2.8):
                self.policy.lock_floor_frame = (t, t, 0., None)
                action, logs = self.tick(t)
        self.assertFalse(logs)
        self.assertLess(sum(action["motor_pwm"]), 0)
        self.assertEqual(self.policy.phase, "push_toward_goal")
        self.assertIsNotNone(self.policy.recovery.active)

    def test_clear_lane_restarts_push_alignment_without_resetting_delivery_clock(self):
        self.phase("push_toward_goal")
        self.policy.recovery.enabled |= {"VEHICLE_DEADLOCK"}
        self.policy.vision.floor_motion.return_value = (0., 0., 0.)
        self.tick(2., signals=[("VEHICLE_DEADLOCK", {"opponent_box_xywh": [10, 110, 280, 30]})])
        self.policy.escape_rgb = self.image
        with (patch("duelbot.planning.recovery.lateral_background", return_value="moving"),
              patch("duelbot.planning.recovery.blade_clear_of_heading", return_value=True)):
            for t in (2.4, 2.6, 2.8):
                self.policy.lock_floor_frame = (t, t, 0., None)
                self.tick(t)
        self.assertEqual(self.policy.recovery.active.phase, "recheck_goal_entry")
        self.tick(3., yaw=math.pi, disks=(self.target,))
        _, logs = self.tick(3.2, yaw=math.pi, disks=(self.target,))
        self.assertTrue(any(row.get("reason") == "payload_reacquired_resume_push" for row in logs))
        self.assertEqual(self.policy.phase, "push_toward_goal")
        self.assertEqual(self.policy.push_started_at, 0.)
        self.assertIsNone(self.policy.recovery.active)

    def test_unclassified_block_with_visible_chassis_requires_clearance(self):
        self.phase("push_toward_goal")
        self.policy.recovery.enabled |= {"DRIVE_BLOCKED_UNKNOWN"}
        self.policy.escape_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch("duelbot.planning.recovery.close_vehicle_mask", return_value=np.ones((240, 320))) as mask:
            _, logs = self.tick(2., signals=[("DRIVE_BLOCKED_UNKNOWN", {"forward_pwm": 100.})])
        mask.assert_called_once()
        self.assertTrue(self.policy.recovery.active.requires_vehicle_clearance)
        self.assertEqual(logs[0]["reason"], "close_vehicle_unload_then_diagonal")
        action, _ = self.tick(2.5)
        self.assertLess(sum(action["motor_pwm"]), 0)
        self.tick(3.9)
        self.assertEqual(self.policy.recovery.active.phase, "recheck_goal_entry")
        self.tick(4., yaw=math.pi)
        _, logs = self.tick(4.2, yaw=math.pi)
        self.assertEqual(self.policy.phase, "scan")
        self.assertTrue(any(row.get("reason") == "no_payload_search_here" for row in logs))

    def test_all_named_failures_choose_their_recovery_phase(self):
        self.policy.recovery.enabled = frozenset(PRIORITY)
        cases = (
            ("drive_from_start", "OPENING_ADVANCE_UNCONFIRMED", "scan"),
            ("turn_left_90", "TURN_TIMEOUT", "correct_heading"),
            ("turn_left_90", "TURN_OSCILLATION", "correct_heading"),
            ("scan", "SEARCH_TIMEOUT", "shift_search_view"),
            ("approach_target", "TARGET_LOST", "scan"),
            ("approach_target", "TARGET_RELOCK_LOOP", "shift_search_view"),
            ("approach_target", "APPROACH_TIMEOUT", "shift_search_view"),
            ("orbit_behind_piece", "ORBIT_TIMEOUT", "scan"),
            ("push_toward_goal", "SCORE_ZONE_SEARCH_TIMEOUT", "reacquire_goal"),
            ("push_toward_goal", "SCORE_ZONE_CONFLICT", "reacquire_goal"),
            ("push_toward_goal", "MOTION_NO_PROGRESS", "escape_blockage"),
            ("push_toward_goal", "PUSH_TIMEOUT", "retry_goal_push"),
            ("push_toward_goal", "PUSH_COMPLETION_CONFLICT", "retry_goal_push"),
            ("reverse_after_push", "RETREAT_CLEARANCE_TIMEOUT", "clear_turn_space"),
            ("orbit_behind_piece", "TARGET_ALREADY_SCORED", "scan"),
        )
        for phase, name, destination in cases:
            with self.subTest(name=name):
                self.now = 0.
                p = self.policy
                p.recovery.reset(p, 0.)
                p.drain_exception_tick()
                self.phase(phase)
                action, logs = self.tick(.2, disks=(self.target,), yaw=math.radians(75),
                                         signals=((name, {}),))
                selected = [e for e in logs if e["disposition"] == "handled"]
                self.assertEqual(len(selected), 1, logs)
                self.assertEqual(selected[0]["name"], name)
                self.assertEqual(selected[0]["state_after"], destination)
                self.assertEqual(p.phase, destination)
                self.assertEqual(len(action["motor_pwm"]), 4)

    def test_loaded_pile_recovery_orbits_in_opponent_goal(self):
        policy = self.policy
        policy.recovery.enabled |= {"APPROACH_TIMEOUT"}
        self.phase("approach_target")
        policy.vision._piece_center.return_value = (.40, 0.)
        action, logs = self.tick(.2, disks=(self.target,), memberships={"B": (self.target,)},
                                 signals=(("APPROACH_TIMEOUT", {"pile_moves_with_vehicle": True}),))
        self.assertEqual(action, flow_policy.STOP)
        self.assertEqual(policy.phase, "orbit_behind_piece")
        self.assertIs(policy.lock, self.target)

    def test_motion_escape_uses_floor_evidence_before_reporting_verified(self):
        self.policy.recovery.enabled = frozenset(PRIORITY)
        self.phase("push_toward_goal")
        self.tick(.2, signals=(("MOTION_NO_PROGRESS", {"commanded_pwm": [100]*4}),))
        self.policy.vision.floor_advance.return_value = -.03
        action, _ = self.tick(.4)
        self.assertTrue(all(value < 0 for value in action["motor_pwm"]))
        self.tick(.6)
        self.tick(.8)
        _, logs = self.tick(1.)
        [result] = [entry for entry in logs if entry["event"] == "result"]
        self.assertEqual((result["state"], result["outcome"]), ("scan", "verified"))
        self.assertGreaterEqual(result["verified_progress_m"], .045)

    def test_entry_retry_does_not_restart_journey_and_can_reacquire(self):
        self.policy.recovery.enabled = frozenset(PRIORITY)
        self.phase("push_toward_goal")
        _, log = self.tick(16.5, signals=(("SCORE_ZONE_SEARCH_TIMEOUT", {}),))
        handled = next(e for e in log if e.get("disposition") == "handled")
        # Deep-push timer normally wins over an entry timeout at 16.5 s.
        self.assertEqual(handled["deadline_s"], 18.)
        self.assertEqual(self.policy.recovery.active.end, 18.)
        _, logs = self.tick(18.)
        result = next(e for e in logs if e["event"] == "result")
        self.assertEqual((result["outcome"], result["reason"]), ("abandoned", "original_deadline_expired"))

    def test_score_zone_retry_reacquires_visible_entry_through_camera(self):
        self.policy.recovery.enabled = frozenset(PRIORITY)
        self.phase("push_toward_goal")
        _, logs = self.tick(.2, signals=(("SCORE_ZONE_CONFLICT", {}),))
        self.assertEqual(logs[0]["state_after"], "reacquire_goal")
        self.policy.vision.goal_contradiction = {"observed_region": "start_strip"}
        self.assertEqual(self.tick(.4, goals={"A": self.home})[1], [])
        self.policy.vision.goal_contradiction = None
        _, logs = self.tick(.6, goals={"A": self.home})
        [result] = logs
        self.assertEqual((result["state"], result["outcome"], result["reason"]),
                         ("push_toward_goal", "verified", "entry_reacquired"))

    def test_unverified_clearance_leaves_home_before_locking_again(self):
        self.phase("reverse_after_push")
        heading = math.pi
        self.tick(.2, yaw=heading,
                  signals=(("RETREAT_CLEARANCE_TIMEOUT", {"clearance": "unconfirmed"}),))
        self.assertEqual(self.policy.phase, "clear_turn_space")
        _, logs = self.tick(1.45, yaw=heading, disks=(self.target,))
        [result] = logs
        self.assertEqual(result["outcome"], "unverified")
        self.assertEqual(self.policy.phase, "leave_goal_area")
        self.tick(1.55, yaw=heading, disks=(self.target,))
        self.assertEqual(self.policy.phase, "leave_goal_area")
        self.assertIsNone(self.policy.lock)

    def test_clearance_report_at_expired_deadline_still_leaves_home(self):
        self.phase("reverse_after_push")
        with patch.object(self.policy.recovery, "_deadline", return_value=.2):
            _, logs = self.tick(.2, yaw=math.pi,
                                signals=(("RETREAT_CLEARANCE_TIMEOUT", {"clearance": "unconfirmed"}),))
        self.assertEqual(logs[0]["reason"], "original_deadline_expired")
        self.assertEqual(self.policy.phase, "leave_goal_area")

    def test_leave_home_turns_and_advances_before_locking(self):
        p = self.policy
        p._start_search(0., math.pi, leaving_home=True)
        with patch.object(p, "_candidate", return_value=self.target) as candidate:
            turn, _ = self.tick(.1, yaw=math.pi, disks=(self.target,))
            self.assertEqual(sum(turn["motor_pwm"]), 0)
            advance, _ = self.tick(1.5, yaw=0., disks=(self.target,))
            self.assertTrue(all(pwm > 0 for pwm in advance["motor_pwm"]))
            self.tick(2.9, yaw=0., disks=(self.target,))
            self.assertEqual(p.phase, "leave_goal_area")
            self.assertIsNone(p.lock)
            self.tick(3.0, yaw=0., disks=(self.target,))
            self.assertEqual(p.phase, "scan")
            candidate.assert_not_called()
            self.tick(3.1, yaw=0., disks=(self.target,))
            self.assertIs(p.lock, self.target)

    def test_active_clearance_retry_at_expired_deadline_still_leaves_home(self):
        self.phase("reverse_after_push")
        with patch.object(self.policy.recovery, "_deadline", return_value=.3):
            self.tick(.2, yaw=math.pi,
                      signals=(("RETREAT_CLEARANCE_TIMEOUT", {"clearance": "unconfirmed"}),))
        self.assertEqual(self.policy.phase, "clear_turn_space")
        _, logs = self.tick(.35, yaw=math.pi, disks=(self.target,))
        self.assertEqual(logs[0]["reason"], "original_deadline_expired")
        self.assertEqual(self.policy.phase, "leave_goal_area")

    def test_default_allows_wall_retreat_clearance_and_relock_repositioning(self):
        self.assertEqual(self.policy.recovery.enabled,
                         {"WALL_PUSH_BLOCKED", "RETREAT_CLEARANCE_TIMEOUT", "TARGET_RELOCK_LOOP", "ACTION_STALLED"})
        self.phase("approach_target")
        _, logs = self.tick(.2, disks=(self.target,), signals=(
            ("MOTION_NO_PROGRESS", {}), ("TARGET_RELOCK_LOOP", {})))
        self.assertEqual([(e["name"], e["disposition"]) for e in logs],
                         [("MOTION_NO_PROGRESS", "report_only"), ("TARGET_RELOCK_LOOP", "handled")])
        self.assertEqual(self.policy.phase, "shift_search_view")

    def test_solo_relock_exits_scan_on_first_fresh_off_center_detection(self):
        p = self.policy
        p.solo_collection = True
        self.phase("approach_target")
        p.search_direction = 1
        p._begin_relock_search(1., 0., rate=-.2)
        self.assertEqual(p.search_direction, -1)
        wide = Disk(1.4, -.45, (512., 170.), None, None)
        with patch.object(p, "_home_excluded", return_value=()):
            p.disks = (wide,)
            p._seek_target(1.1, 0., -.2, fresh=False)
            self.assertIsNone(p.lock)
            self.assertEqual(p._seek_target(1.2, 0., -.2, fresh=True), flow_policy.STOP)
        self.assertIs(p.lock, wide)
        self.assertEqual(p.phase, "approach_target")

    def test_solo_scored_abandonment_does_not_count_as_failed_approach(self):
        p = self.policy
        p.solo_collection = True
        self.phase("approach_target")
        with (patch.object(p, "_reassociate", return_value=self.target),
              patch.object(p, "_home_excluded", return_value=(self.target,))):
            command = p._approach(.2, 0., 0., fresh=True)
        self.assertEqual(command, flow_policy.STOP)
        self.assertEqual(p.phase, "scan")
        self.assertEqual(p.diagnostics.failed_attempts, 0)

    def test_default_leaves_score_timeout_and_motion_reports_to_normal_push(self):
        self.phase("push_toward_goal")
        action, logs = self.tick(.2, yaw=flow_policy.HOME, signals=(
            ("SCORE_ZONE_SEARCH_TIMEOUT", {}), ("MOTION_NO_PROGRESS", {})))
        self.assertEqual({e["disposition"] for e in logs}, {"report_only"})
        self.assertEqual(self.policy.phase, "push_toward_goal")
        self.assertTrue(all(value > 0 for value in action["motor_pwm"]))
        self.assertIsNone(self.policy.recovery.active)

    def test_default_lost_target_keeps_normal_scan_pwm(self):
        self.phase("approach_target")
        action, logs = self.tick(.6)
        self.assertEqual(self.policy.phase, "scan")
        self.assertEqual([(e["name"], e["disposition"]) for e in logs], [("TARGET_LOST", "report_only")])
        self.assertEqual(action, flow_policy.STOP)

    def test_wall_impact_with_hidden_seam_reverses_on_two_second_tick(self):
        self.phase("push_toward_goal")
        self.policy.vision.motion_image.return_value = np.full((12, 12), 110, dtype=np.uint8)
        yaw = flow_policy.HOME
        self.policy.goal_entry_seen = True
        self.policy.home_near = False
        self.policy._set_approach_target(self.target, 0., yaw)
        scene = dict(yaw=yaw, disks=(self.target,))
        self.tick(.1, wall=.22, **scene)
        for time in (.2, .3):
            self.tick(time, wall=None, accel=(0.,) * 10, **scene)
        self.tick(.4, wall=None, accel=(0.,) * 7 + (-11.,) * 3, **scene)
        # One observation adds 0.3 s to two seconds of commanded pressure.
        for i in range(5, 27):
            action, logs = self.tick(i / 10, wall=None, accel=(0.,), **scene)
            self.assertEqual(logs, [])
            self.assertEqual(self.policy.phase, "push_into_goal")
            if i in (15, 16, 17):
                self.assertEqual(action, flow_policy.STOP)
            else:
                self.assertTrue(all(pwm > 0 for pwm in action["motor_pwm"]))
        action, [event] = self.tick(2.7, wall=None, accel=(0.,), **scene)
        self.assertEqual((event["name"], event["state_after"]), ("WALL_PUSH_BLOCKED", "reverse_after_push"))
        self.assertTrue(all(pwm < 0 for pwm in action["motor_pwm"]))
        self.assertEqual(event["evidence"]["elapsed_s"], 2.)

    def test_confirmed_zone_and_stationary_wall_range_trigger_retreat_without_impact(self):
        self.phase("push_toward_goal")
        self.policy.goal_entry_seen = True
        for i in range(1, 25):
            _, logs = self.tick(i / 10, yaw=flow_policy.HOME, wall=.31, accel=(-.2, .3))
            self.assertEqual(logs, [])
        command, [event] = self.tick(2.5, yaw=flow_policy.HOME, wall=.31, accel=(-.2, .3))
        self.assertEqual((event["name"], event["state_after"]), ("WALL_PUSH_BLOCKED", "reverse_after_push"))
        self.assertEqual(event["evidence"]["method"], "stationary_wall_range")
        self.assertTrue(all(pwm < 0 for pwm in command["motor_pwm"]))

    def test_stationary_wall_range_needs_continuous_view_when_flow_is_unknown(self):
        self.phase("push_toward_goal")
        for i in range(1, 31):
            wall = None if i in (10, 20) else .24
            _, logs = self.tick(i / 10, yaw=flow_policy.HOME, wall=wall, accel=(0.,))
            self.assertEqual(logs, [])

    def test_low_speed_wall_block_can_use_flow_after_seam_is_lost(self):
        self.phase("push_toward_goal")
        self.tick(0., yaw=flow_policy.HOME, wall=.24)
        self.tick(.1, yaw=flow_policy.HOME, wall=.24)
        self.policy.vision.floor_advance.return_value = 0.
        # The apparent range jumps outward when the actual wall seam is lost.
        for i in range(2, 25):
            _, logs = self.tick(i / 10, yaw=flow_policy.HOME, wall=.41, accel=(0.,))
            self.assertFalse(any(event["name"] == "WALL_PUSH_BLOCKED" for event in logs))
        command, logs = self.tick(2.5, yaw=flow_policy.HOME, wall=.41, accel=(0.,))
        [event] = [e for e in logs if e["name"] == "WALL_PUSH_BLOCKED"]
        self.assertEqual(event["state_after"], "back_off_wall")
        self.assertEqual(event["evidence"]["method"], "near_wall_stationary_floor_flow")
        self.assertTrue(all(pwm < 0 for pwm in command["motor_pwm"]))

    def test_impact_without_recent_wall_or_with_resumed_motion_does_not_reverse(self):
        yaw = flow_policy.HOME
        self.policy.vision.motion_image.return_value = np.full((12, 12), 110, dtype=np.uint8)
        for armed in (False, True):
            with self.subTest(armed=armed):
                self.now = 0.
                self.phase("push_toward_goal")
                self.policy.goal_entry_seen = True
                self.policy.home_near = False
                self.policy._set_approach_target(self.target, 0., yaw)
                scene = dict(yaw=yaw, disks=(self.target,))
                self.policy.vision.floor_advance.return_value = None
                self.tick(.1, wall=.22 if armed else .60, **scene)
                for time in (.2, .3):
                    self.tick(time, wall=None, accel=(0.,) * 10, **scene)
                self.tick(.4, wall=None, accel=(0.,) * 7 + (-11.,) * 3, **scene)
                if armed:
                    self.policy.vision.floor_advance.return_value = .03
                _, logs = self.tick(.6, wall=None, accel=(0.,), **scene)
                self.assertEqual(logs, [])
                self.policy.vision.floor_advance.return_value = None
                _, logs = self.tick(2.4, wall=None, accel=(0.,), **scene)
                self.assertEqual(logs, [])
                self.assertEqual(self.policy.phase, "push_into_goal")

    def test_unconfirmed_impact_without_wall_keeps_pushing_then_wall_block_backs_up(self):
        yaw = flow_policy.HOME
        self.phase("push_toward_goal")
        self.policy._set_approach_target(self.target, 0., yaw)
        scene = dict(yaw=yaw, disks=(self.target,), goals={"A": self.home})
        self.tick(0., **scene)
        self.tick(.1, accel=(1.8,) * 10, **scene)
        self.tick(.2, accel=(0.,) * 10, **scene)
        self.assertEqual(self.policy.phase, "push_toward_goal")
        action, _ = self.tick(.3, accel=(0.,) * 7 + (-2.,) * 3, **scene)
        self.assertEqual(self.policy.phase, "push_toward_goal")
        self.assertGreater(sum(action["motor_pwm"]), 0)
        action, logs = self.tick(.4, signals=(("WALL_PUSH_BLOCKED", {}),), **scene)
        self.assertEqual(logs[0]["state_after"], "back_off_wall")
        self.assertEqual(self.policy.phase, "back_off_wall")
        self.assertLess(sum(action["motor_pwm"]), 0)
        action, _ = self.tick(1., yaw=yaw)
        self.assertEqual(self.policy.phase, "back_off_wall")
        self.assertLess(sum(action["motor_pwm"]), 0)
        action, _ = self.tick(1.1, yaw=yaw, image_time=1.)
        self.assertEqual(self.policy.phase, "leave_goal_area")
        self.assertIsNone(self.policy.lock)
        self.assertEqual(sum(action["motor_pwm"]), 0)
        self.assertNotEqual(action, flow_policy.STOP)

    def test_confirmed_entrance_changes_push_state_without_restarting_the_deadline(self):
        yaw = flow_policy.HOME
        self.phase("push_toward_goal")
        self.tick(0., yaw=yaw)
        self.assertEqual(self.policy.phase, "push_toward_goal")
        self.tick(13.6, yaw=yaw, goals={"A": Goal("A", .26, 0., .54)})
        self.assertEqual(self.policy.phase, "push_into_goal")
        self.tick(13.8, yaw=yaw)
        self.assertEqual(self.policy.phase, "push_into_goal")
        _, logs = self.tick(14., yaw=yaw)
        self.assertEqual(self.policy.phase, "reverse_after_push")
        self.assertEqual(self.policy.push_result["reason"], "timeout")
        self.assertIn("PUSH_TIMEOUT", [event["name"] for event in logs])

    def test_return_ignores_offset_piece_and_preserves_delivery_clock(self):
        yaw = flow_policy.HOME
        self.phase("push_toward_goal")
        self.policy.lock = None
        self.policy.home_near = False
        opponent = Disk(.40, .16, (340., 295.), "B", 5)

        action, _ = self.tick(.1, yaw=yaw, disks=(opponent,))
        self.assertEqual(self.policy.phase, "push_toward_goal")
        self.assertFalse(self.policy.home_near)
        self.assertEqual(action, self.policy._drive(.28, 0., yaw, yaw, 0.))

        self.tick(.2, yaw=yaw, disks=(opponent,), goals={"A": self.home})
        self.assertEqual(self.policy.phase, "push_toward_goal")
        self.tick(.3, yaw=yaw, disks=(opponent,))
        self.assertEqual(self.policy.phase, "push_toward_goal")
        self.tick(.4, yaw=yaw, disks=(opponent,), goals={"A": Goal("A", .26, 0., .54)})
        self.assertEqual(self.policy.phase, "push_into_goal")
        self.assertEqual(self.policy.push_started_at, 0.)


if __name__ == "__main__":
    unittest.main()
