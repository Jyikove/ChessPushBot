"""Fault injection through the flow strategy's normal act and exception queue."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM / "runtime"), str(SIM.parent / "scripts")]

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
        if phase == "push_back":
            p._start_home_push(0.)
            p.home_near = True
        elif phase.startswith("orbit"):
            p._lock(self.target, 0., yaw=0.)
            p.reversed_orbit = False
        else:
            p._enter(phase, 0.)

    def tick(self, now, *, yaw=0., disks=(), goals=None, signals=(), wall=.60, accel=(),
             image_time=None):
        self.now = now
        for name, evidence in signals:
            self.monitor.signal(name, **evidence)
        self.policy.vision.inspect.return_value = (disks, goals or {}, {}, (), wall)
        action = self.policy.act(dict(
            time_s=now, image_time_s=now if image_time is None else image_time, rgb=self.image, reset_id=0,
            yaw_from_start_rad=yaw, gyro_z_rad_s=0., accel_x_m_s2=accel))
        _, logs = self.policy.drain_exception_tick()
        return action, logs

    def test_all_named_failures_choose_their_recovery_phase(self):
        self.policy.recovery.enabled = frozenset(PRIORITY)
        cases = (
            ("opening_forward", "OPENING_ADVANCE_UNCONFIRMED", "scan_half"),
            ("opening_left", "TURN_TIMEOUT", "recover_turn"),
            ("opening_left", "TURN_OSCILLATION", "recover_turn"),
            ("scan_half", "SEARCH_TIMEOUT", "recover_search"),
            ("approach", "TARGET_LOST", "scan_half"),
            ("approach", "TARGET_RELOCK_LOOP", "recover_search"),
            ("approach", "APPROACH_TIMEOUT", "recover_search"),
            ("orbit_home", "ORBIT_TIMEOUT", "scan_half"),
            ("orbit_home", "ORBIT_ROUTE_CONFLICT", "side_extract"),
            ("push_back", "SCORE_ZONE_SEARCH_TIMEOUT", "recover_entry"),
            ("push_back", "SCORE_ZONE_CONFLICT", "recover_entry"),
            ("push_back", "MOTION_NO_PROGRESS", "recover_escape"),
            ("push_back", "PUSH_TIMEOUT", "recover_push"),
            ("push_back", "PUSH_COMPLETION_CONFLICT", "recover_push"),
            ("retreat", "RETREAT_CLEARANCE_TIMEOUT", "recover_clearance"),
            ("orbit_home", "TARGET_ALREADY_SCORED", "scan_half"),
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

    def test_route_conflict_wins_and_keeps_same_deadline_and_lock(self):
        self.policy.recovery.enabled = frozenset(PRIORITY)
        self.phase("orbit_home")
        _, logs = self.tick(.2, disks=(self.target,), signals=(
            ("ORBIT_TIMEOUT", {}), ("ORBIT_ROUTE_CONFLICT", {})))
        chosen, skipped = logs
        self.assertEqual((chosen["name"], chosen["state_after"]), ("ORBIT_ROUTE_CONFLICT", "side_extract"))
        self.assertEqual(skipped["disposition"], "same_tick_priority")
        self.assertIs(self.policy.lock, self.target)
        _, end = self.tick(16.)
        handled = next(e for e in end if e.get("disposition") == "handled")
        self.assertEqual(handled["action_id"], chosen["action_id"])
        self.assertEqual(handled["deadline_s"], 16.)
        self.assertEqual((handled["outcome"], self.policy.phase), ("abandoned", "scan_half"))

    def test_motion_escape_uses_floor_evidence_before_reporting_verified(self):
        self.policy.recovery.enabled = frozenset(PRIORITY)
        self.phase("push_back")
        self.tick(.2, signals=(("MOTION_NO_PROGRESS", {"commanded_pwm": [100]*4}),))
        self.policy.vision.floor_advance.return_value = -.03
        action, _ = self.tick(.4)
        self.assertTrue(all(value < 0 for value in action["motor_pwm"]))
        self.tick(.6)
        self.tick(.8)
        _, logs = self.tick(1.)
        [result] = [entry for entry in logs if entry["event"] == "result"]
        self.assertEqual((result["state"], result["outcome"]), ("scan_half", "verified"))
        self.assertGreaterEqual(result["verified_progress_m"], .045)

    def test_entry_retry_does_not_restart_journey_and_can_reacquire(self):
        self.policy.recovery.enabled = frozenset(PRIORITY)
        self.phase("push_back")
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
        self.phase("push_back")
        _, logs = self.tick(.2, signals=(("SCORE_ZONE_CONFLICT", {}),))
        self.assertEqual(logs[0]["state_after"], "recover_entry")
        self.policy.vision.goal_contradiction = {"observed_region": "start_strip"}
        self.assertEqual(self.tick(.4, goals={"A": self.home})[1], [])
        self.policy.vision.goal_contradiction = None
        _, logs = self.tick(.6, goals={"A": self.home})
        [result] = logs
        self.assertEqual((result["state"], result["outcome"], result["reason"]),
                         ("push_back", "verified", "entry_reacquired"))

    def test_unverified_clearance_is_not_counted_as_recovered(self):
        self.phase("retreat")
        self.tick(.2, signals=(("RETREAT_CLEARANCE_TIMEOUT", {"clearance": "unconfirmed"}),))
        _, logs = self.tick(1.45)
        [result] = logs
        self.assertEqual(result["outcome"], "unverified")

    def test_default_allows_wall_retreat_clearance_and_relock_repositioning(self):
        self.assertEqual(self.policy.recovery.enabled,
                         {"WALL_PUSH_BLOCKED", "RETREAT_CLEARANCE_TIMEOUT", "TARGET_RELOCK_LOOP"})
        self.phase("approach")
        _, logs = self.tick(.2, disks=(self.target,), signals=(
            ("MOTION_NO_PROGRESS", {}), ("TARGET_RELOCK_LOOP", {})))
        self.assertEqual([(e["name"], e["disposition"]) for e in logs],
                         [("MOTION_NO_PROGRESS", "report_only"), ("TARGET_RELOCK_LOOP", "handled")])
        self.assertEqual(self.policy.phase, "recover_search")

    def test_default_leaves_score_timeout_and_motion_reports_to_normal_push(self):
        self.phase("push_back")
        action, logs = self.tick(.2, yaw=flow_policy.HOME, signals=(
            ("SCORE_ZONE_SEARCH_TIMEOUT", {}), ("MOTION_NO_PROGRESS", {})))
        self.assertEqual({e["disposition"] for e in logs}, {"report_only"})
        self.assertEqual(self.policy.phase, "push_back")
        self.assertTrue(all(value > 0 for value in action["motor_pwm"]))
        self.assertIsNone(self.policy.recovery.active)

    def test_default_lost_target_keeps_normal_scan_pwm(self):
        self.phase("approach")
        action, logs = self.tick(.6)
        self.assertEqual(self.policy.phase, "scan_half")
        self.assertEqual([(e["name"], e["disposition"]) for e in logs], [("TARGET_LOST", "report_only")])
        self.assertEqual(action, flow_policy.motor_action(
            (0., 0.), flow_policy.SEARCH_TURN_RAD_S * self.policy.search_direction))

    def test_wall_impact_with_hidden_seam_reverses_on_two_second_tick(self):
        self.phase("push_back")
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
        for i in range(5, 24):
            action, logs = self.tick(i / 10, wall=None, accel=(0.,), **scene)
            self.assertEqual(logs, [])
            self.assertEqual(self.policy.phase, "push_home")
            self.assertTrue(all(pwm > 0 for pwm in action["motor_pwm"]))
        action, [event] = self.tick(2.4, wall=None, accel=(0.,), **scene)
        self.assertEqual((event["name"], event["state_after"]), ("WALL_PUSH_BLOCKED", "retreat"))
        self.assertTrue(all(pwm < 0 for pwm in action["motor_pwm"]))
        self.assertEqual(event["evidence"]["elapsed_s"], 2.)

    def test_confirmed_zone_and_stationary_wall_range_trigger_retreat_without_impact(self):
        self.phase("push_back")
        self.policy.goal_entry_seen = True
        for i in range(1, 22):
            _, logs = self.tick(i / 10, yaw=flow_policy.HOME, wall=.24, accel=(-.2, .3))
            self.assertEqual(logs, [])
        command, [event] = self.tick(2.2, yaw=flow_policy.HOME, wall=.24, accel=(-.2, .3))
        self.assertEqual((event["name"], event["state_after"]), ("WALL_PUSH_BLOCKED", "retreat"))
        self.assertEqual(event["evidence"]["method"], "stationary_wall_range")
        self.assertTrue(all(pwm < 0 for pwm in command["motor_pwm"]))

    def test_stationary_wall_range_needs_continuous_view_when_flow_is_unknown(self):
        self.phase("push_back")
        for i in range(1, 31):
            wall = None if i in (10, 20) else .24
            _, logs = self.tick(i / 10, yaw=flow_policy.HOME, wall=wall, accel=(0.,))
            self.assertEqual(logs, [])

    def test_low_speed_wall_block_can_use_flow_after_seam_is_lost(self):
        self.phase("push_back")
        self.tick(0., yaw=flow_policy.HOME, wall=.24)
        self.tick(.1, yaw=flow_policy.HOME, wall=.24)
        self.policy.vision.floor_advance.return_value = 0.
        # The apparent range jumps outward when the actual wall seam is lost.
        for i in range(2, 22):
            _, logs = self.tick(i / 10, yaw=flow_policy.HOME, wall=.41, accel=(0.,))
            self.assertFalse(any(event["name"] == "WALL_PUSH_BLOCKED" for event in logs))
        command, logs = self.tick(2.2, yaw=flow_policy.HOME, wall=.41, accel=(0.,))
        [event] = [e for e in logs if e["name"] == "WALL_PUSH_BLOCKED"]
        self.assertEqual(event["state_after"], "back_up")
        self.assertEqual(event["evidence"]["method"], "near_wall_stationary_floor_flow")
        self.assertTrue(all(pwm < 0 for pwm in command["motor_pwm"]))

    def test_impact_without_recent_wall_or_with_resumed_motion_does_not_reverse(self):
        yaw = flow_policy.HOME
        self.policy.vision.motion_image.return_value = np.full((12, 12), 110, dtype=np.uint8)
        for armed in (False, True):
            with self.subTest(armed=armed):
                self.now = 0.
                self.phase("push_back")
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
                self.assertEqual(self.policy.phase, "push_home")

    def test_unconfirmed_impact_without_wall_keeps_pushing_then_wall_block_backs_up(self):
        yaw = flow_policy.HOME
        self.phase("push_back")
        self.policy._set_approach_target(self.target, 0., yaw)
        scene = dict(yaw=yaw, disks=(self.target,), goals={"A": self.home})
        self.tick(0., **scene)
        self.tick(.1, accel=(1.8,) * 10, **scene)
        self.tick(.2, accel=(0.,) * 10, **scene)
        self.assertEqual(self.policy.phase, "push_back")
        action, _ = self.tick(.3, accel=(0.,) * 7 + (-2.,) * 3, **scene)
        self.assertEqual(self.policy.phase, "push_back")
        self.assertGreater(sum(action["motor_pwm"]), 0)
        action, logs = self.tick(.4, signals=(("WALL_PUSH_BLOCKED", {}),), **scene)
        self.assertEqual(logs[0]["state_after"], "back_up")
        self.assertEqual(self.policy.phase, "back_up")
        self.assertLess(sum(action["motor_pwm"]), 0)
        action, _ = self.tick(1., yaw=yaw)
        self.assertEqual(self.policy.phase, "back_up")
        self.assertLess(sum(action["motor_pwm"]), 0)
        action, _ = self.tick(1.1, yaw=yaw, image_time=1.)
        self.assertEqual(self.policy.phase, "leave_home")
        self.assertIsNone(self.policy.lock)
        self.assertEqual(sum(action["motor_pwm"]), 0)
        self.assertNotEqual(action, flow_policy.STOP)

    def test_confirmed_entrance_changes_push_state_without_restarting_the_deadline(self):
        yaw = flow_policy.HOME
        self.phase("push_back")
        self.tick(0., yaw=yaw)
        self.assertEqual(self.policy.phase, "push_back")
        self.tick(13.6, yaw=yaw, goals={"A": Goal("A", .26, 0., .54)})
        self.assertEqual(self.policy.phase, "push_home")
        self.tick(13.8, yaw=yaw)
        self.assertEqual(self.policy.phase, "push_home")
        _, logs = self.tick(14., yaw=yaw)
        self.assertEqual(self.policy.phase, "retreat")
        self.assertEqual(self.policy.push_result["reason"], "timeout")
        self.assertIn("PUSH_TIMEOUT", [event["name"] for event in logs])

    def test_pick_up_joins_opponent_piece_without_observing_the_piece_on_the_plate(self):
        yaw = flow_policy.HOME
        self.phase("push_back")
        self.policy.lock = None
        self.policy.home_near = False
        opponent = Disk(.40, .16, (340., 295.), "B", 5)

        action, _ = self.tick(.1, yaw=yaw, disks=(opponent,))
        self.assertEqual(self.policy.phase, "pick_up")
        self.assertFalse(self.policy.home_near)
        self.assertEqual(self.policy.pickup_visible, 1)
        self.assertEqual(action, self.policy._drive(.28, .088, yaw, yaw, 0.))

        self.tick(.2, yaw=yaw, disks=(opponent,), goals={"A": self.home})
        self.assertEqual(self.policy.phase, "push_back")
        self.tick(.3, yaw=yaw, disks=(opponent,))
        self.assertEqual(self.policy.phase, "pick_up")
        self.tick(.4, yaw=yaw, disks=(opponent,), goals={"A": Goal("A", .26, 0., .54)})
        self.assertEqual(self.policy.phase, "push_home")
        self.assertEqual(self.policy.push_started_at, 0.)


if __name__ == "__main__":
    unittest.main()
