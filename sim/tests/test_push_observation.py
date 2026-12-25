"""Push stop windows on a synthetic active clock, without motor access."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM / "runtime"), str(SIM.parent / "scripts")]

from duelbot.modeling.observations import Goal
from duelbot.perception.home_zone import GOAL, HomeZoneVision
from duelbot.planning import flow_policy, orbit_policy
from duelbot.planning.push_observation import PERIOD_S, PushObservation

FIRST = PERIOD_S
SECOND = 2 * PERIOD_S


class PushWindowTest(unittest.TestCase):
    def setUp(self):
        self.v = SimpleNamespace(goal_contradiction=None, own_goal_confidence=.90)
        self.window = PushObservation(0.)

    def feed(self, now, left=None, *, stamp=None, yaw=math.pi):
        goal = None if left is None else Goal("A", .5, left, .64)
        self.window.update(now, now if stamp is None else stamp, True, yaw, goal, self.v, None, "A")

    def test_push_windows_start_every_one_and_a_half_seconds(self):
        for start in (1.5, 3.0):
            self.feed(start - .01)
            self.assertFalse(self.window.observing)
            self.feed(start)
            self.assertTrue(self.window.observing)
            self.feed(start + .29)
            self.assertTrue(self.window.observing)
            self.feed(start + .30)
            self.assertFalse(self.window.observing)

    def test_distinct_exposures_in_window_and_robust_center(self):
        self.feed(FIRST + .01, .6, stamp=FIRST - .03)
        self.feed(FIRST + .06, .10)
        self.feed(FIRST + .09, .60, stamp=FIRST + .06)
        self.feed(FIRST + .10, .12)
        self.feed(FIRST + .20, -.33)
        self.feed(FIRST + .34, -.5)
        report = self.window.result
        self.assertEqual((report["frames"], report["inliers"]), (3, 2))
        self.assertAlmostEqual(report["left_m"], .11)
        self.assertAlmostEqual(self.window.slope, .22)
        self.feed(SECOND + .1)
        self.feed(SECOND + .3)
        self.assertEqual(self.window.result["reason"], "not_visible")
        self.assertIsNone(self.window.slope)

    def test_skip_unreliable_or_contradictory_windows(self):
        for reason, values, conf in (("low_confidence", [.24, .24], .6),
                                     ("too_few_frames", [.1], .9),
                                     ("inconsistent", [.1, -.1], .9)):
            self.window = PushObservation(0.)
            self.v.own_goal_confidence = conf
            for i, left in enumerate(values):
                self.feed(FIRST + .05 + i*.09, left)
            self.feed(FIRST + .31)
            self.assertEqual(self.window.result["reason"], reason)
            self.assertIsNone(self.window.slope)

    def test_pause_or_retry_discards_history(self):
        self.feed(FIRST + .01, .1)
        self.feed(FIRST + .1, .1)
        self.window.invalidate()
        self.assertFalse(self.window.from_forward)
        self.feed(FIRST + .2, .1)
        self.feed(FIRST + .31)
        self.assertIsNone(self.window.slope)
        self.assertAlmostEqual(self.window.next_at, SECOND)
        self.feed(4 * PERIOD_S + .45)
        self.assertFalse(self.window.observing)
        self.assertAlmostEqual(self.window.next_at, 5 * PERIOD_S)

    def test_bearing_corrected_by_heading_and_never_interpreted_as_range(self):
        self.v.push_goal_bearing = lambda *_: (-.2, .88)
        self.feed(FIRST + .06, yaw=-math.pi+.1)
        self.feed(FIRST + .14, yaw=math.pi+.1)
        self.feed(FIRST + .31)
        self.assertAlmostEqual(self.window.slope, math.tan(-.1))
        self.assertNotIn("forward_m", self.window.result)
        self.v.goal_contradiction = {}
        self.feed(SECOND + .02)
        self.feed(SECOND + .14)
        self.feed(SECOND + .31)
        self.assertIsNone(self.window.slope)

    def test_region_scores_require_distinct_cells_and_correct_side(self):
        v = object.__new__(HomeZoneVision)
        v.box_bearing = lambda box: (208.-box[0]) / 300.
        rgb = np.full((320,416,3), (190,172,160), dtype=np.uint8)
        labels = np.zeros((80,104), np.uint8)
        logits = np.zeros((80,104,5), np.float32)
        labels[42:48,60:90] = GOAL
        logits[labels == GOAL, GOAL] = 4.
        v._region_scores = labels, logits, (1.,0.,0.,416,320)
        uv = np.array([[60,43], [61,43], [62,43], [63,43]])
        mask = np.ones(4, bool)
        self.assertGreater(v._goal_confidence(labels, uv, mask), .9)
        self.assertIsNone(v._goal_confidence(labels.copy(), uv, mask))
        self.assertIsNone(v._goal_confidence(labels, uv*0+[60,43], mask))
        self.assertLess(v.push_goal_bearing(rgb, "A")[0], 0.)
        self.assertIsNone(v.push_goal_bearing(rgb, "B"))
        labels[42:48,10:40] = GOAL
        self.assertIsNone(v.push_goal_bearing(rgb, "A"))


class PushPolicyTest(unittest.TestCase):
    def setUp(self):
        with patch.object(orbit_policy, "OrbitVision"):
            p = self.p = flow_policy.Policy({"side": "A", "camera": {}, "solo_collection": True,
                                           "ultrasonic_push_finish": True})
        p.reset_id, p.stamp, p.last_seen = 0, None, 0.
        p.still_reference, p.last_motion = None, False
        p._start_home_push(0.)
        p.vision.wall_offsets.return_value = {}
        p.vision.own_end_range = p.vision.crowded_end_range = None
        p.vision.goal_contradiction = None
        p.vision.own_goal_confidence = .9
        p.vision.push_goal_bearing.return_value = None
        self.rgb = np.zeros((32,32,3),np.uint8)

    def tick(self, t, left=None, distance=550, combined=.2, pieces=.1, available=True):
        v = self.p.vision
        v.push_occupancy = dict(combined=combined, pieces=pieces, wall=combined-pieces)
        goals = {} if left is None else {"A": Goal("A", .24, left, .64)}
        v.inspect.return_value = ((), goals, {}, (), None)
        result = self.p.act(dict(time_s=t, image_time_s=t, reset_id=0, rgb=self.rgb,
                                 yaw_from_start_rad=math.pi, gyro_z_rad_s=0., accel_x_m_s2=(),
                                 ultrasonic_available=available, ultrasonic_mm=distance))
        return any(result["motor_pwm"])

    def test_phase_change_preserves_stop_and_adjusts_next_drive(self):
        self.assertTrue(self.tick(FIRST - .1))
        self.p.home_confirmation_done = True
        self.assertFalse(self.tick(FIRST))
        for offset in (.06, .12, .27):
            self.assertFalse(self.tick(FIRST + offset, .10))
            self.assertIsNone(self.p.steering_request)
        self.assertTrue(self.tick(FIRST + .30, .10))
        self.assertEqual(self.p.phase, "push_into_goal")
        self.assertGreater(self.p.steering_request[1].lateral, 0.)
        self.assertTrue(self.tick(SECOND - .05, .10))
        self.assertFalse(self.tick(SECOND))
        self.assertTrue(self.tick(SECOND + .31))
        self.assertIsNone(self.p.push_view.slope)

    def test_finish_can_preempt_stopped_window_without_relaxing_gates(self):
        self.assertTrue(self.tick(FIRST - .05))
        self.assertFalse(self.tick(FIRST))
        for offset, d, occ, pieces, available in ((.05,171,.51,.4,True), (.10,170,.50,.4,True),
                                                  (.15,170,.51,.401,True), (.20,None,.55,.4,False)):
            self.assertFalse(self.tick(FIRST + offset, None, d, occ, pieces, available))
            self.assertIn(self.p.phase, self.p.HOME_PUSH_PHASES)
        self.assertFalse(self.tick(FIRST + .24, None, 170, .51, .4))
        self.assertEqual(self.p.phase, "reverse_after_push")
        self.assertIsNone(self.p.push_view)
        self.assertEqual(self.p.push_result["reason"], "ultrasonic_and_occupancy")

    def test_no_echo_from_connected_sensor_can_still_finish(self):
        self.tick(FIRST - .1)
        self.tick(FIRST + .06)
        self.tick(FIRST + .15, None, None, .62, .2)
        self.assertEqual(self.p.phase, "reverse_after_push")

    def test_stopped_without_preceding_motion_cannot_confirm_push(self):
        self.tick(FIRST + .06)
        self.tick(FIRST + .15, None, None, .62, .2)
        self.assertIn(self.p.phase, self.p.HOME_PUSH_PHASES)
