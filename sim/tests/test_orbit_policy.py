"""Lock priority, heading gates and encoder-free orbit transitions."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM / "runtime"), str(SIM.parent / "scripts")]

from duelbot.decision.routes import opening_target
from duelbot.modeling.observations import Disk, Goal
from duelbot.planning.orbit import orbit_command
from duelbot.planning import orbit_policy


def disk(points, forward, team="A"):
    return Disk(forward, 0., (300., 290.), team, points)


class OrbitPolicyTest(unittest.TestCase):
    def test_opening_priority_and_furthest_fallback(self):
        ten, five, far = disk(10, .34), disk(5, .62), disk(3, .94)
        enemy = disk(10, .42, "B")
        self.assertIs(opening_target([far, five, ten, enemy], "A"), ten)
        self.assertIs(opening_target([far, five, enemy], "A"), five)
        self.assertIs(opening_target([far, disk(None, .63), enemy], "A"), far)
        self.assertIs(opening_target([far, ten], "A", [ten]), far)

    def test_radial_capture_pose_respects_requested_heading(self):
        target = disk(10, .31)
        self.assertEqual(orbit_command(target, math.pi / 2, math.pi / 2), ((0., 0., 0.), True))
        self.assertFalse(orbit_command(target, math.pi / 2, math.pi)[1])

    def test_two_second_opening_and_side_only_target(self):
        target = disk(10, .35)
        with patch.object(orbit_policy, "OrbitVision") as vision:
            scene = vision.return_value
            scene.inspect.return_value = ((target,), {"B": Goal("B", .3, 0.)},
                                          {"B": (target,)}, (), False, None)
            scene.motion_image.return_value = np.zeros((39, 112), dtype=np.uint8)
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            def tick(t, heading):
                return instance.act(dict(time_s=t, yaw_from_start_rad=heading, gyro_z_rad_s=0.,
                                         image_time_s=t, reset_id=0, rgb=np.zeros((480, 640, 3))))
            self.assertTrue(all(v > 0 for v in tick(0., 0.)["motor_pwm"]))
            self.assertEqual(instance.phase, "opening")
            turn = tick(2., 0.)["motor_pwm"]
            self.assertEqual(instance.phase, "opening_turn")
            self.assertLess(turn[0], 0)
            self.assertGreater(turn[1], 0)
            tick(3., math.pi / 4)
            tick(3.5, math.pi / 4)
            self.assertEqual(instance.phase, "orbit_side")
            self.assertAlmostEqual(instance.push_yaw, math.pi / 2)
