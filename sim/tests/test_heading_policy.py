"""Regression checks for the heading-only policy's observation contract."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM / "runtime"))
sys.path.insert(0, str(SIM.parent / "scripts"))

from duelbot.modeling.observations import Disk, Goal
from duelbot.planning import policy


class HeadingPolicyTest(unittest.TestCase):
    def setUp(self):
        camera = patch.object(policy, "Vision", autospec=True)
        self.vision = camera.start().return_value
        self.addCleanup(camera.stop)
        self.vision.sense.return_value = ((), {}, {}, False)
        self.vision.motion_image.return_value = np.zeros((39, 112), dtype=np.uint8)
        self.image = np.zeros((480, 640, 3), dtype=np.uint8)

    def observation(self, t, yaw=0., rgb=None, **extra):
        return dict(time_s=t, yaw_from_start_rad=yaw, gyro_z_rad_s=0.,
                    reset_id=0, image_time_s=t, rgb=self.image if rgb is None else rgb, **extra)

    def test_wheel_travel_and_start_coordinates_do_not_change_action(self):
        a = policy.Policy({"side": "A", "camera": {}})
        b = policy.Policy({"side": "A", "camera": {}, "starting_xy_m": [-20., 30.],
                           "goal_xyxy_m": [100., 100., 200., 200.]})
        disk = Disk(.45, .03, (311., 290.), "A", 5)
        self.vision.sense.return_value = ((disk,), {}, {}, False)
        for i in range(6):
            t = i / 10
            self.assertEqual(a.act(self.observation(t, .4)),
                             b.act(self.observation(t, .4, encoder_m=[100*i, 10., -4., 0.])))
        self.assertEqual(a.phase, "collect")

    def test_home_alignment_follows_own_goal_not_opponent_goal(self):
        instance = policy.Policy({"side": "B", "camera": {}})
        observation = self.observation(0., math.pi)
        instance._reset(observation)
        instance._enter("find_home", 0.)
        opponent = Goal("A", .4, 0.)
        self.vision.sense.return_value = ((), {"A": opponent}, {}, False)
        instance.act(observation)
        self.assertEqual(instance.phase, "find_home")
        home = Goal("B", .4, .10)
        self.vision.sense.return_value = ((), {"A": opponent, "B": home}, {}, False)
        instance.act(self.observation(.2, math.pi))
        self.assertEqual(instance.phase, "deliver")

    def test_expired_camera_input_stops_drive(self):
        instance = policy.Policy({"side": "A", "camera": {}})
        stale = self.observation(2.)
        stale["image_time_s"] = 1.
        self.assertEqual(instance.act(stale), {"motor_pwm": [0, 0, 0, 0]})

    def test_stall_needs_persistent_camera_and_heading_evidence(self):
        instance = policy.Policy({"side": "A", "camera": {}})
        instance._reset(self.observation(0.))
        instance.last_motion = True
        tile = np.tile(np.array([0, 255], dtype=np.uint8), (39, 56))
        self.vision.motion_image.side_effect = lambda frame: frame
        self.assertFalse(instance._stalled(0., 0., tile))
        self.assertFalse(instance._stalled(1.2, 0., tile))
        self.assertFalse(instance._stalled(1.4, .06, tile))
        self.assertFalse(instance._stalled(1.6, .06, 255 - tile))
        self.assertTrue(instance._stalled(3.2, .06, 255 - tile))
