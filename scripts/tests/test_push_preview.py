"""Render only the combined position from the active Pi push window."""
import math
import unittest

import numpy as np

from chessbot.console_vision import draw_push_goal


class PushPreviewTest(unittest.TestCase):
    def setUp(self):
        self.result = dict(reason="accepted", source="bearing", bearing_deg=12., lateral_ratio=0.)
        self.view = dict(observing=False, next_s=2., result=self.result)
        self.status = dict(team="red", state="PUSH_TOWARD_GOAL", mode="task", yaw_rad=math.pi,
                           elapsed=1.4, task_snapshot=dict(push_observation=self.view))

    def render(self, width=640, **updates):
        image = np.zeros((width*3//4, width, 3), np.uint8)
        draw_push_goal(image, {**self.status, **updates})
        return image

    def column(self, **updates):
        frame = self.render(**updates)
        i = 0 if updates.get("team") == "blue" else 2
        columns = np.flatnonzero((frame[:, :, i] > 210).all(axis=0))
        self.assertTrue(1 <= len(columns) <= 5)
        self.assertTrue((frame[:, columns, 2-i] < 100).all())
        return float(columns.mean())

    def test_bearing_team_color_yaw_wrap_and_resize(self):
        left = self.column()
        self.assertLess(left, 220)
        self.assertAlmostEqual(left, self.column(yaw_rad=-math.pi))
        self.assertAlmostEqual(left / 2, self.column(width=320), delta=1.)
        self.assertGreater(self.column(yaw_rad=-math.pi + .12), left)
        self.result["bearing_deg"] = -12.
        self.assertGreater(self.column(team="blue", state="PUSH_INTO_GOAL"), 420)

    def test_entry_projects_a_point_and_rejects_behind_camera(self):
        self.result.update(source="entry", forward_m=.52, left_m=.10)
        self.assertLess(self.column(), 222)
        self.result["left_m"] = -.10
        self.assertGreater(self.column(), 442)
        self.result["forward_m"] = -.02
        self.assertFalse(self.render().any())

    def test_no_line_outside_current_reliable_push(self):
        for change in (dict(state="SCAN"), dict(mode="manual"), dict(yaw_rad=None),
                       dict(paused=True), dict(elapsed=2.), dict(task_snapshot={}),
                       dict(task_snapshot=dict(recovery="back_off", push_observation=self.view))):
            self.assertFalse(self.render(**change).any())
        self.view["observing"] = True
        self.assertFalse(self.render().any())
        self.view["observing"] = False
        for reason in ("not_visible", "low_confidence", "inconsistent", "too_few_frames"):
            self.result["reason"] = reason
            self.assertFalse(self.render().any())
