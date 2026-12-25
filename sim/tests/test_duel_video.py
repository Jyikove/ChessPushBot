"""Check duel video telemetry and exception presentation without encoding video."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM / "runtime"))

from duel_video import DisplayMotion, DuelVideo, ExceptionBanners, PANEL_H, PANEL_W, draw_camera
from flowchart import CHART_BACKGROUND, HIGHLIGHT_COLORS, LIVE_NODES, PURPLE, TEAM_COLORS, LiveFlowchart, displayed_phase
from video_settings import VIDEO_FPS


class DuelVideoTest(unittest.TestCase):
    def test_exception_window_uses_video_frames_and_stays_on_its_side(self):
        banners = ExceptionBanners()
        banners.add("A", [{"code": "STATE_TIMEOUT"}], 12)
        banners.add("A", [{"code": "ACTION_TIMEOUT"}], 17)
        self.assertEqual(banners.at("A", 11), ())
        self.assertEqual(banners.at("A", 12), ("STATE_TIMEOUT",))
        self.assertEqual(banners.at("B", 17), ())
        self.assertEqual(banners.at("A", 17), ("STATE_TIMEOUT", "ACTION_TIMEOUT"))
        self.assertEqual(banners.at("A", 11 + VIDEO_FPS), ("STATE_TIMEOUT", "ACTION_TIMEOUT"))
        self.assertEqual(banners.at("A", 12 + VIDEO_FPS), ("ACTION_TIMEOUT",))
        self.assertEqual(banners.at("A", 17 + VIDEO_FPS), ())

    def test_named_state_and_action_timeouts_share_one_video_banner(self):
        banners = ExceptionBanners()
        banners.add("A", [
            {"code": "STATE_TIMEOUT", "exception_name": "ORBIT_TIMEOUT"},
            {"code": "ACTION_TIMEOUT", "exception_name": "ORBIT_TIMEOUT"},
        ], 0)
        self.assertEqual(banners.at("A", 0), ("ORBIT_TIMEOUT",))

    def test_shared_english_node_is_purple_and_separate_nodes_keep_team_colors(self):
        flow = LiveFlowchart(PANEL_W, PANEL_H)
        chart = flow.render(("APPROACH_TARGET", "APPROACH_TARGET"), (False, False))
        self.assertTrue(np.any(np.all(chart == PURPLE, axis=-1)))
        separate = flow.render(("APPROACH_TARGET", "ORBIT_BEHIND_PIECE"), (False, False))
        for color in HIGHLIGHT_COLORS:
            self.assertFalse(np.any(np.all(chart == color, axis=-1)))
            self.assertTrue(np.any(np.all(separate == color, axis=-1)))
        opening = flow.render(("DRIVE_FROM_START", "TURN_LEFT_90"), (False, False))
        self.assertTrue(all(np.any(np.all(opening == color, axis=-1)) for color in HIGHLIGHT_COLORS))
        self.assertEqual(tuple(opening[0, 0]), CHART_BACKGROUND)

    def test_every_enabled_strategy_phase_has_a_distinct_live_flowchart_node(self):
        settings = SIM.parent / "scripts/config/exception_detection.json"
        flow = json.loads(settings.read_text())["flow"]
        phases = set(flow["states"]) | {"break_deadlock", "recheck_goal_entry", "reverse_to_retry"}
        self.assertEqual(set(LIVE_NODES), {phase.upper() for phase in phases})
        self.assertEqual(len(set(LIVE_NODES.values())), len(phases))

    def test_vehicle_recovery_display_overrides_parent_without_changing_it(self):
        tick = {"state": "PUSH_TOWARD_GOAL", "overlay": {"recovery_phase": "RECHECK_GOAL_ENTRY"}}
        self.assertEqual(displayed_phase(tick), "RECHECK_GOAL_ENTRY")
        self.assertEqual(tick["state"], "PUSH_TOWARD_GOAL")

    def test_previous_phase_names_and_recovery_overlays_remain_readable(self):
        self.assertEqual(displayed_phase({"state": "PUSH_BACK"}), "PUSH_TOWARD_GOAL")
        self.assertEqual(displayed_phase({"state": "PUSH_HOME"}), "PUSH_INTO_GOAL")
        self.assertEqual(displayed_phase({"state": "ORBIT_HOME", "overlay": {
            "vehicle_recovery_phase": "RECOVER_VEHICLE"}}), "BREAK_DEADLOCK")
        self.assertEqual(displayed_phase({"state": "ORBIT_BEHIND_PIECE", "overlay": {
            "recovery_phase": "REVERSE_TO_RETRY"}}), "REVERSE_TO_RETRY")

    def test_camera_fills_both_edges_and_keeps_the_bottom_of_the_sensor_frame(self):
        image = np.full((480, 640, 3), 125, dtype=np.uint8)
        image[:80] = 0
        image[-20:] = 200
        canvas = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
        draw_camera(canvas, image, {"yolo": []}, 0, 0., 0., (), heading=0.)
        np.testing.assert_array_equal(canvas[56, :, :], 125)
        np.testing.assert_array_equal(canvas[-1, :, :], 200)

    def test_overview_arrows_show_opposite_headings_while_cars_are_still(self):
        camera = np.eye(3).reshape(1, 9)
        positions = np.array(((-1., 0., 0.), (1., 0., 0.)))
        env = SimpleNamespace(
            cars=(0, 1), m=SimpleNamespace(cam_fovy=[90.]),
            d=SimpleNamespace(cam_xmat=camera, cam_xpos=np.array(((0., 0., 3.),)),
                              xpos=positions),
        )
        composition = DuelVideo.__new__(DuelVideo)
        composition.overview_camera = 0
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
        composition.draw_overview(canvas, image, {side: {"points": 0} for side in "AB"},
                                  env, (0., 180.))
        center_y = 448
        for center_x, direction, color in zip((480, 800), (1, -1), TEAM_COLORS, strict=True):
            self.assertEqual(tuple(canvas[center_y, center_x + 27 * direction]), color)
            self.assertNotEqual(tuple(canvas[center_y, center_x - 27 * direction]), color)

    def test_display_filter_wraps_heading_and_resets_after_referee_reset(self):
        motion = DisplayMotion()
        self.assertEqual(motion.update(1., 0, 179., 0., 0.), (179., 0., 0.))
        heading, speed, accel = motion.update(1.25, 0, -179., 1., 2.)
        self.assertAlmostEqual(heading, -179. - 2. / math.e)
        self.assertAlmostEqual(speed, 1. - 1. / math.e)
        self.assertAlmostEqual(accel, 2. - 2. / math.e)
        self.assertEqual(motion.update(1.3, 1, 0., 0., 0.), (0., 0., 0.))

    def test_display_accel_projects_signed_linear_acceleration_onto_vehicle_axis(self):
        renderer = DuelVideo.__new__(DuelVideo)
        renderer.imu_sites = (0,)
        tilt = math.radians(25.)
        c, s = math.cos(tilt), math.sin(tilt)
        body = np.array(((c, 0., s), (0., 1., 0.), (-s, 0., c)))
        imu = body @ np.array(((0., -1., 0.), (1., 0., 0.), (0., 0., 1.)))
        gravity = np.array((0., 0., -9.81))
        env = SimpleNamespace(
            cars=(0,), qvel=(0,), accel_addresses=(0,), m=SimpleNamespace(opt=SimpleNamespace(gravity=gravity)),
            d=SimpleNamespace(qvel=(.3, .4), xmat=[body.ravel()], site_xmat=[imu.ravel()]),
        )
        for body_linear in ((1.5, 6., 2.), (-2.5, 4., 8.), (0., 0., 0.)):
            env.d.sensordata = imu.T @ (body @ body_linear - gravity)
            speed, accel = renderer.kinematics(env, 0)
            self.assertAlmostEqual(speed, .5)
            self.assertAlmostEqual(accel, body_linear[0])

    def test_camera_acceleration_text_contains_both_signs(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
        for accel, expected in ((1.25, "+1.25"), (-1.25, "-1.25")):
            with patch("duel_video.text") as text:
                draw_camera(canvas, image, {"yolo": []}, 0, 0., accel, (), heading=0.)
                labels = [call.args[1] for call in text.call_args_list]
                self.assertIn(f"Accel X {expected} m/s^2", labels)

    def test_locked_target_is_marked_in_cropped_camera_coordinates(self):
        camera = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
        status = {"yolo": [], "overlay": {"target": {"pixel": (200., 200.)}}}
        draw_camera(canvas, camera, status, 0, 0., 0., (), heading=0.)
        center_y = 56 + 2 * (200 - 92)
        self.assertEqual(tuple(canvas[center_y, 400 + 18]), (255, 100, 203))


if __name__ == "__main__":
    unittest.main()
