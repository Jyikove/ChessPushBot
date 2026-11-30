"""Lock priority, heading gates and encoder-free orbit transitions."""
import math
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import cv2

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM / "runtime"), str(SIM.parent / "scripts")]

from duelbot.decision.routes import opening_target, return_pickup
from duelbot.decision.timed_routes import choose
from duelbot.execution.drive import motor_action
from duelbot.modeling.observations import Disk, Goal
from duelbot.perception.home_zone import HomeZoneVision
from duelbot.perception.orbit_vision import OrbitVision
from duelbot.perception.start_box import box_evidence
from duelbot.perception.zone_quads import ZoneQuads
from duelbot.planning.orbit import orbit_command
from duelbot.planning import flow_policy, orbit_policy


def disk(points, forward, team="A"):
    return Disk(forward, 0., (300., 290.), team, points)


class OrbitPolicyTest(unittest.TestCase):
    def test_start_membership_uses_heading_corrected_center_and_field_depth(self):
        camera = json.loads((SIM / "resources/camera/camera_profile.json").read_text())
        vision = OrbitVision(camera)
        vision.wall_offsets = lambda _: {(0, -1): .80}
        band = vision.valid & (vision.floor_y[:, None] < .10)
        goal = vision.valid & (vision.floor_y[:, None] >= .10)
        start = Disk(.407, 0., (300., 270.), "A", None)
        near_edge = Disk(.366, 0., (300., 270.), "A", None)
        field = Disk(.33, 0., (300., 270.), "A", None)
        score = Disk(.50, .18, (300., 270.), "A", None)
        result = vision._start_zone_membership((start, near_edge, field, score), band, goal,
                                                np.zeros_like(band), math.pi)
        self.assertEqual(result, {start: "start", near_edge: "unknown",
                                  field: "outside", score: "outside"})

    def test_start_half_compares_scoring_paint_during_in_place_look(self):
        camera = json.loads((SIM / "resources/camera/camera_profile.json").read_text())
        vision = OrbitVision(camera)
        forward, across = np.meshgrid(np.linspace(.45, .70, 10), np.linspace(-.15, .15, 12))
        # The camera has turned by a quarter turn since locking the piece.
        vision.own_goal_points = np.column_stack((across.ravel(), -forward.ravel()))
        self.assertEqual(vision.start_half_from_goal(
            Disk(.45, .28, (300., 270.), "A", None), 0., math.pi / 2, 1), "upper")
        self.assertEqual(vision.start_half_from_goal(
            Disk(.45, -.28, (300., 270.), "A", None), 0., math.pi / 2, 1), "lower")
        self.assertIsNone(vision.start_half_from_goal(
            Disk(.45, 0., (300., 270.), "A", None), 0., math.pi / 2, 1))

    def test_start_box_evidence_distinguishes_absent_from_obscured_or_clipped(self):
        camera = SimpleNamespace(camera_origin=np.array([0., 0., 1.]),
                                 optical_to_car=np.diag([1., -1., -1.]),
                                 intrinsics=np.array([[400., 0., 300.], [0., 400., 320.], [0., 0., 1.]]),
                                 distortion=np.zeros(5))
        blank = np.full((480, 640, 3), (248, 228, 227), dtype=np.uint8)
        marked = blank.copy()
        cv2.rectangle(marked, (420, 180), (540, 300), (165, 68, 64), thickness=3)
        covered = blank.copy()
        covered[170:310, 410:550] = 30
        rotation = np.eye(2)
        self.assertIs(box_evidence(camera, marked, "A", .25, np.array([0.]), rotation), True)
        self.assertIs(box_evidence(camera, blank, "A", .25, np.array([0.]), rotation), False)
        self.assertIsNone(box_evidence(camera, covered, "A", .25, np.array([0.]), rotation))
        self.assertIsNone(box_evidence(camera, blank, "A", .25, np.array([.36]), rotation))
        pale_blue = np.full((480, 640, 3), (207, 228, 227), dtype=np.uint8)
        blue_box = pale_blue.copy()
        cv2.rectangle(blue_box, (420, 180), (540, 300), (52, 56, 139), thickness=3)
        self.assertIs(box_evidence(camera, blue_box, "B", .25, np.array([0.]), rotation), True)

    def test_flow_ranks_fallback_targets_by_team_east_on_both_sides(self):
        ahead = Disk(.80, 0., (300., 240.), None, None)
        right = Disk(.50, -.20, (470., 260.), None, None)
        left = Disk(.55, .25, (120., 260.), None, None)
        with patch.object(orbit_policy, "OrbitVision"):
            red = flow_policy.Policy({"side": "A", "camera": {}})
            blue = flow_policy.Policy({"side": "B", "camera": {}})
        for policy in (red, blue):
            policy.disks = (ahead, right, left)
            policy.in_goals = {}
            for yaw, expected in ((0., ahead), (math.pi / 2, right),
                                  (-math.pi / 2, left), (-math.pi, right)):
                with self.subTest(team=policy.team, yaw=yaw):
                    self.assertIs(policy._candidate(yaw), expected)

    def test_flow_team_east_fallback_keeps_high_value_priority_and_home_exclusion(self):
        with patch.object(orbit_policy, "OrbitVision"):
            red = flow_policy.Policy({"side": "A", "camera": {}})
        ten = Disk(.50, .20, (160., 260.), "A", 10)
        five = Disk(.60, .10, (250., 260.), "A", 5)
        east = Disk(.35, -.30, (490., 290.), None, None)
        center = Disk(.60, 0., (310., 260.), None, None)
        red.disks = (east, center, five, ten)
        red.in_goals = {}
        self.assertIs(red._candidate(math.pi / 2), ten)
        red.in_goals = {"A": (ten,)}
        self.assertIs(red._candidate(math.pi / 2), five)
        red.in_goals = {"A": (ten, five, east)}
        self.assertIs(red._candidate(math.pi / 2), center)

    def test_flow_corrects_overshoot_on_the_minor_arc(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 77})
        bearing = math.radians(18.72)
        target = Disk(.2402 * math.cos(bearing), .2402 * math.sin(bearing),
                      (300., 250.), "A", 5)
        yaw = math.radians(-177.94)
        policy._lock(target, 15.8, yaw=yaw)
        policy.orbit_direction = 1
        policy.last_seen = 16.
        expected, _ = orbit_command(target, yaw, math.pi,
                                    reference_radius=.30, tangent_limit=.195, turn_limit=1.30)
        long_way, _ = orbit_command(target, yaw, math.pi, direction=1,
                                    reference_radius=.30, tangent_limit=.195, turn_limit=1.30)
        act = policy._place(16., yaw, 0., True, False)
        self.assertEqual(act, flow_policy.motor_action(expected[:2], expected[2]))
        self.assertNotEqual(act, flow_policy.motor_action(long_way[:2], long_way[2]))

    def test_contact_without_wall_evidence_does_not_choose_major_arc(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        target = disk(5, .36)
        policy._lock(target, 0., yaw=0.)
        policy.last_seen = 1.
        policy._place(1., 0., 0., True, contact=True)
        self.assertEqual(policy.phase, "scan_half")
        self.assertFalse(policy.reversed_orbit)

    def test_flow_requires_a_near_wall_along_the_commanded_motion_for_major_retry(self):
        for wall, forward, retry in ((.20, .08, True), (.20, 0., False), (.55, .08, False)):
            with self.subTest(wall=wall, forward=forward), patch.object(orbit_policy, "OrbitVision") as vision:
                policy = flow_policy.Policy({"side": "A", "camera": {}})
                target = disk(5, .36)
                yaw = math.radians(135.)
                policy.reset_id, policy.stamp = 0, None
                policy._lock(target, 0., yaw=yaw)
                policy.last_motion = True
                policy.orbit_forward = forward
                policy._stalled = lambda *_: True
                vision.return_value.inspect.return_value = ((target,), {}, {}, (), wall)
                policy.act(dict(time_s=.6, image_time_s=.6, rgb=np.zeros((8, 8, 3), dtype=np.uint8),
                                reset_id=0, yaw_from_start_rad=yaw, gyro_z_rad_s=0.))
                self.assertIs(policy.reversed_orbit, retry)
                self.assertEqual(policy.phase, "orbit_home" if retry else "scan_half")

    def test_timed_selection_switches_to_visible_denial_and_rejects_late_jobs(self):
        own = disk(5,.50)
        own_scored = disk(10,.60)
        enemy_scored = disk(10,.52,"B")
        enemy_loose = disk(10,.35,"B")
        candidates = (own,enemy_scored,enemy_loose)
        self.assertEqual(choose(candidates,"A",(enemy_scored,),None,59.,61.).disk,own)
        choice = choose(candidates,"A",(enemy_scored,),None,60.,60.)
        self.assertEqual((choice.disk,choice.intent),(enemy_scored,"DENY"))
        self.assertIsNone(choose((enemy_loose,),"A",(),None,96.,24.))
        self.assertIsNone(choose((own_scored,),"A",(),None,117.,3.))

    def test_timed_denial_retreat_returns_to_search(self):
        with patch.object(orbit_policy,"OrbitVision") as vision:
            vision.return_value.inspect.return_value = ((),{}, {},(),None)
            policy = flow_policy.Policy({"side":"A","camera":{},"timed_strategy":True})
            policy.reset_id = 0
            policy.stamp = None
            policy.raiding = True
            policy.lock = None
            policy._enter("side_retreat",63.)
            policy.act(dict(time_s=64.,image_time_s=64.,rgb=np.zeros((8,8,3),np.uint8),
                            reset_id=0,yaw_from_start_rad=math.pi/2,gyro_z_rad_s=0.))
            self.assertEqual(policy.phase,"scan_half")
            self.assertFalse(policy.raiding)

    def test_zone_fit_allows_nonparallel_edges_and_requires_entry_evidence(self):
        x, y = np.arange(.20,1.46,.015), np.arange(-.75,.76,.015)
        forward, lateral = np.meshgrid(x,y)
        valid = np.ones_like(forward,dtype=bool)
        fitter = ZoneQuads(x,y,valid)
        mask = np.ones_like(forward,dtype=np.uint8)
        trapezoid = np.array(((.56,-.23),(.62,.39),(.94,.28),(1.00,-.16)))
        mask[(forward>=.58)&(forward<=.96)&((lateral<-.16)|(lateral>.32))] = 4
        mask[fitter.raster(trapezoid)] = 2
        fit = fitter.fit(mask,2,4,math.pi,True)
        self.assertEqual(len(fit.goal),4)
        for point in trapezoid:
            self.assertLess(np.min(np.linalg.norm(fit.goal-point,axis=1)),.025)
        np.testing.assert_allclose(fit.entry.mean(axis=0),[.59,.08],atol=.025)
        mask[mask==1] = 0
        self.assertIsNone(fitter.fit(mask,2,4,math.pi,True).entry)

    def test_diagram_opening_advances_then_turns_left_once_before_search(self):
        with patch.object(orbit_policy, "OrbitVision") as vision:
            target = disk(10, .65)
            vision.return_value.inspect.return_value = ((), {}, {}, (), None)
            policy = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 230})
            rgb = np.zeros((480, 640, 3), np.uint8)

            def act(time, yaw=0., rate=0., reset=0):
                return policy.act(dict(time_s=time, image_time_s=time, rgb=rgb, reset_id=reset,
                                       yaw_from_start_rad=yaw, gyro_z_rad_s=rate))["motor_pwm"]

            first = act(0.)
            self.assertTrue(all(value > 0 for value in first))
            self.assertEqual(act(4.9), first)
            turn = act(5.)
            self.assertEqual(policy.phase, "opening_left")
            self.assertEqual(turn, flow_policy.motor_action((0., 0.), 2.70)["motor_pwm"])
            vision.return_value.inspect.return_value = ((target,), {}, {}, (), None)
            act(5.5, math.pi / 2, .5)
            self.assertEqual(policy.phase, "opening_left")
            self.assertIsNone(policy.lock)
            act(5.6, math.pi / 2)
            self.assertEqual(policy.phase, "approach")
            self.assertIs(policy.lock, target)
            act(10., reset=1)
            self.assertEqual(policy.phase, "approach")

    def test_learned_home_exclusion_needs_two_views_and_own_team(self):
        vision = HomeZoneVision.__new__(HomeZoneVision)
        vision.floor_x = np.arange(.20, 1.46, .015)
        vision.floor_y = np.arange(-.75, .76, .015)
        shape = (len(vision.floor_y), len(vision.floor_x))
        vision.valid = np.ones(shape, bool)
        vision.heading = vision.previous_heading = 0.
        vision.previous_inside = ()
        visible = np.zeros(shape, np.uint8)
        visible[30:70, 20:50] = 1
        own, opponent, unknown = (disk(10, .61, team) for team in ("A", "B", None))
        uncertain_border = disk(5, .49, "A")
        for expected in ((), (own,)):
            vision._update_memberships((own, opponent, unknown, uncertain_border), visible, "A")
            self.assertEqual(vision.confirmed, expected)
        vision._update_memberships((own,), np.zeros_like(visible), "A")
        self.assertEqual(vision.confirmed, ())

    def test_learned_entrance_requires_visible_approach_ground(self):
        vision = HomeZoneVision.__new__(HomeZoneVision)
        vision.floor_x = np.arange(.20, 1.46, .015)
        vision.floor_y = np.arange(-.75, .76, .015)
        rows, cols = np.mgrid[:len(vision.floor_y), :len(vision.floor_x)]
        vision.floor_uv = np.stack((cols, rows), axis=-1)
        goal = (rows >= 30) & (rows < 70) & (cols >= 24) & (cols < 51)
        entry, line = vision._entrance(goal, cols < 24)
        self.assertAlmostEqual(entry[0], .56)
        self.assertAlmostEqual(entry[1], -.0075)
        self.assertEqual(line, [[24, 30], [24, 69]])
        self.assertEqual(vision._entrance(goal, np.zeros_like(goal)), (None, None))

    def test_diagram_leaves_home_before_lock_and_excludes_home_goal_disks(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 230})
            own_goal = disk(10, .48)
            playable = disk(5, .65)
            instance.disks = (own_goal, playable)
            instance.in_goals = {"A": (own_goal,)}
            instance._start_search(5., math.pi, leaving_home=True)
            direction = instance.search_direction
            instance._search(5.2, math.pi + direction * 1.5, 0., playable)
            self.assertEqual(instance.phase, "leave_home")
            self.assertIsNone(instance.lock)
            self.assertIsNone(instance._candidate(math.pi))
            outbound = math.pi + direction * 1.65
            self.assertIs(instance._candidate(outbound), playable)
            instance._search(5.4, outbound, 0., instance._candidate(outbound))
            self.assertEqual(instance.phase, "approach")
            self.assertIs(instance.lock, playable)

    def test_diagram_half_scan_and_forward_search_edging(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 230})
            instance._start_search(0., 0.)
            direction = instance.search_direction
            for i in range(1, 5):
                instance._search(i / 2, direction * i * .8, 0., None)
            self.assertEqual(instance.phase, "face_zero")
            instance._search(3., 0., 0., None)
            self.assertEqual(instance.phase, "advance")
            instance._search(4.9, 0., 0., None)
            self.assertEqual(instance.phase, "advance")
            instance._search(5., 0., 0., None)
            self.assertEqual(instance.phase, "scan_full")

    def test_diagram_changes_targets_on_approach_and_uses_side_route_in_enemy_zone(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = flow_policy.Policy({"side": "A", "camera": {}})
            instance.vision._piece_center.side_effect = lambda piece: (piece.forward, piece.lateral)
            first, next_target = disk(1, .6), disk(10, .35)
            instance.in_goals = {"B": (next_target,)}
            instance.goals = {}
            instance._start_search(0., 0.)
            instance._search(0., 0., 0., first)
            self.assertIs(instance.lock, first)
            instance.disks = (first, next_target)
            instance._approach(.2, 0., 0., fresh=True)
            self.assertIs(instance.lock, next_target)
            self.assertEqual(instance.phase, "side_extract")
            self.assertEqual(instance.extract_reason, "opponent_goal")

    def test_diagram_routes_near_wall_targets_to_extraction_and_open_targets_to_orbit(self):
        for wall, expected in ((.51, "side_extract"), (.95, "orbit_home"), (None, "orbit_home")):
            with self.subTest(wall=wall), patch.object(orbit_policy, "OrbitVision"):
                policy = flow_policy.Policy({"side": "A", "camera": {}})
                target = disk(10, .35)
                policy.goals, policy.in_goals = {}, {}
                policy.vision.wall_offsets.return_value = {(0, 1): wall} if wall else {}
                policy._start_search(0., 0.)
                policy._search(0., 0., 0., target)
                self.assertEqual(policy.phase, expected)
                if expected == "side_extract":
                    self.assertEqual(policy.extract_reason, "rear_space")

    def test_side_extraction_approaches_then_commands_a_stationary_home_turn(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        target = disk(10, .30)
        policy.goals, policy.in_goals = {}, {}
        policy.vision.wall_offsets.return_value = {(0, 1): .25}
        policy._begin_side_extract(target, 0., 0., {}, "rear_space")
        policy.extract_push_since = 0.
        yaw = policy.push_yaw
        policy.last_seen = .5
        drive = policy._side_extract(.5, yaw, 0., True, False, None)
        self.assertEqual(len(set(drive["motor_pwm"])), 1)
        policy.last_seen = 1.2
        drive = policy._side_extract(1.2, yaw, 0., True, False, None)
        self.assertGreater(sum(drive["motor_pwm"]), 0)
        self.assertGreater(len(set(drive["motor_pwm"])), 1)
        policy.vision.wall_offsets.return_value = {(0, 1): .70}
        policy.last_seen = 1.4
        policy._side_extract(1.4, yaw, 0., True, False, None)
        self.assertEqual(policy.phase, "side_extract")
        policy.last_seen = 1.6
        turn = policy._side_extract(1.6, yaw, 0., True, False, None)["motor_pwm"]
        self.assertEqual(policy.phase, "face_home")
        self.assertEqual(sum(turn), 0)
        self.assertTrue(any(turn))
        self.assertIs(policy.lock, target)

    def test_opponent_goal_sweep_ranks_the_side_with_more_opponent_points(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        target = disk(10, .40)
        north = Disk(.42, .12, (340., 290.), "B", 2)
        south = Disk(.41, -.12, (260., 290.), "B", 10)
        policy.goals = {}
        policy.in_goals = {"B": (target, north, south)}
        policy.vision._piece_center.side_effect = lambda piece: (piece.forward, piece.lateral)
        policy._begin_side_extract(target, 0., 0., {(0, 1): .61}, "opponent_goal")
        self.assertEqual(policy.push_yaw, -math.pi / 2)

    def test_opponent_goal_sweep_waits_for_blade_clear_after_losing_original_target(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals, policy.in_goals = {}, {}
        policy._begin_side_extract(disk(10, .40), 0., 0., {}, "opponent_goal")
        policy.extract_push_since = 1.
        policy.lock = None
        policy.vision.opponent_paint_bounds = (None, None, None)
        direction = 1 if policy.push_yaw > 0. else -1
        policy.vision.wall_offsets.return_value = {(1, direction): .81}
        first = policy._side_extract(2.5, policy.push_yaw, 0., True, True, None)
        self.assertEqual(len(set(first["motor_pwm"])), 1)
        self.assertGreater(sum(first["motor_pwm"]), 0)
        self.assertIsNone(policy.extract_inward_since)
        policy.vision.wall_offsets.return_value = {(1, direction): .76}
        policy._side_extract(2.7, policy.push_yaw, 0., True, False, None)
        self.assertIsNone(policy.extract_inward_since)
        policy._side_extract(2.9, policy.push_yaw, 0., True, False, None)
        self.assertEqual(policy.extract_inward_since, 2.9)
        result = policy._side_extract(5., math.pi, 0., True, False, None)
        self.assertEqual(policy.phase, "push_back")
        self.assertGreater(sum(result["motor_pwm"]), 0)
        self.assertTrue(policy.home_near)
        self.assertIsNone(policy.lock)

    def test_opponent_goal_sweep_wait_expiry_backs_off_on_side_heading(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals, policy.in_goals = {}, {}
        policy._begin_side_extract(disk(10, .40), 0., 0., {}, "opponent_goal")
        policy.extract_push_since = 1.
        policy.vision.opponent_paint_bounds = (None, None, None)
        policy.vision.wall_offsets.return_value = {}
        backoff = policy._side_extract(6.3, policy.push_yaw, 0., True, False, None)
        self.assertIsNone(policy.extract_inward_since)
        self.assertEqual(len(set(backoff["motor_pwm"])), 1)
        self.assertLess(sum(backoff["motor_pwm"]), 0)

    def test_opponent_goal_sweep_can_confirm_clear_on_next_frame_at_straight_limit(self):
        for next_frame_clear in (True, False):
            with self.subTest(next_frame_clear=next_frame_clear), patch.object(orbit_policy, "OrbitVision"):
                policy = flow_policy.Policy({"side": "A", "camera": {}})
                policy.goals, policy.in_goals = {}, {}
                policy._begin_side_extract(disk(10, .40), 0., 0., {}, "opponent_goal")
                policy.extract_push_since = 1.
                at_limit = 1. + flow_policy.GOAL_SWEEP_STRAIGHT_LIMIT_S
                with patch.object(policy, "_goal_sweep_blade_clear", side_effect=(True, next_frame_clear)):
                    pending = policy._sweep_opponent_goal(at_limit, policy.push_yaw, 0., True)
                    self.assertGreater(sum(pending["motor_pwm"]), 0)
                    self.assertIsNone(policy.extract_inward_since)
                    policy._sweep_opponent_goal(at_limit + .2, policy.push_yaw, 0., True)
                if next_frame_clear:
                    self.assertEqual(policy.extract_inward_since, at_limit + .2)
                else:
                    self.assertEqual(policy.extract_backoff_since, at_limit + .2)

    def test_edge_reacquires_original_target_for_home_orbit(self):
        for reason, wall_side in (("upper_boundary", 1), ("lower_boundary", -1)):
            with self.subTest(reason=reason):
                with patch.object(orbit_policy, "OrbitVision"):
                    policy = flow_policy.Policy({"side": "A", "camera": {}})
                policy.goals = {}
                target = disk(5, .3)
                policy._route_side_extract(target, 0., 0., {(1, wall_side): .25}, reason)
                self.assertEqual(policy.extract_step, "edge_approach")
                policy.edge_heading = 0.
                policy.push_yaw = -wall_side * math.pi / 2
                policy.extract_step = "edge_turn"
                policy.edge_since = 0.
                self.assertEqual(policy._extract_edge(.3, 0., 0., False),
                                 motor_action((0., 0.), -wall_side * flow_policy.EDGE_TURN_RAD_S))
                self.assertGreater(sum(policy._extract_edge(2., policy.push_yaw, 0., False)["motor_pwm"]), 0)
                self.assertEqual(policy._extract_edge(3.2, policy.push_yaw, 0., False)["motor_pwm"], [0] * 4)
                self.assertEqual((policy.phase, policy.extract_step), ("side_extract", "edge_relock"))
                self.assertIs(policy.lock, target)
                candidate = Disk(.30, wall_side * .087, (313., 275.), "A", None)
                policy.disks = (Disk(.308, wall_side * .087, (330., 275.), "B", 5), candidate)
                self.assertEqual(policy._extract_edge(4.4, policy.push_yaw, 0., True)["motor_pwm"], [0] * 4)
                self.assertEqual(policy.phase, "orbit_home")
                self.assertIs(policy.lock, candidate)
                self.assertEqual(policy.target_points, 5)

    def test_opponent_start_arc_mirrors_approach_and_hands_off_to_forward_push(self):
        for team, north in (("A", 1), ("B", -1)):
            for reason, direction in zip(flow_policy.OPPONENT_START_ARC_ROUTES, (north, -north), strict=True):
                with self.subTest(team=team, reason=reason):
                    self._check_opponent_start_arc(team, reason, direction)

    def _check_opponent_start_arc(self, team, reason, direction):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": team, "camera": {}})
            policy.goals = {}
            target = disk(5, .30)
            policy._route_side_extract(target, 0., 0., {}, reason)
            self.assertEqual(policy.extract_step, "end_arc_stage")
            policy.vision._piece_center.return_value = (.45, .22 * direction)
            policy.vision.wall_offsets.return_value = {(0, 1): .55}
            policy._extract_edge(.1, 0., 0., True)
            self.assertAlmostEqual(policy.edge_heading, direction * math.pi / 2)
            policy.extract_step = "edge_push"
            policy.edge_piece_wall = .06
            policy.edge_since = 0.
            short_push = policy._extract_edge(.4, policy.push_yaw, 0., False)
            self.assertTrue(all(pwm > 0 for pwm in short_push["motor_pwm"]))
            direct = policy._extract_edge(2.2, policy.push_yaw, 0., False)
            self.assertTrue(all(pwm > 0 for pwm in direct["motor_pwm"]))
            self.assertEqual(policy.phase, "push_back")
            self.assertTrue(policy.home_near)
            self.assertIs(policy.lock, target)
            self.assertEqual(policy.target_points, 5)

    def test_upper_start_extraction_turns_in_place_before_pushing(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        target = Disk(.25, 0., (300., 270.), "A", 5)
        south = -math.pi / 2
        policy.goals = {"A": Goal("A", .70, 0.)}
        policy.in_goals = {}
        policy.vision.start_strip_disks = (target,)
        policy.vision.start_half_from_goal.side_effect = (
            lambda disk, yaw, view, north: "upper" if yaw < 0 else "lower")
        self.assertEqual(policy._start_half(target, south, "A", {}), "upper")
        self.assertEqual(policy._start_half(target, -south, "A", {}), "lower")

        clockwise_of_goal = south - .7
        policy.vision._piece_center.return_value = (.533, 0.)
        policy.vision.wall_offsets.return_value = {(0, -1): .80}
        policy._begin_start_strip_extract(target, 0., clockwise_of_goal, "own_upper_start")
        drive = policy._extract_own_start_strip(.1, clockwise_of_goal, 0., True)
        self.assertEqual(policy.extract_step, "stage")
        line = policy.extract_line
        self.assertEqual(line[0], clockwise_of_goal)
        self.assertTrue(all(pwm > 0 for pwm in drive["motor_pwm"]))
        self.assertEqual(len(set(drive["motor_pwm"])), 1)
        # Losing the near-range box does not change the fixed segment.
        policy.vision.start_strip_disks = ()
        self.assertEqual(policy._extract_own_start_strip(.8, clockwise_of_goal, 0., True), drive)
        self.assertEqual(policy.extract_line, line)
        policy.vision.wall_offsets.return_value = {(0, -1): line[3]}
        settle = policy._extract_own_start_strip(1., clockwise_of_goal, 0., True)
        self.assertEqual((policy.phase, policy.extract_step), ("side_extract", "turn"))
        self.assertEqual(settle["motor_pwm"], [0, 0, 0, 0])
        turn = policy._extract_own_start_strip(1.23, clockwise_of_goal, 0., False)
        self.assertEqual(turn, motor_action((0., 0.), 1.3))
        self.assertEqual(sum(turn["motor_pwm"]), 0)
        policy.vision.own_end_range = .20
        policy.vision.own_goal_far_range = .65
        push = policy._extract_own_start_strip(1.5, south, 0., True)
        self.assertEqual(policy.extract_step, "push")
        self.assertTrue(all(pwm > 0 for pwm in push["motor_pwm"]))

    def test_lower_start_mirrors_turn_goal_depth_and_exit_heading(self):
        for team, direction in (("A", -1), ("B", 1)):
            with self.subTest(team=team):
                with patch.object(orbit_policy, "OrbitVision"):
                    policy = flow_policy.Policy({"side": team, "camera": {}})
                policy.goals = {}
                target = disk(5, .3)
                home_push = -direction * math.pi / 2
                heading = home_push - direction * .7
                policy._route_side_extract(target, 0., heading, {}, "own_lower_start")
                self.assertIs(policy.lock, target)
                self.assertEqual(policy.extract_deadline, 15.)
                self.assertAlmostEqual(policy.push_yaw, home_push)

                policy.extract_step = "turn"
                policy.extract_turn_since = 0.
                turn = policy._extract_own_start_strip(.23, heading, 0., False)
                self.assertEqual(turn, motor_action((0., 0.), direction * flow_policy.LOWER_START_TURN_RAD_S))

                policy.vision.own_end_range = .20
                policy.vision.own_goal_far_range = .44
                policy.vision.own_lower_goal_far_range = .65
                push = policy._extract_own_start_strip(1.5, home_push, 0., True)
                self.assertEqual(policy.extract_step, "push")
                self.assertGreater(sum(push["motor_pwm"]), 0)

                policy.extract_step = "back_off"
                policy.extract_backoff_since = 2.
                policy._extract_own_start_strip(3.1, home_push, 0., False)
                self.assertEqual(policy.phase, "leave_home")
                self.assertEqual(policy.search_direction, direction)

    def test_known_start_strip_with_unknown_half_enters_side_extract_without_orbiting(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        target = disk(5, .32)
        policy.vision.start_strip_disks = (target,)
        policy.vision.start_box_evidence.return_value = None
        policy.vision.start_half_from_goal.return_value = None
        policy.vision.wall_offsets.return_value = {(1, -1): .12}
        policy.goals, policy.in_goals = {}, {}
        policy.disks = (target,)
        policy._start_search(0., 0.)
        policy._search(0., 0., 0., target)
        self.assertEqual((policy.phase, policy.extract_reason), ("side_extract", "own_start_unknown"))
        self.assertEqual(policy.extract_scan_direction, -1)

        policy.last_seen = .2
        look = policy._side_extract(.2, 0., 0., True, False, None)
        self.assertEqual(sum(look["motor_pwm"]), 0)
        self.assertTrue(any(look["motor_pwm"]))
        self.assertEqual(policy.phase, "side_extract")

        policy.last_seen = .4
        policy.vision.start_box_evidence.return_value = False
        policy._side_extract(.4, 0., 0., True, False, None)
        self.assertEqual(policy.extract_reason, "own_start_unknown")
        policy.last_seen = .6
        policy._side_extract(.6, 0., 0., True, False, None)
        self.assertEqual((policy.phase, policy.extract_reason, policy.extract_step),
                         ("side_extract", "own_upper_start", "stage"))

    def test_opponent_start_box_respects_the_opponents_side(self):
        target = disk(5, .50)
        for team, half in (("A", "upper"), ("B", "lower")):
            with self.subTest(team=team), patch.object(orbit_policy, "OrbitVision"):
                policy = flow_policy.Policy({"side": team, "camera": {}})
                policy.vision.start_box_evidence.return_value = True
                policy.vision.start_half_from_goal.return_value = None
                self.assertEqual(policy._start_half(target, 0., policy.opponent, {}), half)
                policy.vision.start_half_from_goal.return_value = "lower" if half == "upper" else "upper"
                self.assertIsNone(policy._start_half(target, 0., policy.opponent, {}))
                policy.vision.start_box_evidence.return_value = False
                self.assertEqual(policy._start_half(target, 0., policy.opponent, {}),
                                 policy.vision.start_half_from_goal.return_value)
                policy.vision.start_half_from_goal.return_value = None
                self.assertIsNone(policy._start_half(target, 0., policy.opponent, {}))

    def test_opponent_end_look_uses_two_observations_and_returns_to_locked_piece(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        target = disk(5, .60)
        policy.goals, policy.in_goals = {}, {}
        policy.vision.opponent_zone_by_disk = {target: "end_unknown"}
        policy.vision.start_strip_disks = policy.vision.opponent_start_disks = ()
        policy._start_search(0., 0.)
        reason = policy._boundary_reason(target, 0., {})
        self.assertEqual(reason, "opponent_end_unknown")
        policy._route_side_extract(target, 0., 0., {}, reason)
        deadline = policy.extract_deadline
        self.assertEqual(deadline, flow_policy.START_STRIP_EXTRACT_TIMEOUT_S)
        policy.vision.opponent_region_after_look.return_value = "upper"

        look = policy._side_extract(.2, .4, 0., True, False, None)
        self.assertEqual(sum(look["motor_pwm"]), 0)
        self.assertIsNone(policy.extract_scan_half)
        policy._side_extract(.4, .6, 0., True, False, None)
        self.assertEqual(policy.extract_scan_half, "upper")
        self.assertEqual(policy.extract_reason, "opponent_end_unknown")
        policy.last_seen = .8
        policy._side_extract(.8, 0., 0., True, False, None)
        self.assertEqual((policy.phase, policy.extract_reason), ("side_extract", "opponent_upper_start"))
        self.assertIs(policy.lock, target)
        self.assertEqual(policy.extract_deadline, deadline)

    def test_opponent_end_near_check_can_reacquire_without_a_far_box(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy._start_search(0., 0.)
        policy.disks, policy.goals, policy.in_goals = (), {}, {}
        policy.vision.opponent_front_range = .85
        policy.vision.opponent_front_ahead = True
        self.assertEqual(policy._seek_target(0., 0., 0., True), flow_policy.STOP)
        self.assertEqual((policy.phase, policy.extract_reason), ("side_extract", "opponent_near_check"))
        self.assertIsNone(policy.lock)
        self.assertGreater(sum(policy._opponent_near_check(.1, 0., 0., False)["motor_pwm"]), 0)
        target = disk(5, .56)
        policy.disks = (target,)
        policy.vision._piece_center.return_value = (.59, 0.)
        policy._opponent_near_check(.2, 0., 0., True)
        self.assertIsNone(policy.lock)
        self.assertEqual(policy._opponent_near_check(.4, 0., 0., True), flow_policy.STOP)
        self.assertIs(policy.lock, target)
        policy.vision.opponent_zone_by_disk = {target: "end_unknown"}
        policy.vision.start_strip_disks = policy.vision.opponent_start_disks = ()
        policy.last_seen = .6
        self.assertEqual(policy._opponent_near_check(.6, 0., 0., True), flow_policy.STOP)
        self.assertEqual(policy.extract_reason, "opponent_end_unknown")

    def test_unresolved_start_half_moves_closer_then_uses_bounded_fallback(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        target = disk(5, .55)
        policy.goals, policy.in_goals = {}, {}
        policy.vision.opponent_start_disks = ()
        policy.vision.opponent_zone_by_disk = {target: "end_unknown"}
        policy.vision.opponent_region_after_look.return_value = None
        policy.vision._piece_center.return_value = (.58, 0.)
        policy.vision.wall_offsets.return_value = {}
        policy._begin_side_extract(target, 0., 0., {}, "opponent_end_unknown")
        deadline = policy.extract_deadline

        policy.last_seen = 3.6
        close_in = policy._side_extract(3.6, 0., 0., True, False, None)
        self.assertGreater(sum(close_in["motor_pwm"]), 0)
        self.assertEqual(policy.extract_reason, "opponent_end_unknown")

        policy.vision._piece_center.return_value = (.43, 0.)
        policy.last_seen = 4.2
        self.assertEqual(policy._side_extract(4.2, 0., 0., True, False, None), flow_policy.STOP)
        policy.last_seen = 4.7
        policy._side_extract(4.7, 0., 0., True, False, None)
        self.assertEqual(policy.extract_reason, "rear_space")
        self.assertIs(policy.lock, target)
        self.assertEqual(policy.extract_deadline, deadline)

    def test_lost_target_after_start_half_look_resumes_active_search(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals, policy.in_goals = {}, {}
        target = disk(5, .55)
        policy.vision.opponent_region_after_look.return_value = None
        policy._begin_side_extract(target, 0., 0., {}, "opponent_end_unknown")
        policy._side_extract(4.5, .3, 0., False, False, None)
        policy._side_extract(5.5, 0., 0., False, False, None)
        action = policy._side_extract(6., 0., 0., False, False, None)
        self.assertEqual(policy.phase, "scan_half")
        self.assertTrue(any(action["motor_pwm"]))

    def test_scan_heading_timeout_exits_without_watchdog_recovery(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy._start_search(0., 1.)
        policy._search(5.1, 1., 0., None)
        self.assertEqual(policy.phase, "face_zero")
        action = policy._search(10.2, 1., 0., None)
        self.assertEqual(policy.phase, "scan_full")
        self.assertTrue(any(action["motor_pwm"]))

    def test_own_start_with_fresh_target_but_no_region_evidence_retries_once(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals = {}
        target = disk(5, .55)
        policy.vision.wall_offsets.return_value = {}
        policy.vision.own_end_range = None
        policy.vision.start_strip_disks = ()
        policy.vision.start_zone_by_disk = {target: "unknown"}
        policy._begin_start_strip_extract(target, 0., 0., "own_upper_start")
        self.assertEqual(policy._extract_own_start_strip(0., 0., 0., True), flow_policy.STOP)
        policy.last_seen = .8
        backoff = policy._extract_own_start_strip(.8, 0., 0., True)
        self.assertEqual(policy.extract_step, "reacquire")
        self.assertLess(sum(backoff["motor_pwm"]), 0)

    def test_edge_without_wall_evidence_leaves_instead_of_waiting_full_deadline(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals = {}
        target = disk(5, .55)
        policy.vision.wall_offsets.return_value = {}
        policy.vision._piece_center.return_value = (.58, 0.)
        policy._begin_side_extract(target, 0., 0., {}, "upper_boundary")
        self.assertEqual(policy._extract_edge(0., 0., 0., True), flow_policy.STOP)
        policy.last_seen = .8
        action = policy._extract_edge(.8, 0., 0., True)
        self.assertEqual(policy.phase, "scan_half")
        self.assertTrue(any(action["motor_pwm"]))

    def test_upper_start_side_wall_preserves_the_end_wall_stop(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals = {}
        heading = 3 * math.pi / 4
        policy._begin_start_strip_extract(disk(5, .3), 0., heading, "own_upper_start")
        along_x, along_y = math.cos(heading), math.sin(heading)
        policy.extract_line = (heading, along_x, along_y, .50)
        policy.vision.own_end_range = .60
        policy.vision.wall_offsets.return_value = {(1, 1): .35}
        approach = policy._extract_own_start_strip(1., heading, 0., True)
        self.assertGreater(sum(approach["motor_pwm"]), 0)
        self.assertAlmostEqual(policy.extract_side_target, .25)

        policy.vision.own_end_range = None
        policy.vision.wall_offsets.return_value = {(1, 1): .25}
        stop = policy._extract_own_start_strip(1.4, heading, 0., True)
        self.assertEqual(stop["motor_pwm"], [0, 0, 0, 0])
        self.assertEqual(policy.extract_step, "turn")

    def test_upper_start_without_straight_clearance_keeps_lock_for_corner_sweep(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals = {}
        heading = 3.029
        target = disk(5, .62)
        policy.vision.start_strip_disks = (target,)
        policy.vision._piece_center.return_value = (.662, -.001)
        policy.vision.wall_offsets.return_value = {(0, -1): .70, (1, 1): .126}
        policy._begin_start_strip_extract(target, 0., heading, "own_upper_start")

        command = policy._extract_own_start_strip(.1, heading, 0., True)

        self.assertEqual((policy.phase, policy.extract_step), ("side_extract", "hook_approach"))
        self.assertIs(policy.lock, target)
        self.assertEqual(policy.extract_deadline, 15.)
        self.assertLess(policy.extract_hook_shift, 0.)
        self.assertTrue(any(command["motor_pwm"]))

    def test_upper_start_retries_missing_ranges_once_with_original_deadline(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals = {}
        target = disk(5, .3)
        heading = math.pi
        policy._begin_start_strip_extract(target, 0., heading, "own_upper_start")
        policy.extract_line = (heading, -1., 0., None)
        policy.vision.own_end_range = None
        reverse = policy._extract_own_start_strip(1., heading, 0., True)
        self.assertLess(sum(reverse["motor_pwm"]), 0)
        self.assertEqual(policy.extract_step, "reacquire")

        policy.vision.start_strip_disks = ()
        policy.last_seen = 1.69
        policy.vision.start_zone_by_disk = {target: "outside"}
        policy._extract_own_start_strip(1.69, heading, 0., True)
        self.assertEqual(policy.extract_step, "reacquire")

        policy.last_seen = 1.7
        policy.vision.start_zone_by_disk = {target: "unknown"}
        policy._extract_own_start_strip(1.7, heading, 0., True)
        self.assertEqual(policy.extract_step, "stage")
        self.assertIs(policy.lock, target)
        self.assertEqual(policy.extract_deadline, 15.)

        policy.vision._piece_center.return_value = (.32, 0.)
        policy.vision.wall_offsets.return_value = {}
        resumed = policy._extract_own_start_strip(1.8, heading, 0., True)
        self.assertGreater(sum(resumed["motor_pwm"]), 0)

        policy.extract_line = (heading, -1., 0., None)
        stop = policy._extract_own_start_strip(2.5, heading, 0., True)
        self.assertEqual(stop["motor_pwm"], [0, 0, 0, 0])
        self.assertEqual(policy.phase, "leave_home")

    def test_upper_start_recovered_approach_turns_only_with_recent_near_stop_reference(self):
        cases = ((.04, .4, "turn"), (.10, .4, None), (.04, .6, None))
        for remaining, reference_age, step in cases:
            with self.subTest(remaining=remaining, reference_age=reference_age):
                with patch.object(orbit_policy, "OrbitVision"):
                    policy = flow_policy.Policy({"side": "A", "camera": {}})
                heading = math.pi
                target = disk(5, .3)
                policy.goals = {}
                policy._begin_start_strip_extract(target, 0., heading, "own_upper_start")
                policy.extract_retried = True
                policy.extract_line = (heading, -1., 0., .20)
                policy.extract_line_wall = .20 + remaining
                policy.extract_line_seen = 2. - reference_age
                policy.vision.own_end_range = None
                policy.vision.wall_offsets.return_value = {}

                command = policy._extract_own_start_strip(2., heading, 0., True)

                self.assertEqual(command["motor_pwm"], [0, 0, 0, 0])
                if step == "turn":
                    self.assertEqual((policy.phase, policy.extract_step), ("side_extract", step))
                    self.assertIs(policy.lock, target)
                else:
                    self.assertEqual(policy.phase, "leave_home")

    def test_upper_start_centers_during_push_and_reverses_before_leaving(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals = {}
        south = -math.pi / 2
        policy._begin_start_strip_extract(disk(5, .3), 0., south, "own_upper_start")
        policy.extract_step = "push"
        policy.extract_push_since = 1.
        policy.vision.own_end_range = .40
        policy.vision.own_goal_far_range = None
        shift = policy._extract_own_start_strip(1.1, south, 0., True)["motor_pwm"]
        self.assertEqual(sum(shift), 0)
        self.assertGreater(shift[0]+shift[3], shift[1]+shift[2])
        policy.vision.own_goal_far_range = .65
        drive = policy._extract_own_start_strip(1.2, south, 0., True)["motor_pwm"]
        self.assertGreater(sum(drive), 0)
        self.assertGreater(drive[0]+drive[3], drive[1]+drive[2])

        policy.vision.own_end_range = .20
        policy.vision.own_goal_far_range = .44
        reverse = policy._extract_own_start_strip(2., south, 0., True)["motor_pwm"]
        self.assertEqual(policy.extract_step, "back_off")
        self.assertLess(reverse[0], 0)
        self.assertEqual(len(set(reverse)), 1)
        stop = policy._extract_own_start_strip(3., south, 0., False)
        self.assertEqual(stop["motor_pwm"], [0, 0, 0, 0])
        self.assertEqual(policy.phase, "side_extract")
        policy._extract_own_start_strip(3.1, south, 0., False)
        self.assertEqual(policy.phase, "leave_home")

    def test_push_back_uses_home_strip_and_side_wall_to_search_inward(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals = {}
        policy.vision.home_strip_ahead = True
        for side in (-1, 1):
            policy.vision.wall_offsets.return_value = {(0, -1): .23, (1, side): .30}
            forward, lateral = policy._find_home_entry(math.pi)
            self.assertEqual(forward, 0.)
            self.assertAlmostEqual(side*lateral, flow_policy.RETURN_CENTER_MAX_M_S)
        policy.vision.wall_offsets.return_value = {(0, -1): .23}
        self.assertIsNone(policy._find_home_entry(math.pi))

    def test_push_back_looks_for_hidden_wall_then_drives_diagonally_at_home_heading(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy._start_home_push(0.)
        policy.goals = {}
        policy.vision.home_strip_ahead = True
        policy.vision.wall_offsets.return_value = {(0, -1): .60}
        turn = policy._look_for_home_wall(1., math.pi, 0., True)["motor_pwm"]
        self.assertEqual(sum(turn), 0)
        self.assertTrue(any(turn))
        self.assertEqual(policy.phase, "push_back")

        policy.vision.wall_offsets.return_value = {(1, -1): .23}
        turn_home = policy._look_for_home_wall(1.4, math.pi + .4, 0., True)["motor_pwm"]
        self.assertLess(turn_home[0] * turn[0], 0)
        policy.vision.wall_offsets.return_value = {(0, -1): .60}
        self.assertIsNone(policy._look_for_home_wall(1.7, math.pi, 0., True))
        policy.now = 1.7
        forward, lateral = policy._find_home_entry(math.pi)
        self.assertGreater(forward, 0.)
        self.assertAlmostEqual(lateral, -flow_policy.RETURN_CENTER_MAX_M_S)

    def test_push_back_steers_from_either_side_line_before_seeing_the_end_zone(self):
        for team in ("A", "B"):
            with self.subTest(team=team), patch.object(orbit_policy, "OrbitVision"):
                policy = flow_policy.Policy({"side": team, "camera": {}})
                policy.goals = {}
                policy.vision.home_strip_ahead = False
                for side in (-1, 1):
                    policy.vision.wall_offsets.return_value = {(1, side): .58}
                    forward, lateral = policy._find_home_entry(math.pi)
                    self.assertGreater(forward, 0.)
                    self.assertGreater(side*lateral, 0.)

    def test_push_back_projects_strip_and_goal_observations_into_home_heading(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.vision.wall_offsets.return_value = {}
        policy.goals = {}
        policy.vision.own_goal_far_range = .52
        self.assertGreater(policy._find_home_entry(math.pi)[1], 0.)
        policy.vision.own_goal_far_range = None
        policy.goals = {"A": Goal("A", 1.10, -.28)}
        forward, lateral = policy._find_home_entry(math.pi)
        self.assertGreater(forward, 0.)
        self.assertLess(lateral, 0.)

    def test_push_home_reduces_forward_speed_for_lateral_centering(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.phase = "push_home"
        policy.goals = {"A": Goal("A", .26, .13)}
        lateral = policy._home_alignment(0.)
        self.assertGreater(lateral, .085)
        self.assertLess(policy._home_speed(.28, lateral), .18)
        policy.goals = {"A": Goal("A", .26, .02)}
        lateral = policy._home_alignment(.08)
        self.assertEqual(lateral, 0.)
        self.assertEqual(policy._home_speed(.28, lateral), .28)

    def test_diagram_switch_limit_and_relock_after_loss(self):
        with patch.object(orbit_policy, "OrbitVision") as vision:
            instance = flow_policy.Policy({"side": "A", "camera": {}})
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        first, second, third, fourth = (disk(1, x) for x in (.48, .68, .88, 1.15))

        def act(now, *disks):
            vision.return_value.inspect.return_value = (disks, {}, {}, (), None)
            return instance.act(dict(time_s=now, image_time_s=now, rgb=image, reset_id=0,
                                     yaw_from_start_rad=0., gyro_z_rad_s=0.))

        instance.reset_id, instance.stamp = 0, None
        instance._start_search(0., 0.)
        act(0., first)
        self.assertEqual(instance.target_switches, 0)
        act(.2, first, second)
        act(.4, second, third)
        updated = disk(1, .92)
        act(.6, updated, fourth)
        self.assertIs(instance.lock, updated)
        self.assertEqual(instance.target_switches, 2)
        act(.8, fourth)
        self.assertIs(instance.lock, updated)
        act(1.2, fourth)
        self.assertEqual(instance.phase, "scan_half")
        self.assertIsNone(instance.lock)
        act(1.4, fourth)
        self.assertEqual(instance.phase, "approach")
        self.assertIs(instance.lock, fourth)
        self.assertEqual(instance.target_switches, 0)
        fifth = disk(1, 1.36)
        act(1.6, fourth, fifth)
        self.assertIs(instance.lock, fifth)
        self.assertEqual(instance.target_switches, 1)

    def test_approach_tracks_unique_close_piece_despite_face_value_flicker(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        first = disk(5, .685)
        policy._set_approach_target(first, 60.6, math.radians(50.9))

        corrected = Disk(.649, .004, first.pixel, "A", 2)
        policy.disks = (corrected, disk(5, .99))
        self.assertIs(policy._reassociate(60.8, math.radians(52.5)), corrected)
        self.assertEqual(policy.last_seen, 60.8)

        recovered = Disk(.615, -.006, first.pixel, "A", 2)
        policy.disks = (recovered, disk(5, .95))
        self.assertIs(policy._reassociate(61., math.radians(53.4)), recovered)
        self.assertEqual(policy.last_seen, 61.)

        policy.disks = (disk(2, .60), disk(5, .63))
        self.assertIsNone(policy._reassociate(61.2, math.radians(53.4)))
        self.assertEqual(policy.last_seen, 61.)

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

    def test_flow_orbit_home_exits_on_two_angular_matches_outside_radius_band(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        target = disk(10, .25)
        policy._lock(target, 0., yaw=math.pi)
        for t, yaw, fresh in ((.2, math.pi, True), (.3, math.pi, False),
                              (.4, math.pi-.15, True), (.6, math.pi, True)):
            policy.last_seen = t
            policy._place(t, yaw, 0., fresh, False)
            self.assertEqual(policy.phase, "orbit_home")
        policy.last_seen = .8
        policy._place(.8, math.pi, 0., True, False)
        self.assertEqual(policy.phase, "push_back")

        policy._lock(target, 1., side_only=True, yaw=0.)
        for t in (1.2, 1.4):
            policy.last_seen = t
            policy._place(t, policy.push_yaw, 0., True, False)
        self.assertEqual(policy.phase, "orbit_side")

    def test_rear_clearance_does_not_interrupt_final_home_alignment(self):
        with patch.object(orbit_policy, "OrbitVision") as vision:
            for angle, expected in ((-154., "orbit_home"), (-100., "side_extract")):
                with self.subTest(angle=angle):
                    policy = flow_policy.Policy({"side": "A", "camera": {}})
                    target = disk(10, .30)
                    yaw = math.radians(angle)
                    policy.reset_id, policy.stamp = 0, None
                    policy._stalled = lambda *_: False
                    policy._lock(target, 0., yaw=yaw)
                    vision.return_value.inspect.return_value = ((target,), {}, {}, (), .82)
                    vision.return_value.wall_offsets.return_value = {(1, -1): .10}
                    for time_s, phase in ((.2, "orbit_home"), (.4, expected)):
                        policy.act(dict(time_s=time_s, image_time_s=time_s, reset_id=0,
                                        rgb=np.zeros((8, 8, 3), np.uint8),
                                        yaw_from_start_rad=yaw, gyro_z_rad_s=0.))
                        self.assertEqual(policy.phase, phase)
                    if expected == "side_extract":
                        self.assertEqual(policy.extract_reason, "rear_space")

    def test_requested_orbit_direction_beats_shortest_arc(self):
        target = disk(10, .31)
        ccw, _ = orbit_command(target, math.pi / 4, math.pi, direction=1)
        cw, _ = orbit_command(target, math.pi / 4, math.pi, direction=-1)
        self.assertLess(ccw[1], 0.)
        self.assertGreater(cw[1], 0.)

    def test_each_lock_draws_a_reproducible_direction(self):
        def headings(seed, side_only):
            instance = orbit_policy.Policy({"side": "A", "camera": {}, "random_seed": seed})
            values = []
            for time in range(12):
                instance._lock(disk(10, .31), time, side_only=side_only)
                values.append(instance.push_yaw if side_only else instance.orbit_direction)
            return values

        with patch.object(orbit_policy, "OrbitVision"):
            directions = headings(230, False)
            self.assertEqual(directions, headings(230, False))
            self.assertEqual(set(directions), {-1, 1})
            self.assertEqual(set(headings(230, True)), {-math.pi / 2, math.pi / 2})

    def test_deep_push_needs_a_forward_impact_window_near_home(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            instance.lock = disk(10, .23)
            instance.last_seen = 0.
            instance.disks, instance.in_goals = (), {}
            instance.goals, instance.wall = {}, .20
            instance._start_home_push(0.)
            instance.home_near = True
            instance.goals = {"A": Goal("A", .23, 0., .57)}
            pulse = [-2.5] * 3
            instance._push_home(.5, math.pi, 0., instance._braking_pulse(pulse))
            self.assertEqual(instance.phase, "deep_push")
            instance.goals = {}
            instance.goal_entry_seen = False
            instance.goal_seen_at = -math.inf
            instance._remember_command(motor_action((.15, 0.), 0.))
            instance._braking_pulse([0.] * 20)
            instance._push_home(.6, math.pi, 0., instance._braking_pulse(pulse))
            self.assertEqual(instance.phase, "deep_push")
            instance.goals = {"A": Goal("A", .23, 0., .57)}
            instance.wall = None
            instance.impact_samples.clear()
            instance._push_home(.7, math.pi, 0., instance._braking_pulse([0.] * 10))
            self.assertEqual(instance.phase, "deep_push")
            instance.goals = {}
            action = instance._push_home(.8, math.pi, 0., instance._braking_pulse(pulse))
            self.assertEqual(instance.phase, "retreat")
            self.assertEqual(instance.push_result["reason"], "accel_braking_pulse")
            self.assertEqual(instance.push_result["mean_m_s2"], -2.5)
            self.assertTrue(all(pwm < 0 for pwm in action["motor_pwm"]))

    def test_braking_pulse_ignores_startup_rejects_spikes_and_crosses_batches(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = flow_policy.Policy({"side": "A", "camera": {}})
        forward = motor_action((.16, .08), .3)
        for translation, turn in (((0., 0.), 0.), ((-.16, 0.), 0.), ((0., .16), 0.), ((0., 0.), 1.)):
            with self.subTest(translation=translation, turn=turn):
                instance._remember_command(motor_action(translation, turn))
                self.assertIsNone(instance._braking_pulse((-3.,) * 24))
                instance._remember_command(forward)
                self.assertIsNone(instance._braking_pulse((-3.,) * 20))
                self.assertIsNone(instance._braking_pulse((.1, .7, 1.7)))
                self.assertIsNone(instance._braking_pulse((0., -12., 0., 0.)))
                self.assertIsNone(instance._braking_pulse((-.8, -.5, .4)))
                self.assertIsNone(instance._braking_pulse((-2.,)))
                pulse = instance._braking_pulse((-3.,))
                self.assertEqual(pulse.mean_m_s2, (.4 - 2. - 3.) / 3)
                self.assertEqual(pulse.median_m_s2, -2.)

    def test_raid_waits_for_home_push_and_retreat_then_prioritizes_enemy_score(self):
        with patch.object(orbit_policy, "OrbitVision") as vision:
            low, high = disk(1, .35, "B"), disk(10, .65, "B")
            own = disk(10, .38)
            scene = vision.return_value
            scene.inspect.return_value = ((own, low, high), {"B": Goal("B", .29, 0., .65)},
                                          {"B": (low, high)}, (), None)
            scene.motion_image.return_value = np.zeros((39, 112), np.uint8)
            instance = orbit_policy.Policy({"side": "A", "camera": {}, "random_seed": 230})

            def tick(t):
                return instance.act(dict(time_s=t, yaw_from_start_rad=0., gyro_z_rad_s=0.,
                                         image_time_s=t, reset_id=0, rgb=np.zeros((480, 640, 3))))

            tick(0.)
            instance._lock(own, 59.)
            instance._start_home_push(59.)
            instance.home_near = True
            tick(60.)
            self.assertEqual(instance.phase, "deep_push")
            instance._enter("retreat", 60.1)
            tick(60.2)
            self.assertEqual(instance.phase, "retreat")
            tick(62.)
            tick(62.2)
            self.assertEqual(instance.phase, "orbit_side")
            self.assertTrue(instance.raiding)
            self.assertIs(instance.lock, high)

    def test_return_lane_ignores_near_plate_and_accepts_every_team(self):
        near_plate = Disk(.23, -.11, (300., 350.), "A", 1)
        group = [Disk(.31 + i * .04, .16, (340., 295.), ("A", "B", None)[i % 3], 1)
                 for i in range(7)]
        lane, count = return_pickup([near_plate, *group], home_disks=(group[0],))
        self.assertEqual((lane, count), (.088, 6))

    def test_timed_out_orbit_scans_without_restarting_opening(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            instance._lock(disk(10, .4), 0.)
            instance.wall = None
            action = instance._orbit(18., 0., 0., False)
            self.assertEqual(instance.phase, "scan")
            self.assertEqual(sum(action["motor_pwm"]), 0)
            self.assertLess(action["motor_pwm"][0], action["motor_pwm"][1])

    def test_scan_turns_one_way_in_place(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            instance._begin_scan(0.)
            instance.wall = None
            turning = instance._seek_target(.8, 0., 0., fresh=False)["motor_pwm"]
            self.assertEqual(sum(turning), 0)
            self.assertLess(turning[0], turning[1])
            instance.wall = .28
            self.assertEqual(instance._seek_target(.9, -3.1, 0., fresh=False)["motor_pwm"], turning)

    def test_scan_acquires_a_target_without_waiting_for_a_heading(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            instance._begin_scan(0.)
            instance.disks, instance.in_goals = (disk(10, .4),), {}
            instance._seek_target(.2, -1., 2.35, fresh=True)
            self.assertEqual(instance.phase, "orbit_home")

    def test_scan_approaches_any_projected_box_and_retracks_after_rotating(self):
        with patch.object(orbit_policy, "OrbitVision"):
            for team in (None, "B"):
                target = disk(None, .55, team)
                instance = orbit_policy.Policy({"side": "A", "camera": {}})
                instance._begin_scan(0.)
                instance.disks, instance.in_goals = (target,), {}
                instance._seek_target(.2, 0., 2.35, fresh=True)
                self.assertIs(instance.lock, target)

                angle = .4
                observed = Disk(.55 * math.cos(angle), -.55 * math.sin(angle), (250., 290.), "B", None)
                instance.disks = (observed,)
                instance._reassociate(.4, angle)
                self.assertIs(instance.lock, observed)
                self.assertEqual(instance.target_team, "B")

    def test_wall_turns_opening_and_only_stall_starts_escape(self):
        with patch.object(orbit_policy, "OrbitVision") as vision:
            vision.return_value.inspect.return_value = ((), {}, {}, (), .25)
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            observation = dict(yaw_from_start_rad=0., gyro_z_rad_s=0., reset_id=0,
                               rgb=np.zeros((480, 640, 3)))

            opening = instance.act(dict(observation, time_s=0., image_time_s=0.))
            self.assertEqual(instance.phase, "opening_turn")
            self.assertEqual(sum(opening["motor_pwm"]), 0)
            instance._begin_scan(.2)
            with patch.object(instance, "_stalled", side_effect=(False, True)):
                instance.act(dict(observation, time_s=.2, image_time_s=.2))
                self.assertEqual(instance.phase, "scan")
                escape = instance.act(dict(observation, time_s=.4, image_time_s=.4))
            self.assertEqual(instance.phase, "escape_stall")
            self.assertTrue(all(pwm < 0 for pwm in escape["motor_pwm"]))

    def test_two_second_opening_and_side_only_target(self):
        target = disk(10, .35)
        with patch.object(orbit_policy, "OrbitVision") as vision:
            scene = vision.return_value
            scene.inspect.return_value = ((target,), {"B": Goal("B", .3, 0.)},
                                          {"B": (target,)}, (), None)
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
            self.assertAlmostEqual(abs(instance.push_yaw), math.pi / 2)


    def test_pile_switch_releases_forward_pressure_at_long_range(self):
        locked = disk(10, .56)
        with patch.object(orbit_policy, "OrbitVision") as vision:
            scene = vision.return_value
            scene.inspect.return_value = ((locked,), {}, {}, (), None)
            scene.motion_image.return_value = np.zeros((39, 112), dtype=np.uint8)
            scene.floor_advance.return_value = .022
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            rgb = np.zeros((480, 640, 3))
            def tick(t):
                return instance.act(dict(time_s=t, yaw_from_start_rad=0., gyro_z_rad_s=0.,
                                         image_time_s=t, reset_id=0, rgb=rgb))
            tick(0.)
            instance._lock(locked, 0.)
            self.assertTrue(all(pwm > 0 for pwm in tick(.2)["motor_pwm"]))
            for t in (.4, .6, .8, 1.):
                result = tick(t)
            self.assertIsNotNone(instance.pile_radius)
            vx, vy, _ = orbit_command(locked, 0., math.pi, instance.pile_radius)[0]
            self.assertLessEqual(vx, 0.)
            self.assertGreater(abs(vy), .07)
            self.assertTrue(any(pwm < 0 for pwm in result["motor_pwm"]))

    def test_stationary_floor_or_closing_disk_cannot_trigger_pile(self):
        with patch.object(orbit_policy, "OrbitVision") as vision:
            for advance, closing in ((0., 0.), (.022, .022), (None, 0.)):
                vision.return_value.floor_advance.return_value = advance
                instance = orbit_policy.Policy({"side": "A", "camera": {}})
                instance._lock(disk(10, .65), 0.)
                instance.disks = ()
                instance.advancing_to_lock = True
                for k in range(5):
                    t = k * .2
                    instance.last_seen = t
                    instance.lock = disk(10, .65 - k * closing)
                    instance._check_pile(t, 0., None)
                self.assertIsNone(instance.pile_radius)
