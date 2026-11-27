"""Lock priority, heading gates and encoder-free orbit transitions."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM / "runtime"), str(SIM.parent / "scripts")]

from duelbot.decision.routes import opening_target, return_pickup
from duelbot.decision.timed_routes import choose
from duelbot.modeling.observations import Disk, Goal
from duelbot.perception.home_zone import HomeZoneVision
from duelbot.perception.zone_quads import ZoneQuads
from duelbot.planning.orbit import orbit_command
from duelbot.planning import flow_policy, orbit_policy


def disk(points, forward, team="A"):
    return Disk(forward, 0., (300., 290.), team, points)


class OrbitPolicyTest(unittest.TestCase):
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
            first, next_target = disk(1, .6), disk(10, .35)
            instance.in_goals = {"B": (next_target,)}
            instance._start_search(0., 0.)
            instance._search(0., 0., 0., first)
            self.assertIs(instance.lock, first)
            instance._approach(.2, 0., 0., next_target)
            self.assertIs(instance.lock, next_target)
            self.assertEqual(instance.phase, "orbit_side")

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

    def test_deep_push_needs_a_negative_falling_edge_near_home(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            instance.lock = disk(10, .23)
            instance.last_seen = 0.
            instance.disks, instance.in_goals = (), {}
            instance.goals, instance.wall = {}, .20
            instance._start_home_push(0.)
            instance.home_near = True
            instance._push_home(.6, math.pi, 0., [0., -2.5])
            self.assertEqual(instance.phase, "deep_push")
            instance.goals = {"A": Goal("A", .23, 0., .57)}
            instance.wall = None
            instance._push_home(.7, math.pi, 0., [-2.5, -.7, .1])
            self.assertEqual(instance.phase, "deep_push")
            instance.goals = {}
            action = instance._push_home(.8, math.pi, 0., [-2.5, -.7])
            self.assertEqual(instance.phase, "retreat")
            self.assertEqual(instance.push_result["reason"], "accel_falling_edge")
            self.assertEqual(instance.push_result["accel_x_m_s2"], -2.5)
            self.assertTrue(all(pwm < 0 for pwm in action["motor_pwm"]))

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

    def test_return_lane_can_join_more_than_four_chessmen(self):
        load = Disk(.23, -.11, (300., 350.), "A", 1)
        group = [Disk(.31 + i * .04, .07, (340., 295.), "A", 1) for i in range(6)]
        lane, count = return_pickup([load, *group], "A")
        self.assertEqual(count, 6)
        self.assertLessEqual(lane - load.lateral, .12800001)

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
