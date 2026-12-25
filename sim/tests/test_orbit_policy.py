"""Lock priority, heading gates and encoder-free orbit transitions."""
import math
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import cv2

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM / "runtime"), str(SIM.parent / "scripts")]

from duelbot.decision.routes import opening_target
from duelbot.decision.timed_routes import choose
from duelbot.execution.drive import motor_action
from duelbot.modeling.observations import Disk, Goal
from duelbot.perception.home_zone import FLOOR, WALL, HomeZoneVision
from duelbot.perception.orbit_vision import EndGeometry, OrbitVision
from duelbot.perception.target_track import TargetImage, same_outline
from duelbot.perception.zone_quads import ZoneQuads
from duelbot.planning.orbit import orbit_command
from duelbot.planning import flow_policy, orbit_policy


def disk(points, forward, team="A"):
    return Disk(forward, 0., (300., 290.), team, points)


class OrbitPolicyTest(unittest.TestCase):

    def test_full_wall_requires_surface_continuity_without_visible_pieces(self):
        labels = np.full((80, 104), WALL, dtype=np.uint8)
        labels[57:] = FLOOR  # The coarse head can mislabel the lower wall.
        image = np.full((480, 640, 3), 165, dtype=np.uint8)
        transform = (.65, 0, 4, 640, 480)
        detect = HomeZoneVision._wall_fills_view
        self.assertTrue(detect(image, labels, transform, {"pieces": 0.}))
        floor = image.copy()
        floor[350:] = (190, 145, 125)
        self.assertFalse(detect(floor, labels, transform, {"pieces": 0.}))
        self.assertFalse(detect(image, labels, transform, {"pieces": .10}))
        self.assertFalse(detect(image, np.full_like(labels, FLOOR), transform, {"pieces": 0.}))

    def test_crowded_seam_requires_both_ground_and_separated_support(self):
        vision = HomeZoneVision.__new__(HomeZoneVision)
        strict = np.column_stack((np.full(9, .308), np.linspace(-.10, -.064, 9)))
        across = np.column_stack((np.full(7, .332), np.linspace(.021, .05, 7)))
        with patch.object(vision, "_seam_points", return_value=np.concatenate((strict, across, [[.320, -.05]]))):
            self.assertAlmostEqual(vision._crowded_end_range(None, None, None, math.pi, strict), .308)
            self.assertIsNone(vision._crowded_end_range(None, None, None, math.pi, strict[:7]))
            self.assertIsNone(vision._crowded_end_range(None, None, None, 0., strict))
        with patch.object(vision, "_seam_points", return_value=strict):
            self.assertIsNone(vision._crowded_end_range(None, None, None, math.pi, strict))


    def test_target_local_flow_accepts_a_translated_box_and_ignores_a_neighbor(self):
        gray = np.full((240, 320), 150, dtype=np.uint8)
        gray[70:106, 78:142] = np.random.default_rng(11).integers(10, 240, (36, 64), dtype=np.uint8)
        latest = cv2.warpAffine(gray, np.float32([[1, 0, 12], [0, 1, 8]]), (320, 240))
        target = disk(2, .6)
        neighbor = disk(5, .55)
        ref = TargetImage.capture(target, 0., gray, (78, 70, 142, 106))
        actual = (90, 78, 154, 114)
        other = (91, 101, 155, 137)
        self.assertIs(ref.match(latest, ((target, actual), (neighbor, other))), target)
        self.assertTrue(same_outline(actual, (94, 81, 151, 113)))
        self.assertFalse(same_outline(actual, other))
        transient_label = disk(5, .6, team="B")
        self.assertIs(ref.match(latest, ((transient_label, actual), (neighbor, other)), team="A"),
                      transient_label)

    def test_target_leaving_image_edge_does_not_jump_to_an_unrelated_center_box(self):
        camera = json.loads((SIM / "resources/camera/camera_profile.json").read_text())
        p = flow_policy.Policy({"side": "A", "camera": camera, "solo_collection": True,
                                "target_image_association": True})
        target = Disk(.24, -.081, (597., 420.), None, None)
        neighbor = Disk(.29, -.05, (483., 372.), "B", None)
        p._set_approach_target(target, 1., 0.)
        p._enter("approach_target", 1.)
        p.disks = (neighbor,)
        p.vision.disk_boxes = {neighbor: (410., 287., 555., 373.)}
        p.stamp = 1.2
        p.target_gray = np.zeros((480, 640), dtype=np.uint8)
        p.target_image = TargetImage.capture(target, 1., p.target_gray, (555., 317., 640., 421.))
        self.assertIsNone(p._match_locked(-.026))
        p.target_image_association = False
        self.assertIs(p._match_locked(-.026), neighbor)

    def test_solo_delivery_detects_payload_without_overwriting_target_identity(self):
        with patch.object(orbit_policy, "OrbitVision"):
            p = flow_policy.Policy({"side": "A", "camera": {}, "solo_collection": True})
        target = Disk(.22, -.09, (605., 460.), None, None)
        payload = Disk(.24, .01, (300., 415.), "A", 2)
        p._set_approach_target(target, 1., math.pi)
        p._start_home_push(1.)
        p.disks = (payload,)
        p.stamp = 1.2
        p._observe_delivery(1.2, math.pi)
        self.assertEqual(p._delivery_reference(), (payload, 1.2))
        self.assertIs(p.lock, target)

    def test_floor_motion_fits_joint_translation_and_rotation_with_outliers(self):
        old = np.array([(x, y) for x in (.35, .52, .74, .96) for y in (-.27, .10, .32)])
        angle = -.13
        translation = (-.077, .039)
        new = old @ OrbitVision._rotation(angle) + translation
        new[[1, 7]] += (.18, -.12)
        old, new = np.stack((old, new), axis=1).transpose(1, 0, 2)
        np.testing.assert_allclose(
            OrbitVision._fit_floor_motion(old, new, .13, .2),
            (*translation, angle), atol=1e-6)
        self.assertIsNone(OrbitVision._fit_floor_motion(old, new, -.13, .2))

    def test_solo_approach_matches_after_compensating_two_consecutive_frames(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy(
                {"side": "A", "camera": {}, "solo_collection": True, "image_motion_lock": True})
        previous = Disk(1., 0., (315., 188.), "A", 2)
        target = Disk(.85, -.05, (353., 193.), "A", 2)
        distractor = Disk(1.01, .02, (300., 187.), "A", 2)
        policy._set_approach_target(previous, 1., 0.)
        policy._enter("approach_target", 1.)
        policy.disks = (target, distractor)
        policy.lock_floor_frame = (1.4, 1.4, 0., None)
        policy.lock_floor_steps.extend(((1., 1.2, (-.08, -.025, 0.)),
                                        (1.2, 1.4, (-.07, -.025, 0.))))
        self.assertIs(policy._match_locked(0.), target)
        policy.lock_floor_steps.popleft()
        self.assertIs(policy._match_locked(0.), distractor)

    def test_inferred_floor_reference_can_fall_back_but_explicit_reference_cannot(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}, "solo_collection": True})
        disk = Disk(.75, .02, (310., 188.), "A", 2)
        policy._set_approach_target(disk, 1., 0.)
        policy._enter("orbit_behind_piece", 1.)
        policy.disks = (disk,)
        policy.lock_floor_frame = (1.4, 1.4, 0., None)
        policy.lock_floor_steps.extend(((1., 1.2, (-.08, 0., 0.)),
                                       (1.2, 1.4, (-.08, 0., 0.))))
        self.assertIs(policy._match_locked(0.), disk)
        self.assertIsNone(policy._match_locked(0., reference=(.59, .02)))

    def test_approach_recovers_isolated_detection_after_team_label_flips(self):
        camera = json.loads((SIM / "resources/camera/camera_profile.json").read_text())
        policy = flow_policy.Policy({"side": "A", "camera": camera, "solo_collection": True})
        old = Disk(.80, 0., (320., 204.), "A", None)
        observed = Disk(.76, 0., (319., 210.), "B", 1)
        policy._set_approach_target(old, 1., 0.)
        policy._enter("approach_target", 1.)
        policy.forward_commanded = True
        policy.stamp = 1.2
        policy.target_gray = np.zeros((480, 640), dtype=np.uint8)
        policy.target_image = TargetImage.capture(old, 1., policy.target_gray, (300, 188, 340, 205))
        policy.vision.disk_boxes = {observed: (299, 193, 339, 211)}
        policy.disks = (observed,)
        self.assertIs(policy._match_locked(0.), observed)
        other = Disk(.78, .026, (301., 208.), "B", 1)
        policy.disks += (other,)
        self.assertIsNone(policy._match_locked(0.))

    def test_approach_handoff_keeps_the_lane_and_excludes_scored_disks(self):
        camera = json.loads((SIM / "resources/camera/camera_profile.json").read_text())
        p = flow_policy.Policy({"side": "A", "camera": camera, "solo_collection": True})
        old = disk(2, .92)
        p._set_approach_target(old, 1., 0.)
        scored = disk(5, .90)
        across = Disk(.75, .38, (72., 212.), None, None)
        along = Disk(.72, .07, (256., 218.), None, None)
        with patch.object(p, "_search_excluded", return_value=(scored,)):
            p.disks = (scored, across)
            self.assertIsNone(p._approach_handoff(1.2, 0.))
            p.disks += (along,)
            self.assertIs(p._approach_handoff(1.2, 0.), along)
            self.assertIs(p.lock, along)
            self.assertEqual(p.approach_handoffs, 1)
            self.assertIsNone(p._approach_handoff(2., 0.))

    def test_shared_boxes_use_geometry_only_even_on_repeated_frames(self):
        camera = json.loads((SIM / "resources/camera/camera_profile.json").read_text())
        vision = OrbitVision(camera)
        image = np.zeros((480, 640, 3), np.uint8)
        boxes = [{"box": [260, 240, 340, 290], "team": "A", "points": 10}]
        with patch("cv2.dnn.readNetFromONNX", side_effect=AssertionError), \
                patch("duelbot.perception.vision.Detector", side_effect=AssertionError):
            for _ in range(2):
                target, = vision._disks(image, detections=boxes, wide_detection=True)
                self.assertEqual((target.team, target.points), (None, None))
                self.assertEqual(vision.disk_boxes[target], tuple(boxes[0]["box"]))
                self.assertIs(opening_target([target], "A"), target)
            self.assertEqual(vision._disks(image, detections=[]), ())
            self.assertFalse(vision.disk_boxes)

    def test_partial_home_rejects_a_cropped_goal_corner_but_keeps_flank_chess(self):
        camera = json.loads((SIM / "resources/camera/camera_profile.json").read_text())
        vision = OrbitVision(camera)
        mark = Disk(.25, -.30, (611., 376.), None, None)
        flank = Disk(.30, -.53, (618., 373.), None, None)
        identified = Disk(.25, -.30, (611., 376.), "A", None)
        full_box = Disk(.25, -.30, (510., 376.), None, None)
        vision.disk_boxes = {
            mark: (587, 350, 639, 377), flank: (603, 350, 639, 374),
            identified: (587, 350, 639, 377), full_box: (481, 350, 539, 377),
        }
        self.assertEqual(vision._clipped_home_marks(
            (mark, flank, identified, full_box), None, EndGeometry(-1, .65, 0.), math.pi, 640), (mark,))

    def test_solo_approach_keeps_lock_when_replacement_requires_turning_away(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}, "solo_collection": True})
        current = Disk(.95, -.18, (500., 190.), "A", None)
        replacement = Disk(.95, .30, (120., 190.), "A", None)
        policy._set_approach_target(current, 1., 0.)
        policy.stamp = 1.2
        with (patch.object(policy, "_reassociate", return_value=current),
              patch.object(policy, "_home_excluded", return_value=()),
              patch.object(policy, "_candidate", return_value=replacement),
              patch.object(policy, "_state_timed_out", return_value=False),
              patch.object(policy, "_drive") as drive):
            policy.last_seen = 1.2
            policy._approach(1.2, 0., 0., fresh=True)
            self.assertIs(policy.lock, current)
            self.assertEqual(policy.target_switches, 0)
            policy.stamp = 1.4
            policy._approach(1.4, .1, 0.)
            forward, lateral, heading, yaw, rate = drive.call_args.args
            self.assertEqual((forward, lateral, yaw, rate), (0., 0., .1, 0.))
            self.assertAlmostEqual(heading, math.atan2(-.18, .95))

    def test_end_membership_uses_heading_corrected_center_and_field_depth(self):
        camera = json.loads((SIM / "resources/camera/camera_profile.json").read_text())
        vision = OrbitVision(camera)
        vision.reset()
        vision.end_geometry[-1] = EndGeometry(-1,.80,0.,True)
        flank = Disk(.48,.46,(300.,270.),"A",None)
        near_edge = Disk(.375,0.,(300.,270.),"A",None)
        field = Disk(.29,0.,(300.,270.),"A",None)
        score = Disk(.50,.02,(300.,270.),"B",None)
        self.assertEqual([vision._region_at(d,math.pi,opponent=False)
                          for d in (flank,near_edge,field,score)],
                         ["start","end_unknown","outside","goal"])

    def test_end_flank_uses_goal_sides_at_the_original_view_during_in_place_look(self):
        camera = json.loads((SIM / "resources/camera/camera_profile.json").read_text())
        vision = OrbitVision(camera)
        vision.reset()
        vision.end_geometry[-1] = EndGeometry(-1,.8,0.,True)
        for lateral,expected in ((-.45,"upper"),(.45,"lower"),(0.,None)):
            with self.subTest(lateral=lateral):
                target = Disk(.55,lateral,(300.,270.),"A",None)
                self.assertEqual(vision.start_half_from_goal(target,math.pi,1),expected)

    def test_wall_only_flank_evidence_does_not_claim_a_goal(self):
        geometry = EndGeometry(1,.9,0.)
        self.assertEqual(geometry.classify(.70,.40),"start")
        self.assertEqual(geometry.classify(.70,.00),"end_unknown")
        self.assertEqual(geometry.classify(.40,.00),"outside")
        self.assertEqual(EndGeometry(1,.9).classify(.70,.40),"end_unknown")

    def test_flow_selects_westernmost_eligible_target_in_both_modes(self):
        nearest = Disk(.50, -.20, (470., 260.), "A", 1)
        shorter_forward = Disk(.39, .45, (110., 260.), "A", 10)
        ahead = Disk(.80, 0., (300., 240.), "A", 5)
        for team in ("A", "B"):
            for solo in (False, True):
                with self.subTest(team=team, solo=solo), patch.object(orbit_policy, "OrbitVision"):
                    policy = flow_policy.Policy({"side": team, "camera": {}, "solo_collection": solo})
                    policy.vision.end_geometry = {-1: EndGeometry(-1)}
                    policy.disks = (ahead, shorter_forward, nearest)
                    policy.in_goals = {}
                    for yaw, expected in ((0., shorter_forward), (math.pi / 2, shorter_forward),
                                          (-math.pi / 2, nearest), (math.pi, ahead)):
                        self.assertIs(policy._candidate(yaw), expected)
                    policy.in_goals = {team: (shorter_forward,)}
                    self.assertIs(policy._candidate(0.), nearest)
                    policy.in_goals = {team: policy.disks}
                    self.assertIsNone(policy._candidate(0.))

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
        self.assertEqual(policy.phase, "scan")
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
                self.assertEqual(policy.phase, "orbit_behind_piece" if retry else "scan")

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
            self.assertEqual(act(2.9), first)
            turn = act(3.)
            self.assertEqual(policy.phase, "turn_left_90")
            self.assertEqual(turn, flow_policy.motor_action((0., 0.), 1.60)["motor_pwm"])
            slow = act(4., math.radians(77.))
            damping = act(4.2, math.radians(77.), .6)
            self.assertGreater(abs(slow[0]), abs(damping[0]))
            vision.return_value.inspect.return_value = ((target,), {}, {}, (), None)
            self.assertEqual(act(4.3, math.radians(80.), .6), [0]*4)
            self.assertEqual(policy.phase, "scan")
            self.assertIsNone(policy.lock)
            act(4.4, math.radians(85.))
            self.assertEqual(policy.phase, "approach_target")
            self.assertIs(policy.lock, target)
            act(10., reset=1)
            self.assertEqual(policy.phase, "approach_target")

    def test_push_occupancy_unions_boxes_and_wall_in_forward_roi(self):
        labels = np.zeros((80, 104), dtype=np.uint8)
        labels[46:62, :] = 3  # WALL
        transform = (1., 0., 0., 416, 320)
        outside = [{"box": (0., 180., 40., 310.)}]
        box = {"box": (105., 188., 305., 287.)}
        wall = HomeZoneVision._push_occupancy(labels, transform, [])
        combined = HomeZoneVision._push_occupancy(labels, transform, [box])
        self.assertGreater(wall["wall"], .4)
        self.assertEqual(wall, HomeZoneVision._push_occupancy(labels, transform, outside))
        self.assertEqual(combined, HomeZoneVision._push_occupancy(labels, transform, [box, box]))
        self.assertGreater(combined["combined"], wall["combined"])
        self.assertLess(combined["combined"], combined["pieces"] + combined["wall"])

    def test_learned_home_exclusion_confirms_consistent_geometry_on_two_views(self):
        vision = HomeZoneVision.__new__(HomeZoneVision)
        vision.heading = vision.previous_heading = 0.
        vision.previous_inside = ()
        target = disk(10,.61,"B")
        vision._confirm_memberships((target,))
        self.assertEqual(vision.confirmed,())
        vision._confirm_memberships((target,))
        self.assertEqual(vision.confirmed,(target,))
        vision._confirm_memberships(())
        self.assertEqual(vision.confirmed,())

    def test_goal_front_requires_visible_ground_transition(self):
        vision = OrbitVision.__new__(OrbitVision)
        vision.floor_x = np.arange(.20,1.46,.015)
        vision.floor_y = np.arange(-.75,.76,.015)
        rows, cols = np.mgrid[:len(vision.floor_y), :len(vision.floor_x)]
        goal = (rows >= 30) & (rows < 70) & (cols >= 24) & (cols < 51)
        vision.valid = np.ones_like(goal)
        front, center = vision._goal_extent(goal,0.,1,~goal)
        self.assertAlmostEqual(front,.5525)
        self.assertAlmostEqual(center,-.0075)
        self.assertEqual(vision._goal_extent(goal,0.,1,np.zeros_like(goal)),(None,None))

    def test_near_home_wall_and_one_visible_paint_edge_keep_goal_alignment(self):
        vision = OrbitVision.__new__(OrbitVision)
        vision.allow_partial_home = True
        vision.floor_x = np.arange(.20, 1.46, .015)
        vision.floor_y = np.arange(-.75, .76, .015)
        x, y = np.meshgrid(vision.floor_x, vision.floor_y)
        vision.valid = y < .24
        paint = vision.valid & (x < .52) & (y >= -.18)
        near = vision._end_observation(-1, {(0, -1): .52}, paint, math.pi, vision.valid)
        self.assertTrue(near.goal_seen)
        self.assertAlmostEqual(near.end, .52)
        self.assertAlmostEqual(near.center_y, -.12, delta=.02)
        self.assertFalse(vision._end_observation(-1, {}, paint, math.pi, vision.valid).goal_seen)

    def test_diagram_leaves_home_before_lock_and_excludes_home_goal_disks(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 230})
            own_goal = disk(10, .48)
            playable = disk(5, .65)
            instance.disks = (own_goal, playable)
            instance.in_goals = {"A": (own_goal,)}
            instance._start_search(5., math.pi, leaving_home=True)
            instance._search(5.2, math.pi / 2, 0., playable)
            self.assertEqual(instance.phase, "leave_goal_area")
            self.assertIsNone(instance.lock)
            instance._search(6.5, 0., 0., playable)
            instance._search(8.0, 0., 0., playable)
            self.assertEqual(instance.phase, "scan")
            self.assertIsNone(instance.lock)
            self.assertIs(instance._candidate(0.), playable)
            instance._search(8.1, 0., 0., instance._candidate(0.))
            self.assertEqual(instance.phase, "approach_target")
            self.assertIs(instance.lock, playable)

    def test_flow_scan_locks_on_first_fresh_detection_even_during_turn(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}, "solo_collection": True})
        target, scored = disk(10, .70), disk(5, .50)
        yaw = math.radians(-150.)
        policy.disks, policy.in_goals = (target, scored), {"A": (scored,)}
        policy.vision.end_geometry = {-1: EndGeometry(-1)}
        policy.vision.start_strip_disks = ()
        policy._start_search(0., 0., leaving_home=True)
        for direction in (-1, 1):
            policy.search_direction = direction
            with self.subTest(direction=direction), patch.object(policy, "_approach", return_value=flow_policy.STOP):
                policy.lock = None
                policy._enter("scan", 1.)
                policy.stamp = 1.
                self.assertNotIn("scan_candidates", policy.video_overlay())
                scan = policy._search_scan(yaw - policy.search_direction * math.pi / 6)
                scan.advance()
                policy._seek_target(1.1, yaw, .8, fresh=False)
                self.assertIsNone(policy.lock)
                self.assertEqual(policy._seek_target(1.2, yaw, .8, fresh=True), flow_policy.STOP)
                self.assertEqual(policy.phase, "approach_target")
                self.assertIs(policy.lock, target)

    def test_flow_scan_hands_off_unprojected_box_without_forward_motion(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}, "solo_collection": True})
        policy.vision.end_geometry = {-1: EndGeometry(-1)}
        policy.vision.unprojected_boxes = [(360., 40., 400., 95.)]
        policy.vision.box_bearing.return_value = -.16
        policy.disks, policy.in_goals = (), {}
        policy._start_search(0., 0.)
        policy._begin_relock_search(0., 0., rate=.5)
        self.assertEqual(policy._seek_target(.1, 0., .5, fresh=True), flow_policy.STOP)
        self.assertEqual(policy.phase, "approach_target")
        self.assertIsNone(policy.lock)
        with patch.object(policy, "_drive", return_value=flow_policy.STOP) as drive:
            policy._approach(.2, 0., 0.)
            drive.assert_called_once()
            self.assertEqual(drive.call_args.args[:2], (0., 0.))
        projected = disk(None, 1.6)
        policy.disks = (projected,)
        policy.stamp = .3
        policy._approach(.3, 0., 0., fresh=True)
        self.assertIs(policy.lock, projected)
        self.assertIsNone(policy.approach_image_heading)

    def test_diagram_full_scan_then_only_moves_with_visible_clearance(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = flow_policy.Policy({"side": "A", "camera": {}, "random_seed": 230})
            instance._start_search(0., 0.)
            direction = instance.search_direction
            for i in range(13):
                yaw = direction * i * math.pi / 6
                now = i * .9
                self.assertEqual(instance._search(now, yaw, 0., None, observation=True),
                                 flow_policy.STOP)
                self.assertEqual(instance._search(now+.49, yaw, 0., None, observation=True),
                                 flow_policy.STOP)
                action = instance._search(now+.5, yaw, 0., None, observation=True)
                self.assertEqual(sum(action["motor_pwm"]), 0)
                if i < 12:
                    self.assertEqual(instance.phase, "scan")
                    self.assertAlmostEqual(instance.search_scan.heading, ((yaw + direction*math.pi/6 + math.pi) % math.tau) - math.pi)
                    self.assertTrue(any(action["motor_pwm"]))
            self.assertEqual(instance.phase, "turn_to_patrol")
            instance.disks, instance.in_goals, instance.goals = (), {}, {}
            instance.wall = None
            instance.vision.wall_offsets.return_value = {}
            self.assertEqual(instance._search(11.5, 0., 0., None, observation=True), flow_policy.STOP)
            yaw = instance.patrol.heading
            self.assertEqual(instance._search(12., yaw, 0., None, observation=True), flow_policy.STOP)
            self.assertEqual(instance._search(12.5, yaw, 0., None, observation=True), flow_policy.STOP)
            self.assertEqual(instance.phase, "turn_to_patrol")
            self.assertIsNone(instance.patrol.heading)

    def test_patrol_turns_at_wall_and_drives_one_second_from_first_command(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.disks, policy.goals, policy.in_goals = (), {}, {}
        policy.wall = .24
        walls = {(0, 1): .24, (1, -1): .44, (1, 1): 1.5}
        policy.vision.wall_offsets.side_effect = lambda _: walls
        policy._start_search(0., 0.)
        policy._enter("turn_to_patrol", 0.)
        policy._patrol_step(0., 0., 0., True)
        self.assertAlmostEqual(policy.patrol.heading, math.pi/2)
        policy.wall = 1.5
        policy.stamp = .6
        self.assertEqual(policy._patrol_step(.6, math.pi/2, 0., True), flow_policy.STOP)
        policy.stamp = 1.2
        self.assertGreater(sum(policy._patrol_step(1.2, math.pi/2, 0., True)["motor_pwm"]), 0)
        self.assertEqual(policy.phase, "patrol_forward")
        self.assertGreater(sum(policy._patrol_step(2.199, math.pi/2, 0., True)["motor_pwm"]), 0)
        self.assertEqual(policy._patrol_step(2.2, math.pi/2, 0., True), flow_policy.STOP)
        self.assertEqual(policy.phase, "scan")

    def patrol_session(self):
        with patch.object(orbit_policy, "OrbitVision"):
            p = flow_policy.Policy({"side": "A", "camera": {}})
        p.vision.inspect.return_value = ((), {}, {}, (), None)
        p.vision.wall_offsets.return_value = {}
        p.reset_id, p.stamp = 0, None
        p._start_search(0., 0.)
        p._enter("turn_to_patrol", 0.)
        rgb = np.zeros((8, 8, 3), np.uint8)

        def tick(t, yaw=0., mm=800, *, available=True, stamp=None, rate=0.):
            return p.act(dict(time_s=t, image_time_s=t if stamp is None else stamp,
                              rgb=rgb, reset_id=0, yaw_from_start_rad=yaw, gyro_z_rad_s=rate,
                              ultrasonic_available=available, ultrasonic_mm=mm))
        return p, tick

    def test_patrol_faces_zero_first_and_live_sonar_stops_between_frames(self):
        p, tick = self.patrol_session()
        tick(.1, -math.pi/2)
        self.assertEqual(p.patrol.heading, 0.)
        turn = tick(.2, -math.pi/2)["motor_pwm"]
        self.assertTrue(any(turn))
        self.assertEqual(sum(turn), 0)
        self.assertEqual(tick(1.), flow_policy.STOP)
        self.assertEqual(tick(1.49), flow_policy.STOP)
        self.assertGreater(sum(tick(1.50, mm=301)["motor_pwm"]), 0)
        self.assertGreater(sum(tick(1.60, mm=251)["motor_pwm"]), 0)
        self.assertEqual(tick(1.65, mm=250, stamp=1.60), flow_policy.STOP)
        self.assertEqual(p.phase, "turn_to_patrol")
        tick(1.7, mm=190)
        self.assertAlmostEqual(abs(p.patrol.heading), math.pi/2)

    def test_patrol_ranks_side_echoes_after_dwell_and_rechecks_before_moving(self):
        p, tick = self.patrol_session()
        p._enter("scan", 0.)
        p.search_direction = 1
        for i in range(13):
            t, yaw = i*.9, i*math.pi/6
            tick(t, yaw, mm=120)  # A previous direction's sample on arrival.
            tick(t+.5, yaw, mm={0: 200, 3: 500, 9: 1100, 12: 200}.get(i))
        self.assertEqual(p.phase, "turn_to_patrol")
        tick(11.4, mm=200)
        self.assertAlmostEqual(p.patrol.heading, -math.pi/2)
        self.assertEqual(tick(12., -math.pi/2), flow_policy.STOP)
        self.assertEqual(tick(12.5, -math.pi/2, mm=300), flow_policy.STOP)
        self.assertEqual(tick(12.6, -math.pi/2, mm=300), flow_policy.STOP)
        self.assertAlmostEqual(p.patrol.heading, math.pi/2)
        tick(14., math.pi/2)
        self.assertGreater(sum(tick(14.5, math.pi/2)["motor_pwm"]), 0)
        self.assertEqual(tick(15.5, math.pi/2), flow_policy.STOP)
        self.assertEqual(p.phase, "scan")
        self.assertFalse(p.patrol.echoes)

    def test_patrol_unknown_echo_needs_visual_evidence_and_near_wall_overrides_sonar(self):
        for mm, available in ((None, True), (99, True), (2001, True), (800, False)):
            with self.subTest(mm=mm, available=available):
                p, tick = self.patrol_session()
                tick(0.)
                tick(.1)
                self.assertEqual(tick(.6, mm=mm, available=available), flow_policy.STOP)
                self.assertEqual(p.phase, "turn_to_patrol")
        p, tick = self.patrol_session()
        p.vision.patrol_floor_clear = True
        tick(0.)
        tick(.1)
        self.assertGreater(sum(tick(.6, mm=None)["motor_pwm"]), 0)
        p.vision.wall_offsets.return_value = {(0, 1): .27}
        self.assertEqual(tick(.7, mm=900), flow_policy.STOP)
        self.assertEqual(p.phase, "turn_to_patrol")

    def test_patrol_locks_fresh_projected_or_image_only_boxes_during_turn_or_travel(self):
        for drive in (False, True):
            for projected in (False, True):
                with self.subTest(drive=drive, projected=projected):
                    p, tick = self.patrol_session()
                    tick(0.)
                    tick(.1)
                    if drive:
                        tick(.6)
                    self.assertEqual(p.phase, "patrol_forward" if drive else "turn_to_patrol")
                    scored, target = disk(5, .46), disk(None, 1.70)
                    p.vision.inspect.return_value = ((scored,), {}, {"A": (scored,)}, (), None)
                    yaw = 0. if drive else .65
                    tick(.65, yaw)
                    self.assertIsNone(p.lock)
                    if projected:
                        p.vision.inspect.return_value = ((target,), {}, {}, (), None)
                    else:
                        p.vision.unprojected_boxes = [(100., 40., 200., 110.)]
                        p.vision.box_bearing.return_value = .22
                    tick(.68, yaw, stamp=.65)
                    self.assertEqual(p.phase, "patrol_forward" if drive else "turn_to_patrol")
                    self.assertEqual(tick(.7, yaw, mm=150, rate=.6), flow_policy.STOP)
                    self.assertEqual(p.phase, "approach_target")
                    self.assertIs(p.lock, target if projected else None)
                    if not projected:
                        self.assertAlmostEqual(p.approach_image_heading, yaw + .22)

    def test_patrol_keeps_a_clear_side_across_scans_but_reverts_to_zero_when_open(self):
        p, tick = self.patrol_session()
        for i, (front, left, right, expected) in enumerate((
                (.27, 1.2, .85, math.pi/2), (.26, .95, 1.1, math.pi/2),
                (.27, .37, 1.2, -math.pi/2), (.8, 1.1, 1.1, 0.))):
            with self.subTest(step=i):
                t = 3.*i
                p._enter("turn_to_patrol", t)
                p.vision.wall_offsets.return_value = {(0, 1): front, (1, 1): left, (1, -1): right}
                tick(t)
                self.assertAlmostEqual(p.patrol.heading, expected)
                tick(t+.6, expected)
                self.assertGreater(sum(tick(t+1.1, expected)["motor_pwm"]), 0)
                self.assertEqual(tick(t+2.1, expected), flow_policy.STOP)
                self.assertEqual(p.phase, "scan")

    def test_patrol_tries_each_direction_once_and_rescans_without_driving_blind(self):
        p, tick = self.patrol_session()
        for index in range(3):
            t = float(index)
            self.assertEqual(tick(t, mm=None), flow_policy.STOP)
            self.assertEqual(len(p.patrol.tried), index+1)
            yaw = p.patrol.heading
            self.assertEqual(tick(t+.1, yaw, mm=None), flow_policy.STOP)
            self.assertEqual(tick(t+.6, yaw, mm=None), flow_policy.STOP)
        self.assertEqual(tick(3., mm=None), flow_policy.STOP)
        self.assertEqual(p.phase, "scan")

    def test_diagram_changes_targets_on_approach_and_orbits_in_enemy_zone(self):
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
            self.assertEqual(instance.phase, "orbit_behind_piece")

    def test_diagram_orbits_wall_and_open_targets(self):
        for wall in (.51, .95, None):
            with self.subTest(wall=wall), patch.object(orbit_policy, "OrbitVision"):
                policy = flow_policy.Policy({"side": "A", "camera": {}})
                target = disk(10, .35)
                policy.goals, policy.in_goals = {}, {}
                policy.vision.wall_offsets.return_value = {(0, 1): wall} if wall else {}
                policy._start_search(0., 0.)
                policy._search(0., 0., 0., target)
                self.assertEqual(policy.phase, "approach_target")
                policy._approach(.1, 0., 0.)
                self.assertEqual(policy.phase, "orbit_behind_piece")

    def test_partial_opponent_paint_requires_support_around_the_locked_disk(self):
        vision = OrbitVision.__new__(OrbitVision)
        vision.camera_origin = np.zeros(3)
        vision.floor_x = np.arange(.2, 1., .015)
        vision.floor_y = np.arange(-.5, .51, .015)
        x, y = np.meshgrid(vision.floor_x, vision.floor_y)
        vision.valid = np.ones_like(x, dtype=bool)
        vision.end_geometry = {1: EndGeometry(1, .80, None, False)}
        target = disk(5, .55)
        paint = (x > .45) & (abs(y) < .2)
        paint[np.hypot(x-.5835, y) < .035] = False
        self.assertEqual(vision._opponent_piece_region(target, 0., paint), "goal")
        self.assertEqual(vision._opponent_piece_region(target, 0., paint & (y > 0)), "end_unknown")
        self.assertEqual(vision._opponent_piece_region(target, 0., None), "end_unknown")
        self.assertEqual(vision._opponent_piece_region(disk(5, .90), 0., paint), "outside")

    def test_partial_side_fit_leaves_end_wall_and_flank_ambiguous(self):
        vision = OrbitVision.__new__(OrbitVision)
        vision.camera_origin = np.zeros(3)
        vision.floor_x = np.arange(.2, 1., .015)
        vision.floor_y = np.arange(-.5, .51, .015)
        x, y = np.meshgrid(vision.floor_x, vision.floor_y)
        vision.valid = np.ones_like(x, dtype=bool)
        vision.end_geometry = {1: EndGeometry(1, .8, None, False)}
        one_side = EndGeometry(1, .8, 0., True)
        paint = (x > .4) & (y < -.15)
        self.assertEqual(vision._opponent_piece_region(disk(5, .55), 0., paint, one_side), "goal")
        self.assertEqual(vision._opponent_piece_region(disk(5, .74), 0., paint, one_side), "end_unknown")
        edge = Disk(.55, .27, (350., 250.), "B", 5)
        self.assertEqual(vision._opponent_piece_region(edge, 0., paint, one_side), "end_unknown")

    def test_partial_chassis_rejects_covered_box_and_preserves_clear_chess(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        chassis, visible = disk(3, .5), disk(5, .7)
        policy.disks = (chassis, visible)
        policy.in_goals = {}
        policy.vision.disk_boxes = {chassis: (370., 140., 428., 185.), visible: (75., 310., 155., 350.)}
        policy._start_search(0., 0.)
        policy._set_approach_target(chassis, 0., 0.)
        policy._enter("approach_target", 0.)
        image = np.full((480, 640, 3), 180, dtype=np.uint8)
        image[55:415, 312:628] = (35, 73, 88)
        image[310:350, 75:155] = (50, 35, 32)
        policy._reject_vehicle_targets(image, 0.)
        self.assertEqual(policy.disks, (visible,))
        self.assertEqual(policy.vehicle_rejected, 1)
        self.assertEqual(policy._approach(.2, 0., 0., fresh=True), flow_policy.STOP)
        self.assertEqual(policy._approach(.6, 0., 0., fresh=True), flow_policy.STOP)
        self.assertEqual(policy.phase, "scan")

    def test_isolated_orange_blade_does_not_become_a_chess_target(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        blade, visible = disk(3, .33), disk(5, .67)
        policy.disks = (blade, visible)
        policy.in_goals = {"B": (blade, visible)}
        policy.vision.disk_boxes = {blade: (0., 225., 82., 262.), visible: (90., 228., 177., 262.)}
        image = np.full((480, 640, 3), 172, dtype=np.uint8)
        image[228:258, :76] = (197, 99, 18)
        image[229:262, 90:177] = (35, 28, 22)
        image[235:243, 110:158] = (197, 26, 19)
        policy._reject_vehicle_targets(image, 0.)
        self.assertEqual(policy.disks, (visible,))
        self.assertEqual(policy.in_goals, {"B": (visible,)})
        self.assertEqual(policy.blade_rejected, 1)
        self.assertIs(policy._candidate(0.), visible)

    def test_scan_heading_timeout_exits_without_watchdog_recovery(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy._start_search(0., 1.)
        policy._search(21.1, 1., 0., None)
        self.assertEqual(policy.phase, "turn_to_patrol")
        action = policy._search(26.2, 1., 0., None)
        self.assertEqual(policy.phase, "scan")
        self.assertEqual(action, flow_policy.STOP)

    def test_push_back_uses_end_and_side_walls_to_search_inward(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.goals = {}
        for side in (-1, 1):
            policy.vision.wall_offsets.return_value = {(0, -1): .23, (1, side): .30}
            forward, lateral = policy._home_entry_motion(math.pi)
            self.assertEqual(forward, 0.)
            self.assertAlmostEqual(side*lateral, flow_policy.RETURN_CENTER_MAX_M_S)
        policy.vision.wall_offsets.return_value = {(0, -1): .23}
        self.assertIsNone(policy._home_entry_motion(math.pi))

    def test_push_back_looks_for_hidden_wall_then_drives_diagonally_at_home_heading(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy._start_home_push(0.)
        policy.goals = {}
        policy.vision.wall_offsets.return_value = {(0, -1): .60}
        self.assertEqual(policy._look_for_home_wall(1., math.pi, 0., True), flow_policy.STOP)
        turn = policy._look_for_home_wall(1.5, math.pi, 0., True)["motor_pwm"]
        self.assertEqual(sum(turn), 0)
        self.assertTrue(any(turn))
        self.assertEqual(policy.phase, "push_toward_goal")

        policy.vision.wall_offsets.return_value = {(1, -1): .23}
        yaw = math.pi + math.pi/6
        self.assertEqual(policy._look_for_home_wall(2., yaw, 0., True), flow_policy.STOP)
        turn_home = policy._look_for_home_wall(2.5, yaw, 0., True)["motor_pwm"]
        self.assertLess(turn_home[0] * turn[0], 0)
        policy.vision.wall_offsets.return_value = {(0, -1): .60}
        self.assertEqual(policy._look_for_home_wall(3., math.pi, 0., True), flow_policy.STOP)
        self.assertIsNone(policy._look_for_home_wall(3.5, math.pi, 0., True))
        policy.now = 3.5
        forward, lateral = policy._home_entry_motion(math.pi)
        self.assertGreater(forward, 0.)
        self.assertAlmostEqual(lateral, -flow_policy.RETURN_CENTER_MAX_M_S)

    def test_push_back_steers_from_either_side_line_before_seeing_the_end_zone(self):
        for team in ("A", "B"):
            with self.subTest(team=team), patch.object(orbit_policy, "OrbitVision"):
                policy = flow_policy.Policy({"side": team, "camera": {}})
                policy.goals = {}
                for side in (-1, 1):
                    policy.vision.wall_offsets.return_value = {(1, side): .58}
                    forward, lateral = policy._home_entry_motion(math.pi)
                    self.assertGreater(forward, 0.)
                    self.assertGreater(side*lateral, 0.)

    def test_push_back_projects_strip_and_goal_observations_into_home_heading(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.vision.wall_offsets.return_value = {}
        policy.goals = {}
        policy.vision.own_goal_far_range = .52
        self.assertGreater(policy._home_entry_motion(math.pi)[1], 0.)
        policy.vision.own_goal_far_range = None
        policy.goals = {"A": Goal("A", 1.10, -.28)}
        forward, lateral = policy._home_entry_motion(math.pi)
        self.assertGreater(forward, 0.)
        self.assertLess(lateral, 0.)

    def test_push_home_reduces_forward_speed_for_lateral_centering(self):
        with patch.object(orbit_policy, "OrbitVision"):
            policy = flow_policy.Policy({"side": "A", "camera": {}})
        policy.phase = "push_into_goal"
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
        first, second, third, fourth = (disk(1, x) for x in (1.28, 1.04, .80, .55))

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
        updated = disk(1, .78)
        act(.6, updated, fourth)
        self.assertIs(instance.lock, updated)
        self.assertEqual(instance.target_switches, 2)
        act(.8, fourth)
        self.assertIs(instance.lock, updated)
        act(1.2, fourth)
        self.assertEqual(instance.phase, "scan")
        self.assertIsNone(instance.lock)
        act(1.4, fourth)
        self.assertEqual(instance.phase, "approach_target")
        self.assertIs(instance.lock, fourth)
        self.assertEqual(instance.target_switches, 0)
        fifth = disk(1, .44)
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
            self.assertEqual(policy.phase, "orbit_behind_piece")
        policy.last_seen = .8
        policy._place(.8, math.pi, 0., True, False)
        self.assertEqual(policy.phase, "push_toward_goal")


    def test_rear_clearance_does_not_interrupt_final_home_alignment(self):
        with patch.object(orbit_policy, "OrbitVision") as vision:
            for angle in (-154., -100.):
                with self.subTest(angle=angle):
                    policy = flow_policy.Policy({"side": "A", "camera": {}})
                    target = disk(10, .30)
                    yaw = math.radians(angle)
                    policy.reset_id, policy.stamp = 0, None
                    policy._stalled = lambda *_: False
                    policy._lock(target, 0., yaw=yaw)
                    vision.return_value.inspect.return_value = ((target,), {}, {}, (), .82)
                    vision.return_value.wall_offsets.return_value = {(1, -1): .10}
                    for time_s, phase in ((.2, "orbit_behind_piece"), (.4, "orbit_behind_piece"), (.6, "orbit_behind_piece")):
                        policy.act(dict(time_s=time_s, image_time_s=time_s, reset_id=0,
                                        rgb=np.zeros((8, 8, 3), np.uint8),
                                        yaw_from_start_rad=yaw, gyro_z_rad_s=0.))
                        self.assertEqual(policy.phase, phase)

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
            self.assertEqual(instance.phase, "reverse_after_push")
            self.assertEqual(instance.push_result["reason"], "accel_braking_pulse")
            self.assertEqual(instance.push_result["mean_m_s2"], -2.5)
            self.assertTrue(all(pwm < 0 for pwm in action["motor_pwm"]))

    def test_configurable_braking_pulse_detects_weaker_forward_deceleration(self):
        with patch.object(orbit_policy, "OrbitVision"):
            for settings, expected in [({}, False), (dict(impact_skip=0, impact_window=2,
                    impact_mean=.8, impact_median=.75, impact_peak=1.2), True)]:
                policy = flow_policy.Policy(dict(side="A", camera={}, opening=settings))
                policy.forward_commanded = True
                policy._braking_pulse([0.] * 20)
                self.assertIsNone(policy._braking_pulse([-.9]))
                self.assertEqual(policy._braking_pulse([-.9]) is not None, expected)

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
            instance._enter("reverse_after_push", 60.1)
            tick(60.2)
            self.assertEqual(instance.phase, "reverse_after_push")
            tick(62.)
            tick(62.2)
            self.assertEqual(instance.phase, "orbit_side")
            self.assertTrue(instance.raiding)
            self.assertIs(instance.lock, high)

    def test_timed_out_orbit_scans_without_restarting_opening(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            instance._lock(disk(10, .4), 0.)
            instance.wall = None
            action = instance._orbit(18., 0., 0., False)
            self.assertEqual(instance.phase, "scan")
            self.assertEqual(action, orbit_policy.STOP)

    def test_scan_turns_one_way_in_thirty_degree_steps(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            instance._begin_scan(0.)
            instance.disks, instance.in_goals = (), {}
            self.assertEqual(instance._seek_target(0., 0., 0., fresh=True), orbit_policy.STOP)
            turning = instance._seek_target(.5, 0., 0., fresh=True)["motor_pwm"]
            self.assertEqual(sum(turning), 0)
            self.assertLess(turning[0], turning[1])
            self.assertEqual(instance._seek_target(1., math.pi/6, 0., fresh=True), orbit_policy.STOP)
            self.assertEqual(instance._seek_target(1.49, math.pi/6, 0., fresh=True), orbit_policy.STOP)
            self.assertNotEqual(instance._seek_target(1.5, math.pi/6, 0., fresh=True), orbit_policy.STOP)
            self.assertAlmostEqual(instance.scan_steps.heading, math.pi/3)

    def test_scan_ignores_target_until_turn_and_dwell_are_complete(self):
        with patch.object(orbit_policy, "OrbitVision"):
            instance = orbit_policy.Policy({"side": "A", "camera": {}})
            instance._begin_scan(0.)
            instance.disks, instance.in_goals = (), {}
            instance._seek_target(0., 0., 0., fresh=True)
            instance._seek_target(.5, 0., 0., fresh=True)
            instance.disks = (disk(10, .4),)
            instance._seek_target(.7, .3, .8, fresh=True)
            instance._seek_target(.9, math.pi/6, 0., fresh=True)
            instance._seek_target(1.39, math.pi/6, 0., fresh=True)
            self.assertIsNone(instance.lock)
            instance._seek_target(1.4, math.pi/6, 0., fresh=True)
            self.assertEqual(instance.phase, "orbit_behind_piece")

    def test_scan_approaches_any_projected_box_and_retracks_after_rotating(self):
        with patch.object(orbit_policy, "OrbitVision"):
            for team in (None, "B"):
                target = disk(None, .55, team)
                instance = orbit_policy.Policy({"side": "A", "camera": {}})
                instance._begin_scan(0.)
                instance.disks, instance.in_goals = (target,), {}
                instance._seek_target(.2, 0., 0., fresh=True)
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
