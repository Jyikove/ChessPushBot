from contextlib import ExitStack
import json
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

SIM=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(SIM/"runtime"),str(SIM.parent/"scripts")]
from chessbot.watchdog import ExceptionMonitor
from duel_physics import DuelPhysics


class DualCarTest(unittest.TestCase):
    def setUp(self):
        camera=json.loads((SIM/"resources/camera/camera_profile.json").read_text())
        self.env=DuelPhysics(camera,77,"baseline",render=False)
        self.addCleanup(self.env.close)

    def test_wheel_inputs_advance_both_cars_on_same_clock(self):
        env=self.env
        starts=env.d.xpos[list(env.cars)].copy()
        for _ in range(3):
            env.controls([{"motor_pwm":[120]*4},{"motor_pwm":[150]*4}])
        xy=env.d.xpos[list(env.cars)]
        self.assertGreater(xy[0,0],starts[0,0])
        self.assertLess(xy[1,0],starts[1,0])
        self.assertAlmostEqual(env.time,.3)
        self.assertEqual(env.sensor_packet(0)["time_s"],env.sensor_packet(1)["time_s"])
        self.assertFalse({"pose","opponent","score"} & env.sensor_packet(1).keys())
        for slot in (0, 1):
            accel=env.sensor_packet(slot)["accel_x_m_s2"]
            self.assertEqual(len(accel),10)
            self.assertTrue(np.isfinite(accel).all())
            self.assertGreater(np.mean(accel),0.)

    def test_both_accelerometers_follow_the_cad_mount_site(self):
        env = self.env
        for suffix, car in zip(("", "_B"), env.cars, strict=True):
            site = env.m.site("imu_body" + suffix)
            sensor = env.m.sensor("imu_accel" + suffix)
            self.assertEqual(env.m.site_bodyid[site.id], car)
            self.assertEqual(env.m.sensor_objid[sensor.id], site.id)
            np.testing.assert_allclose(site.pos, [-.0255, 0., .126877], atol=1e-6)

    def test_finer_integration_only_special_cases_wheel_floor_contacts(self):
        env = self.env
        self.assertAlmostEqual(env.m.opt.timestep, 1 / 480)
        ground_pairs = {}
        for first, second, solref in zip(env.m.pair_geom1, env.m.pair_geom2, env.m.pair_solref, strict=True):
            self.assertEqual(first, env.floor)
            ground_pairs[env.m.geom(second).name] = tuple(solref)
        expected = {f"support_{i}{suffix}": (.10, 1.) for suffix in ("", "_B") for i in range(4)}
        self.assertEqual(ground_pairs, expected)
        env.controls([{"motor_pwm": [0] * 4}] * 2)
        self.assertAlmostEqual(env.d.time, .1)
        self.assertEqual(len(env.sensor_packet(0)["accel_x_m_s2"]), 10)

    def test_referee_reset_preserves_pieces_and_match_time(self):
        env=self.env
        for address in env.qpos:
            env.d.qpos[address+1]+=.3
        before=env.d.qpos.copy()
        piece_addresses=env.m.jnt_qposadr[env.m.body_jntadr[env.pieces]]
        env._reset_cars()
        self.assertEqual(env.time,0.)
        self.assertEqual(env.epoch,1)
        self.assertEqual(env.sensor_packet(0)["accel_x_m_s2"],[])
        for address,start in zip(env.qpos,env.spawn,strict=True):
            np.testing.assert_array_equal(env.d.qpos[address:address+7],start)
        for address in piece_addresses:
            np.testing.assert_array_equal(env.d.qpos[address:address+7],before[address:address+7])

    def test_opposing_drives_register_physical_contact(self):
        env=self.env
        for address,x in zip(env.qpos,(1.2,1.8),strict=True):
            env.d.qpos[address:address+2]=[x,.35]
        mujoco.mj_forward(env.m,env.d)
        for _ in range(15):
            env.controls([{"motor_pwm":[160]*4}]*2)
        self.assertGreater(len(env.collisions),0)
        self.assertGreater(env.contact_steps,0)

    def test_head_on_contact_with_no_state_exit_reports_on_both_cars(self):
        env = self.env
        for address, x in zip(env.qpos, (1.2, 1.8), strict=True):
            env.d.qpos[address:address+2] = [x, .35]
        mujoco.mj_forward(env.m, env.d)
        profile = {"states": {"approach": [1.5, "orbit_started"]}, "actions": {}}
        with ExitStack() as stack:
            monitors = [stack.enter_context(ExceptionMonitor(
                profile, clock=lambda: env.time, simulated=True)) for _ in env.cars]
            for monitor in monitors:
                monitor.transition("approach")
            for _ in range(15):
                env.controls([{"motor_pwm": [160]*4}]*2)
            self.assertGreater(env.contact_steps, 0)
            for monitor in monitors:
                monitor.synchronize()
                [report] = monitor.drain()
                self.assertEqual((report.code, report.waiting_for, report.cause),
                                 ("STATE_TIMEOUT", "orbit_started", "unknown"))

    def test_placed_piece_counts_with_actual_floor_contact(self):
        env=self.env
        joint_id=env.m.body_jntadr[env.pieces[0]]
        start=env.m.jnt_qposadr[joint_id]
        env.d.qpos[start:start+2]=[.2,1.]
        mujoco.mj_forward(env.m,env.d)
        env.controls([{"motor_pwm":[0]*4}]*2)
        self.assertEqual(env.scoreboard()["A"]["points"],10)

    def test_body_guard_blocks_side_and_rear_while_preserving_front_opening(self):
        env = self.env
        for suffix, car in zip(("", "_B"), env.cars, strict=True):
            visual = env.m.geom("guard_visual"+suffix).id
            self.assertEqual(env.m.geom_bodyid[visual], car)
            self.assertEqual(env.m.geom_contype[visual], 0)
        visual = env.m.geom("guard_visual").id
        mesh = env.m.geom_dataid[visual]
        start = env.m.mesh_vertadr[mesh]
        vertices = env.m.mesh_vert[start:start+env.m.mesh_vertnum[mesh]]
        world = vertices @ env.d.geom_xmat[visual].reshape(3,3).T + env.d.geom_xpos[visual]
        body = (world-env.d.xpos[env.car]) @ env.d.xmat[env.car].reshape(3,3)
        np.testing.assert_allclose(body.min(axis=0), [-.1125,-.0895,.0045], atol=1e-7)
        np.testing.assert_allclose(body.max(axis=0), [.1025,.0895,.0245], atol=1e-7)
        disk = env.m.geom("piece_00_geom").id
        joint = env.m.jnt_qposadr[env.m.body_jntadr[env.pieces[0]]]
        guards = [i for i in range(env.m.ngeom)
                  if env.m.geom_bodyid[i]==env.car and env.m.geom(i).name.startswith("guard_")
                  and env.m.geom_contype[i]]
        for x, y, region in ((.065, .116, "left_rail"), (.065, -.116, "right_rail"),
                             (-.141, 0., "rear_rail"), (.14, 0., None)):
            env.d.qpos[joint:joint+3] = env.d.xpos[env.car] + [x,y,.0085]
            mujoco.mj_forward(env.m,env.d)
            hits = {env.m.geom(g).name for g in guards
                    if mujoco.mj_geomDistance(env.m,env.d,g,disk,.03,None) < 0.}
            self.assertEqual(hits, {"guard_"+region} if region else set())
