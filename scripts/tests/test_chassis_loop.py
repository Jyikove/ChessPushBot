"""Motor authority and control timing under delayed perception. No device access."""
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chessbot.console_flow import FlowTask, PatrolGuard, steering_velocity
from chessbot.console_pi import Controls, PushHeading, MANUAL_HEARTBEAT, MAX_EVENTS, MotorEvents, Telemetry
from chessbot.drive import Drive, STOP
from chessbot.motor import Motors
from duelbot.execution.drive import HeadingDrive, motor_action


class ChassisTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.now = 100.
        clock = patch("chessbot.console_pi.time.monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        self.imu, self.camera = Mock(), Mock()
        self.yaw = 0.
        self.imu.latest.side_effect = lambda **_: SimpleNamespace(
            time=self.now, yaw_rad=self.yaw, gyro_z_rad_s=0.)
        self.camera.latest.side_effect = lambda: SimpleNamespace(time=self.now, sequence=2)
        self.profile = Path(folder.name) / "wheels.json"
        self.profile.write_text(json.dumps(dict(version=1, pwm=55, confirmed=list("wasd"),
            wheel_gains=[1]*4, trims=dict.fromkeys("wasd", [0., 0.]))))
        self.drive = Drive(self.profile, .32, .11, fast_pwm=100)
        self.motors = Mock()
        self.c = Controls(self.motors, self.imu, self.camera,
                          {"max_camera_age_s": .25, "max_imu_age_s": .15}, self.drive)
        self.task = Mock(steering=None)
        self.decision = ((.2, 0., 0.), "DRIVE_FROM_START", [], [], {})
        self.task.tick.return_value = self.decision

    def send(self, order, **data):
        self.c.command({"command": order, "stamp": self.now, **data})

    def vision(self):
        return self.c.tick_task(self.task, self.c.generation, self.camera.latest(), None, self.now)

    def flow_decision(self, phase, forward, lateral=0., turn=0., percent=100, recovery=None):
        task = object.__new__(FlowTask)
        task.timeline, task.sonar, task.elapsed = self.c.timeline, None, 0.
        policy = task.policy = Mock(phase=phase, lock=None)
        policy.opening = {"task_speed_percent": percent}
        policy.stall_full_power.return_value = False
        policy.recovery.active = recovery
        policy.drain_exception_tick.return_value = ([], [])
        action = motor_action((forward, lateral), turn)
        policy.act.return_value = action
        policy.steering_request = (action, HeadingDrive(forward, lateral, 0., bias=turn))
        self.imu.latest.side_effect = lambda **_: SimpleNamespace(
            time=self.now, yaw_rad=self.yaw, gyro_z_rad_s=0., acceleration=())
        self.c.tick_task(task, self.c.generation, self.camera.latest(), Mock(), self.now)

    def test_approach_stays_full_and_only_push_slows_for_heading_error(self):
        self.send("start")
        self.drive.trims["w"] = [.02, .08]
        for phase in ("approach_target", "push_toward_goal", "push_into_goal"):
            with self.subTest(phase=phase):
                self.yaw = 0.
                self.flow_decision(phase, .08, .025)
                first = self.c.last_pwm
                self.assertEqual(max(map(abs, first)), 100)
                self.assertGreater(len(set(first)), 1)
                self.yaw = .08
                self.now += .02
                self.c.chassis_tick()
                self.assertNotEqual(self.c.last_pwm, first)
                self.assertEqual(max(map(abs, self.c.last_pwm)), 100 if phase == "approach_target" else 86)
                self.flow_decision(phase, 0.)
                self.assertEqual(self.c.last_pwm, STOP)

    def test_push_wrap_integral_clamp_and_sample_timing(self):
        control = PushHeading()
        target = HeadingDrive(.25, 0., -math.pi)
        sample = SimpleNamespace(yaw_rad=math.radians(177), gyro_z_rad_s=0., time=0.)
        for i in range(250):
            sample.time = i*.02
            request, peak = control.adjust(target, sample, 100)
        self.assertAlmostEqual(peak, 100)
        self.assertEqual(request.bias, control.MAX_I)
        sample.yaw_rad = math.radians(-177)
        for dt in (0., .4):
            sample.time += dt
            control.adjust(target, sample, 100)
            self.assertEqual(control.correction, control.MAX_I)
        sample.time += .02
        control.adjust(target, sample, 100)
        self.assertLess(control.correction, control.MAX_I)

    def test_push_turn_priority_and_resume(self):
        self.send("start")
        self.flow_decision("push_toward_goal", .25, .04)
        for deg, peak in [(2,100),(5,82),(8,55),(9,None),(6,None),(5,82),(2,100)]:
            self.now += .02
            self.yaw = math.radians(deg)
            self.c.chassis_tick()
            pwm = self.c.last_pwm
            if peak is None:
                self.assertTrue(0 < pwm[0] == pwm[1] == -pwm[2] == -pwm[3] < 55)
            else:
                self.assertEqual(max(map(abs,pwm)), peak)
        self.assertLess(self.c.push_heading.correction,0)
        self.send("pause")
        self.assertEqual(self.c.last_pwm, STOP)
        self.assertEqual(self.c.push_heading.correction,0)

    def test_push_stop_expires_before_slow_inference_and_logs_window_once(self):
        self.send("start")
        self.now += .45
        self.send("ping")
        self.now += .46
        def decision(forward, view):
            detail = {"push_observation": view, "cruise_percent": 100}
            self.task.tick.return_value = ((forward, 0., 0.), "PUSH_TOWARD_GOAL", [], [], detail)
            self.vision()
        decision(.16, {"observing": False, "next_s": 1.})
        self.assertAlmostEqual(self.motors.apply.call_args.kwargs["deadline"], 101.)
        self.now = 101.
        self.c.chassis_tick()
        self.assertEqual(self.c.last_pwm, STOP)
        self.send("ping")
        self.now = 101.12
        decision(0., {"observing": True, "start_s": 1.})
        self.assertEqual(self.c.last_pwm, STOP)
        for self.now in (101.31, 101.41):
            decision(.16, {"observing": False, "next_s": 2.,
                           "result": {"start_s": 1., "reason": "not_visible"}})
            self.assertEqual(max(map(abs, self.c.last_pwm)), 100)
        events = [e for e in self.c.task_events if e["event"] == "push_observation"]
        self.assertEqual(len(events), 1)

    def test_cruise_respects_task_slider_and_does_not_amplify_other_actions(self):
        self.send("start")
        self.flow_decision("push_into_goal", .08, percent=65)
        self.assertEqual(max(map(abs, self.c.last_pwm)), 65)
        self.c.chassis_tick()
        self.assertEqual(max(map(abs, self.c.last_pwm)), 65)
        for phase, speed, turn, recovery in (
                ("approach_target", 0., .35, None), ("push_into_goal", -.10, 0., None),
                ("drive_from_start", .10, 0., None), ("orbit_behind_piece", .1, 0., None),
                ("push_toward_goal", .09, 0., SimpleNamespace(phase="escape_blockage"))):
            self.flow_decision(phase, speed, turn=turn, recovery=recovery)
            self.assertIsNone(self.c.task_snapshot["cruise_percent"])
            self.assertTrue(0 < max(map(abs, self.c.last_pwm)) < 100)

    def test_immediate_press_then_stale_release_stops_without_a_camera_tick(self):
        self.send("manual_on")
        self.send("ping", keys="w", web_seq=2)
        self.assertTrue(all(self.c.last_pwm))
        self.assertLessEqual(self.motors.apply.call_args.kwargs["deadline"], self.now + .15)
        self.send("ping", stamp=self.now - 1., keys="", web_seq=3)
        self.c.chassis_tick()
        self.motors.apply.assert_called_with(STOP)
        self.assertFalse(self.c.keys)
        events = self.c.motor_events.drain()
        self.assertEqual([(x["web_seq"], x["keys"]) for x in events if x["event"] == "manual_input"],
                         [(2, "w"), (3, "")])

    def test_no_repeat_without_heartbeat_even_with_fresh_sensors(self):
        self.send("manual_on")
        self.send("ping", keys="w")
        self.now += MANUAL_HEARTBEAT - .01
        self.c.chassis_tick()
        self.assertEqual(self.motors.apply.call_args.kwargs["deadline"], 100.+MANUAL_HEARTBEAT)
        self.now += .02
        self.send("ping", keys="w")
        self.c.chassis_tick()
        self.assertEqual(self.c.mode, "idle")
        self.motors.apply.assert_called_with(STOP)

    def test_task_cannot_keep_driving_on_failed_takeover_or_mode_mismatch(self):
        for order in ("manual_on", "manual_off"):
            self.send("start")
            self.vision()
            self.assertTrue(any(self.c.last_pwm))
            self.send(order, stamp=1.)
            self.assertEqual((self.c.mode, self.c.last_pwm), ("idle", STOP))
        self.send("manual_on")
        self.send("ping", keys="a")
        self.send("pause")
        self.assertEqual((self.c.mode, self.c.last_pwm), ("idle", STOP))

    def test_stopped_or_paused_inflight_policy_result_cannot_rearm(self):
        for order in ("stop", "pause", "manual_on"):
            self.send("stop")
            self.send("start")
            self.task.tick.side_effect = None
            self.vision()
            self.assertTrue(any(self.c.last_pwm))
            entered, release = threading.Event(), threading.Event()
            def delayed(*args):
                entered.set()
                release.wait(timeout=2.)
                return self.decision
            self.task.tick.side_effect = delayed
            results = []
            worker = threading.Thread(target=lambda: results.append(self.vision()))
            worker.start()
            try:
                self.assertTrue(entered.wait(timeout=1.))
                self.send(order, stamp=self.now if order == "manual_on" else 0.)
                self.assertTrue(worker.is_alive())
                self.motors.apply.assert_called_with(STOP)
                if order == "pause":
                    self.assertTrue(self.c.timeline.paused)
                    self.send("resume")
                if order == "stop":
                    self.send("start")
            finally:
                release.set()
                worker.join(timeout=1.)
            self.assertEqual(results, [None])
            self.c.chassis_tick()
            self.assertEqual((self.c.motion, self.c.last_pwm), (None, STOP))

    def test_heading_changes_between_frames_without_extending_old_camera_data(self):
        self.send("start")
        self.task.steering = (HeadingDrive(.2, 0., 0.), .8)
        self.vision()
        first = self.c.last_pwm
        self.now += .12
        self.yaw = .27
        self.c.chassis_tick()
        self.assertNotEqual(first, self.c.last_pwm)
        self.assertEqual(self.c.last_pwm,
                         self.drive.command(steering_velocity(self.task.steering, self.imu.latest())))
        self.assertAlmostEqual(self.motors.apply.call_args.kwargs["deadline"], 100.25)
        self.now += .14
        self.c.chassis_tick()
        self.assertEqual(self.c.last_pwm, STOP)
        self.assertIsNone(self.c.motion)
        self.task.tick.assert_called_once()

    def test_turn_in_band_does_not_restart_until_new_decision(self):
        self.send("start")
        self.task.steering = (HeadingDrive(0., 0., 1., brake_band=.15), 1.)
        self.vision()
        self.assertTrue(any(self.c.last_pwm))
        self.yaw = 1.05
        self.c.chassis_tick()
        self.assertEqual(self.c.last_pwm, STOP)
        self.yaw = 1.4
        self.c.chassis_tick()
        self.assertEqual(self.c.last_pwm, STOP)

    def test_patrol_sonar_can_cut_power_before_next_image_without_affecting_push(self):
        sonar = Mock()
        sonar.observation.return_value = (True, 700)
        self.send("start")
        self.task.patrol_guard = PatrolGuard(self.now + .08, sonar)
        self.task.tick.return_value = ((.145, 0., 0.), "PATROL_FORWARD", [], [], {})
        self.vision()
        self.assertEqual(self.motors.apply.call_args.kwargs["deadline"], self.now + .08)
        self.now += .02
        sonar.observation.return_value = (True, 250)
        self.c.chassis_tick()
        self.assertEqual(self.c.last_pwm, STOP)
        sonar.observation.return_value = (True, 600)
        self.c.chassis_tick()
        self.assertEqual(self.c.last_pwm, STOP)
        self.vision()
        self.assertTrue(any(self.c.last_pwm))
        self.now += .07
        self.c.chassis_tick()
        self.assertEqual(self.c.last_pwm, STOP)
        self.task.tick.return_value = ((.12, 0., 0.), "PUSH_INTO_GOAL", [], [], {})
        sonar.observation.return_value = (True, 180)
        self.vision()
        self.assertTrue(any(self.c.last_pwm))

    def test_zero_and_full_power_do_not_get_heading_overrides(self):
        self.send("start")
        self.task.steering = (HeadingDrive(.2, 0., 1.), .5)
        for speed, expected in ((0., STOP), (.1, (100,)*4)):
            self.task.tick.return_value = ((speed, 0., 0.), "APPROACH_TARGET", [], [], {"full_power": bool(speed)})
            self.vision()
            self.c.chassis_tick()
            self.assertEqual(self.c.last_pwm, expected)

    def test_imu_gap_stops_and_does_not_replay_old_motion(self):
        self.send("start")
        self.vision()
        latest = self.imu.latest.side_effect
        self.imu.latest.side_effect = lambda **_: None
        self.c.chassis_tick()
        self.assertIsNotNone(self.c.sensor_retry_since)
        self.imu.latest.side_effect = latest
        self.c.chassis_tick()
        self.assertEqual(self.c.last_pwm, STOP)
        self.assertIsNone(self.c.motion)

    def test_hardware_error_during_idle_stop_repeats_reaches_main_thread(self):
        self.send("start")
        self.c.motors = Motors(.4)
        self.c.motors.error = OSError("injected stop error")
        self.c.run_chassis()
        self.assertTrue(self.c.closed.is_set())
        self.assertIn("injected stop error", str(self.c.chassis_error))
        self.assertEqual(self.c.mode, "idle")
        self.assertIsNone(self.c.timeline)
        self.assertEqual(self.c.task_events[-1]["event"], "end")

    def test_telemetry_overwrite_preserves_events_and_reports_overflow(self):
        telemetry = Telemetry(BytesIO(), self.c)
        events = MotorEvents()
        for i in range(MAX_EVENTS + 2):
            events.append(dict(event="motor_write", batch=i))
        telemetry.publish(dict(motor_events=events.drain()), None)
        telemetry.publish(dict(motor_events=[dict(event="last_write")]), None)
        packet = telemetry.next_packet[0]["motor_events"]
        self.assertEqual(packet[0], dict(event="motor_log_gap", dropped=3))
        self.assertEqual(packet[-1]["event"], "last_write")
