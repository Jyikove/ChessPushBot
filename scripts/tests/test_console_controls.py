"""Check the new motor-authority transitions without opening any Pi device."""
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chessbot import task_settings
from chessbot.console_flow import FlowTask
from chessbot.console_pi import Controls, LEASE_SECONDS, TaskClock, Telemetry, manual_velocity
from chessbot.console_wire import read_packet, write_packet
from chessbot.drive import Drive, STOP
from chessbot.watchdog import ExceptionMonitor


class ConsoleControlsTest(unittest.TestCase):
    def setUp(self):
        self.now = 1000.
        self.motors = Mock()
        self.imu = Mock()
        self.imu.latest.side_effect = lambda **_: SimpleNamespace(time=self.now)
        self.imu.zero_heading.return_value = True
        self.camera = Mock()
        self.camera.latest.side_effect = lambda: SimpleNamespace(time=self.now)
        self.controls = Controls(self.motors, self.imu, self.camera,
                                 {"max_camera_age_s": .25, "max_imu_age_s": .15})
        clock = patch("chessbot.console_pi.time.monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def action(self, order, **kwargs):
        self.controls.command({"command": order, "stamp": self.now, **kwargs})

    def test_retired_stage_speed_settings_do_not_change_unified_speed(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "task.json"
            path.write_text(json.dumps({"timing_scan_half_timeout": 9, "timing_scan_full_timeout": 24,
                                        "stage_side_push": 85, "stage_extract": 23,
                                        "timing_side_extract_timeout": 10, "timing_start_strip_extract_timeout": 15,
                                        "spin_percent": 50, "orbit_radius": .32}))
            settings = task_settings.load(path)
            self.assertEqual(settings["task_speed_percent"], 100)
            self.assertEqual(settings["spin_percent"], 50)
            self.assertEqual(settings["orbit_radius"], .32)
            self.assertEqual(settings["timing_leave_home"], 1.5)
            self.assertNotIn("stage_extract", settings)
            self.assertNotIn("timing_scan_half_timeout", settings)
            self.assertEqual(settings["timing_scan_full_timeout"], 24)

    def test_start_zeros_heading_and_expires_at_120_seconds(self):
        self.action("switch")
        self.assertEqual(self.controls.team, "blue")
        self.action("start")
        self.imu.zero_heading.assert_called_once_with()
        self.assertEqual(self.controls.mode, "task")
        self.now += 120
        self.action("ping")  # An expired lease cannot be revived by a late packet.
        self.assertEqual(self.controls.mode, "idle")
        self.assertIsNone(self.controls.state)
        self.assertEqual(self.controls.elapsed, 120)
        self.motors.apply.assert_called_with(STOP)

    def test_time_limit_with_fresh_lease(self):
        self.action("start")
        self.now += 120
        self.controls.lease = self.now + LEASE_SECONDS
        self.controls.expire(self.now)
        self.assertEqual((self.controls.mode, self.controls.notice), ("idle", "120 s complete"))

    def test_pause_freezes_task_and_watchdog_timers_without_restarting(self):
        self.action("start")
        p = self.controls
        timeline, generation = p.timeline, p.generation
        p.state = "APPROACH_TARGET"
        profile = {"states": {"approach_target": (.5, "target")}, "actions": {"push": (.6, "finish")}}
        with ExceptionMonitor(profile, clock=lambda: timeline.elapsed(self.now), simulated=True) as monitor:
            monitor.transition("approach_target", "push")
            self.now += .2
            self.action("pause")
            self.motors.apply.assert_called_with(STOP)
            for _ in range(310):
                self.now += .4
                self.action("ping")
                p.expire(self.now)
            monitor.synchronize()
            self.assertEqual(monitor.drain(), [])
            self.assertAlmostEqual(p.task_elapsed(self.now), .2)
            self.assertEqual((p.generation, p.mode, p.state), (generation, "task", "APPROACH_TARGET"))
            self.action("resume")
            self.assertIs(p.timeline, timeline)
            self.imu.zero_heading.assert_called_once_with()
            self.now += .41
            monitor.synchronize()
            self.assertEqual({report.code for report in monitor.drain()}, {"STATE_TIMEOUT", "ACTION_TIMEOUT"})
        self.now += 119.41
        p.lease = self.now + LEASE_SECONDS
        p.expire(self.now)
        self.assertEqual((p.mode, p.elapsed), ("idle", 120.))

    def test_paused_task_rejects_buffered_camera_and_imu_on_resume(self):
        p = self.controls
        p.drive = Mock()
        p.drive.command.return_value = (42, 42, 42, 42)
        task = Mock()
        task.tick.return_value = ((.12, 0., 0.), "APPROACH_TARGET", [], [], {})
        self.action("start")
        token = p.generation
        self.action("pause")
        old_frame = SimpleNamespace(time=self.now)
        self.assertIsNone(p.tick_task(task, token, old_frame, None, self.now))
        self.now += .2
        self.action("resume")
        self.assertIsNone(p.tick_task(task, token, old_frame, None, old_frame.time))
        new_frame = SimpleNamespace(time=self.now, sequence=2)
        self.imu.latest.side_effect = lambda **_: SimpleNamespace(time=old_frame.time)
        self.assertIsNone(p.tick_task(task, token, new_frame, None, old_frame.time))
        task.tick.assert_not_called()
        self.imu.latest.side_effect = lambda **_: SimpleNamespace(time=self.now)
        p.tick_task(task, token, new_frame, None, old_frame.time)
        self.imu.latest.assert_called_with(after=self.now)
        self.motors.apply.assert_called_with((42, 42, 42, 42), deadline=ANY)
        self.assertEqual(p.state, "APPROACH_TARGET")

    def test_inference_deadline_retry_auto_resumes_with_new_samples(self):
        p = self.controls
        p.drive = Mock()
        p.drive.command.return_value = (42,)*4
        task = Mock()
        self.action("start")
        token = p.generation

        def delayed(*args):
            self.now += .16
            return (.12, 0., 0.), "ORBIT_BEHIND_PIECE", [], [], {}

        task.tick.side_effect = delayed
        first = SimpleNamespace(time=self.now, sequence=1)
        p.tick_task(task, token, first, None, first.time)
        self.motors.apply.assert_called_with(STOP)
        task.hold_motion.assert_called_with(self.now, discard_command=True)
        self.assertEqual((p.mode, p.generation), ("task", token))
        event = p.task_events[-1]
        self.assertEqual((event["event"], event["stage"]), ("sensor_retry", "after_policy"))
        self.assertGreater(event["imu_age_s"], .15)
        self.assertLess(event["camera_age_s"], .25)

        self.action("ping")
        self.now += .06
        task.tick.side_effect = None
        task.tick.return_value = ((.12, 0., 0.), "ORBIT_BEHIND_PIECE", [], [], {})
        buffered = SimpleNamespace(time=first.time + .1, sequence=2)
        self.assertIsNone(p.tick_task(task, token, buffered, None, first.time))
        self.motors.apply.assert_called_with(STOP)
        second = SimpleNamespace(time=self.now, sequence=3)
        p.tick_task(task, token, second, None, first.time)
        self.motors.apply.assert_called_with((42,)*4, deadline=ANY)
        self.assertFalse(p.timeline.paused)
        self.assertEqual((p.mode, p.state), ("task", "ORBIT_BEHIND_PIECE"))
        self.assertEqual([e["event"] for e in p.task_events][-3:], ["sensor_recovered", "resume", "state"])

    def test_pause_during_sensor_retry_blocks_automatic_resume(self):
        p = self.controls
        self.action("start")
        token = p.generation
        p.retry_sensors(self.now, p.sensor_age(self.now, None, None), "waiting_for_data")
        self.action("pause")
        self.now += .1
        self.action("ping")
        task = Mock()
        frame = SimpleNamespace(time=self.now, sequence=2)
        self.assertIsNone(p.tick_task(task, token, frame, None, self.now))
        task.tick.assert_not_called()
        self.assertTrue(p.timeline.paused)
        self.motors.apply.assert_called_with(STOP)

    def test_persistent_sensor_loss_has_bounded_retry(self):
        p = self.controls
        self.action("start")
        p.retry_sensors(self.now, p.sensor_age(self.now, None, None), "waiting_for_data")
        for _ in range(6):
            self.now += .35
            self.action("ping")
            p.expire(self.now)
        self.assertEqual((p.mode, p.notice), ("idle", "Sensor retry timed out"))
        self.motors.apply.assert_called_with(STOP)

    def test_task_events_survive_telemetry_frame_replacement(self):
        self.action("start", id=3)
        self.action("pause")
        self.action("resume")
        self.action("stop")
        events = self.controls.task_events
        self.assertEqual([event["event"] for event in events], ["start", "pause", "resume", "end"])
        self.assertEqual(len({event["task_id"] for event in events}), 1)
        self.assertEqual(events[0]["command_id"], 3)
        telemetry = Telemetry(BytesIO(), self.controls)
        telemetry.publish({"task_events": events[:2]}, b"old")
        telemetry.publish({"task_events": events[2:]}, b"new")
        packet, image = telemetry.next_packet
        self.assertEqual(packet["task_events"], events)
        self.assertEqual(image, b"new")
        telemetry.publish({"task_events": []}, None)
        telemetry.finish()
        telemetry.send()
        telemetry.output.seek(0)
        packet, jpeg = read_packet(telemetry.output)
        self.assertEqual(packet["task_events"], events)
        self.assertEqual(jpeg, b"")

    def test_automatic_actions_share_one_speed_factor(self):
        task = object.__new__(FlowTask)
        task.timeline, task.elapsed = TaskClock(0.), 0.
        task.sonar = None
        task.policy = Mock()
        task.policy.phase, task.policy.lock = "orbit_behind_piece", None
        task.policy.opening = {"task_speed_percent": 80}
        task.policy.act.return_value = {"motor_pwm": [-144] * 4}
        task.policy.drain_exception_tick.return_value = ([], [])
        task.policy.recovery.active = SimpleNamespace(phase="reverse_to_retry")
        sample = SimpleNamespace(yaw_rad=0., gyro_z_rad_s=0., acceleration=[])
        image = SimpleNamespace(time=.1)
        recovery, *_ = task.tick(.1, image, sample, rgb=Mock())
        task.policy.recovery.active = None
        normal, *_ = task.tick(.2, image, sample, rgb=Mock())
        self.assertAlmostEqual(recovery[0], -.17 * .8, delta=.001)
        self.assertEqual(normal, recovery)

    def test_paused_lease_expiration_cannot_be_resumed(self):
        self.action("start")
        self.now += .2
        self.action("pause")
        self.now += LEASE_SECONDS + .01
        self.action("resume")
        self.assertEqual((self.controls.mode, self.controls.notice), ("idle", "Connection expired"))
        self.assertAlmostEqual(self.controls.elapsed, .2)
        self.motors.apply.assert_called_with(STOP)

    def test_manual_exit_and_late_keys_do_not_restart_motion(self):
        self.action("start")
        token = self.controls.generation
        self.action("manual_on")
        self.assertGreater(self.controls.generation, token)
        self.assertIsNone(self.controls.state)
        self.action("ping", keys="wak")
        self.assertEqual(manual_velocity(self.controls.keys), (.32, .32, 2.9))
        self.action("manual_off")
        self.action("ping", keys="wak")
        self.assertEqual((self.controls.mode, self.controls.keys), ("idle", ""))
        self.motors.apply.assert_called_with(STOP)

    def test_stale_start_and_disconnect(self):
        self.action("start", stamp=self.now - 2)
        self.assertEqual(self.controls.mode, "idle")
        self.action("manual_on")
        self.now += LEASE_SECONDS + .01
        self.controls.expire(self.now)
        self.assertEqual(self.controls.mode, "idle")
        self.motors.apply.assert_called_with(STOP)
        self.controls.close()
        self.assertTrue(self.controls.closed.is_set())

    def test_fast_drive_scales_mixed_wheels_together_and_keeps_fine_control(self):
        path = Mock()
        path.read_text.return_value = json.dumps(dict(version=1, pwm=55, confirmed=list("wasd"),
            wheel_gains=[1, 1, 1, 1], trims=dict.fromkeys("wasd", [0., 0.])))
        normal = Drive(path, .32, .11)
        fast = Drive(path, .32, .11, fast_pwm=100)
        for key in "wasdkl":
            self.assertEqual(max(map(abs, fast.command(manual_velocity(key)))), 100)
        self.assertEqual(fast.command(manual_velocity("wsadkl")), STOP)
        self.assertEqual(fast.command((.01, 0., .05)), normal.command((.01, 0., .05)))
        self.assertEqual(fast.command((.16, .16, 0.)), (0, 100, 100, 0))
        self.assertEqual(normal.command((-.04, 0., 0.), full_power=True), (-100,)*4)
        self.assertEqual(normal.command((0., 0., 0.), full_power=True), STOP)
        self.assertEqual(fast.command((.05, .05, 0.), full_power=True), (0, 100, 100, 0))
        self.assertLess(fast.travel_seconds(5., .22), 5.)
        self.assertAlmostEqual(fast.travel_seconds(5., .05), 5.)
        self.assertAlmostEqual(normal.travel_seconds(5., .22), 5.)

    def test_motor_output_requires_matching_live_authority(self):
        p = self.controls
        nonzero = (30,)*4
        p.lease = self.now + LEASE_SECONDS
        for mode in ("idle", "orbit", "calibration"):
            p.mode = mode
            p.keys = "w"
            for source in (mode, "task", "manual"):
                p.apply_motor_output(nonzero, source=source)
                self.motors.apply.assert_called_with(STOP)
        p.mode = "idle"
        self.action("start")
        p.apply_motor_output(nonzero, source="manual")
        self.motors.apply.assert_called_with(STOP)
        p.apply_motor_output(nonzero, source="task")
        self.motors.apply.assert_called_with(nonzero, deadline=ANY)
        self.action("pause")
        p.apply_motor_output(nonzero, source="task")
        self.motors.apply.assert_called_with(STOP)
        self.action("stop")
        self.action("manual_on")
        p.apply_motor_output(nonzero, source="manual")
        self.motors.apply.assert_called_with(STOP)
        self.action("ping", keys="w")
        p.apply_motor_output(nonzero, source="manual")
        self.motors.apply.assert_called_with(nonzero, deadline=ANY)
        self.now += LEASE_SECONDS
        p.apply_motor_output(nonzero, source="manual")
        self.motors.apply.assert_called_with(STOP)

    def test_unattended_trial_is_rejected_and_saved_profile_still_works(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "wheel.json"
        base = {key: [0., 0.] for key in "wasd"}
        path.write_text(json.dumps(dict(version=1, pwm=55, confirmed=list("wasd"),
                                       wheel_gains=[1]*4, trims=base)))
        drive = self.controls.drive = Drive(path, .32, .11, fast_pwm=100)
        self.imu.latest.side_effect = lambda **_: SimpleNamespace(time=self.now, yaw_rad=0.)
        draft = {**base, "w": [.07, -.11]}
        params = dict(key="w", duration=.4, request="trial", trims=draft, base=base)
        forward = manual_velocity("w")
        original = drive.command(forward)
        self.action("cal_trial", calibration=params)
        self.assertFalse(self.controls.cal_result["ok"])
        self.assertEqual(self.controls.mode, "idle")
        self.motors.apply.assert_not_called()
        trial = drive.command(forward, trims=draft)
        self.assertNotEqual(trial, original)
        self.assertEqual(drive.command(forward), original)
        self.action("cal_save", calibration=params)
        self.assertTrue(self.controls.cal_result["ok"])
        self.action("start")
        self.assertEqual(self.controls.mode, "task")
        self.assertEqual(drive.command(forward), trial)
        self.action("cal_save", calibration=params)
        self.assertFalse(self.controls.cal_result["ok"])
        self.action("stop")
        self.action("cal_save", calibration=params)
        self.assertFalse(self.controls.cal_result["ok"])
        loaded = Drive(path, .32, .11, fast_pwm=100)
        self.assertEqual(loaded.command(forward), trial)
        self.assertEqual(Drive(path, .32, .11).trims, base)
        self.assertEqual(loaded.command(manual_velocity("k")), drive.command(manual_velocity("k")))

    def test_saved_task_and_orbit_parameters_load_in_a_new_console(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wheel.json"
            trims = {key: [0., 0.] for key in "wasd"}
            path.write_text(json.dumps(dict(version=1, pwm=55, confirmed=list("wasd"),
                                            wheel_gains=[1]*4, trims=trims)))
            drive = Drive(path, .32, .11, fast_pwm=100)
            settings = self.controls.settings
            self.controls = Controls(self.motors, self.imu, self.camera, settings, drive)
            base = self.controls.opening
            values = {**base, "seconds": 4.2, "orbit_radius": .31, "timing_leave_home": 2.3}
            self.controls.mode = "orbit"
            self.controls.keys = "a"
            self.action("settings_save", calibration=dict(base=base, values=values))
            self.assertFalse(self.controls.cal_result["ok"])
            self.assertFalse(self.controls.settings_path.exists())
            self.controls.keys = ""
            self.action("settings_save", calibration=dict(base=base, values=values))
            self.assertTrue(self.controls.cal_result["ok"])
            restored = Controls(self.motors, self.imu, self.camera, settings, Drive(path, .32, .11))
            self.assertEqual(restored.opening, values)

    def test_wire_roundtrip(self):
        wire = BytesIO()
        write_packet(wire, {"mode": "idle", "state": None}, b"\xff\xd8")
        wire.seek(0)
        self.assertEqual(read_packet(wire), ({"mode": "idle", "state": None}, b"\xff\xd8"))
        self.assertIsNone(read_packet(wire))


if __name__ == "__main__":
    unittest.main()
