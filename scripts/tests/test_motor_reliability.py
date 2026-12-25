"""Exercise the real PWM driver against a fake SMBus. No device access."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from chessbot import motor

FORWARD = (100, 96, 85, 89)
TURN = (-50, -50, 50, 50)
STOP = motor.STOPPED


class FakeBus:
    def __init__(self):
        self.wheels = [0] * 4
        self.writes = []
        self.ignored = set()
        self.faults = set()
        self.closed = False

    def write_i2c_block_data(self, address, register, data):
        assert not self.closed
        assert (address, register) == (0x2B, 0x01)
        wheel, sign, magnitude = data
        pwm = -magnitude if sign else magnitude
        self.writes.append((wheel, pwm))
        n = len(self.writes)
        if n in self.faults:
            raise OSError("simulated I2C failure")
        if n not in self.ignored:
            self.wheels[wheel] = pwm

    def close(self):
        self.closed = True


class MotorReliabilityTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        clock = SimpleNamespace(monotonic=lambda: self.now, sleep=lambda delay: None)
        with_clock = patch.object(motor, "time", clock)
        with_clock.start()
        self.addCleanup(with_clock.stop)
        self.events = []
        self.m = motor.Motors(.4, on_write=self.events.append)
        self.bus = self.m.bus = FakeBus()

    def tick(self, now):
        self.now = now
        with self.m.lock:
            self.m._service()

    def test_same_motion_is_retried_without_renewing_watchdog(self):
        self.bus.ignored.add(2)
        self.m.apply(FORWARD)
        self.assertEqual(self.bus.wheels, [100, 0, 85, 89])
        self.tick(.049)
        self.assertEqual(len(self.bus.writes), 4)
        self.tick(.050)
        self.assertEqual(tuple(self.bus.wheels), FORWARD)
        self.assertEqual(self.m.deadline, .4)
        self.assertEqual([e["reason"] for e in self.events], ["command"]*4 + ["refresh"]*4)
        self.tick(.4)
        self.assertEqual(tuple(self.bus.wheels), STOP)
        self.assertTrue(self.m.expired)
        self.assertIsNone(self.m.deadline)
        with self.assertRaisesRegex(RuntimeError, "expired"):
            self.m.apply(FORWARD)
        self.assertEqual(tuple(self.bus.wheels), STOP)

    def test_stop_repeats_after_silent_single_wheel_loss(self):
        self.bus.ignored.add(7)
        self.m.apply(FORWARD)
        self.m.apply(STOP)
        self.assertEqual(self.bus.wheels, [0, 0, 85, 0])
        self.assertIsNone(self.m.deadline)
        self.tick(.011)
        self.assertEqual(tuple(self.bus.wheels), STOP)
        self.tick(.022)
        self.tick(.1)
        for _ in range(10):
            self.m.apply(STOP)
        self.assertEqual(self.bus.writes[4:], list(enumerate(STOP))*3)

    def test_new_command_cancels_old_stop_repeats(self):
        self.m.apply(FORWARD)
        self.m.apply(STOP)
        self.m.apply(TURN)
        self.tick(.02)
        self.tick(.08)
        self.assertEqual(self.bus.writes[8:], list(enumerate(TURN))*2)
        self.assertEqual([e["pwm"] for e in self.events[-4:]], list(TURN))

    def test_malformed_command_stops_instead_of_leaving_old_wheels_running(self):
        self.m.apply(FORWARD)
        with self.assertRaisesRegex(RuntimeError, "four signed"):
            self.m.apply((10, 10))
        self.assertEqual(tuple(self.bus.wheels), STOP)
        self.assertEqual(self.bus.writes[4:], list(enumerate(STOP))*3)

    def test_renewal_cannot_extend_past_authority(self):
        self.m.apply(FORWARD, deadline=.08)
        self.now = .06
        self.m.apply(FORWARD, deadline=.08)
        self.tick(.08)
        self.assertEqual(tuple(self.bus.wheels), STOP)
        self.m.apply(FORWARD, deadline=.08)
        self.assertEqual(tuple(self.bus.wheels), STOP)
        self.m.apply(TURN, deadline=.5)
        self.assertEqual(tuple(self.bus.wheels), TURN)

    def test_bus_delay_crossing_authority_aborts_partial_command(self):
        write = self.bus.write_i2c_block_data
        def delay(*args):
            write(*args)
            self.now += .01
        self.bus.write_i2c_block_data = delay
        self.m.apply(TURN, deadline=.015)
        self.assertEqual(self.bus.writes[:2], list(enumerate(TURN))[:2])
        self.assertEqual(self.bus.writes[2:], list(enumerate(STOP)))
        self.assertEqual(tuple(self.bus.wheels), STOP)
        self.assertFalse(self.m.expired)

    def test_partial_write_immediately_stops_all_wheels_and_latches_fault(self):
        self.bus.faults.update({3, 4})  # command fails; first emergency zero also fails
        with self.assertRaisesRegex(RuntimeError, "I2C failure"):
            self.m.apply(FORWARD)
        self.assertEqual(tuple(self.bus.wheels), STOP)
        self.assertEqual(self.bus.writes[3:], list(enumerate(STOP))*3)
        self.assertIsNone(self.m.deadline)
        self.assertIsNone(self.m.last)
        self.assertEqual([e["wheel_id"] for e in self.events if not e["ok"]], [2, 0])
        self.assertEqual(self.events[2]["error"], "simulated I2C failure")
        with self.assertRaises(RuntimeError):
            self.m.apply(TURN)
        self.assertEqual(tuple(self.bus.wheels), STOP)

    def test_stop_write_error_does_not_skip_other_wheels(self):
        self.bus.faults.add(6)
        self.m.apply(FORWARD)
        with self.assertRaisesRegex(RuntimeError, "Stop write failed"):
            self.m.apply(STOP)
        self.assertEqual(self.bus.writes[4:8], list(enumerate(STOP)))
        self.assertEqual(tuple(self.bus.wheels), STOP)
        self.assertIsNotNone(self.m.error)

    def test_refresh_failure_in_watchdog_stops_and_latches(self):
        self.m.apply(FORWARD)
        self.bus.faults.add(6)
        self.now = .05
        with patch.object(self.m.done, "wait", side_effect=[False, True]):
            self.m.watch()
        self.assertEqual(tuple(self.bus.wheels), STOP)
        self.assertIsNotNone(self.m.error)
        with self.assertRaises(RuntimeError):
            self.m.apply(FORWARD)

    def test_broken_logging_cannot_change_motor_output(self):
        def broken_log(_):
            raise BufferError
        self.m.on_write = broken_log
        self.m.apply(FORWARD)
        self.assertEqual(tuple(self.bus.wheels), FORWARD)
        self.m.apply(STOP)
        self.assertEqual(tuple(self.bus.wheels), STOP)

    def test_shutdown_forces_zero_burst_even_if_software_reports_stopped(self):
        module = SimpleNamespace(SMBus=lambda _: self.bus)
        with patch.dict(sys.modules, smbus=module):
            with self.m:
                self.assertEqual(self.bus.writes, list(enumerate(STOP))*3)
                self.bus.wheels[0] = 80
                self.bus.ignored.add(13)
        self.assertTrue(self.bus.closed)
        self.assertEqual(tuple(self.bus.wheels), STOP)
        self.assertEqual(self.bus.writes[12:], list(enumerate(STOP))*3)

    def test_startup_fault_always_closes_bus(self):
        self.bus.faults.update({1, 5, 9})
        module = SimpleNamespace(SMBus=lambda _: self.bus)
        with patch.dict(sys.modules, smbus=module):
            with self.assertRaisesRegex(RuntimeError, "Could not stop motors"):
                self.m.__enter__()
        self.assertTrue(self.bus.closed)
        self.assertEqual(self.bus.writes, list(enumerate(STOP))*3)


if __name__ == "__main__":
    unittest.main()
