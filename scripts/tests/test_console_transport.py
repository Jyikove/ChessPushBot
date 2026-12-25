"""In-memory console transport checks. No camera, motor, sockets or SSH."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest

from chessbot.console_wire import write_packet
from mac_console import CommandBuffer, Link, MotorLog, TaskLog, WebConsole


class TransportTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.log = MotorLog(self.path)
        self.addCleanup(self.log.close)
        self.link = link = Link.__new__(Link)
        link.motor_log = self.log
        link.task_log = TaskLog(self.path / "latest.jsonl")
        link.outbox = CommandBuffer()
        self.addCleanup(link.outbox.close)
        link.serial = 0
        link.done = threading.Event()
        link.error = link.log_error = ""
        link.status = (dict(mode="manual", stamp=10.), time.monotonic())
        link.process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO())

    def console(self):
        server = WebConsole.__new__(WebConsole)
        server.link = self.link
        server.vision = SimpleNamespace(frame=lambda: None, error="")
        server.lock = threading.Lock()
        server.owner, server.sequence, server.last_web_keys = "client", 1, ""
        return server

    def test_zero_is_preserved_and_superseded_nonzero_not_replayed(self):
        for i, keys in enumerate(("w", "wd", "", "", "a", "d")):
            self.link.heartbeat(keys, 5., web_seq=i)
        self.assertEqual(self.link.outbox.get()["keys"], "")
        self.assertEqual(self.link.outbox.get()["keys"], "d")
        self.assertIsNone(self.link.outbox.held)

    def test_stops_supersede_keys_and_even_a_full_queue(self):
        for order in ("manual_off", "pause", "stop", "quit"):
            with self.subTest(order=order):
                self.link.outbox = CommandBuffer()
                for _ in range(8):
                    self.assertIsNotNone(self.link.action("start"))
                self.assertIsNone(self.link.action("start"))
                self.link.heartbeat("w", 1.)
                self.assertIsNotNone(self.link.action(order))
                self.assertEqual(self.link.outbox.get()["command"], order)
                self.assertFalse(self.link.outbox.actions)
                self.assertIsNone(self.link.outbox.held)

    def test_stop_never_downgraded_and_quit_is_terminal(self):
        self.link.action("pause")
        self.link.action("manual_off")
        self.assertEqual(self.link.outbox.get()["command"], "pause")
        self.link.action("stop")
        self.link.action("start")
        self.link.action("pause")
        self.link.action("manual_off")
        self.assertEqual(self.link.outbox.get()["command"], "stop")
        self.assertFalse(self.link.outbox.actions)
        self.link.action("quit")
        self.assertIsNone(self.link.action("stop"))
        self.assertIsNone(self.link.action("manual_on"))
        self.assertEqual(self.link.outbox.get()["command"], "quit")
        self.assertFalse(self.link.outbox.actions)

    def test_keys_while_previous_ping_is_flushing(self):
        entered = threading.Event()
        resume = threading.Event()
        complete = threading.Event()
        writes = []

        class Sink:
            def write(self, data):
                writes.append(json.loads(data))

            def flush(self):
                if len(writes) == 1:
                    entered.set()
                    resume.wait(timeout=2.)
                if len(writes) == 3:
                    complete.set()

        self.link.process.stdin = Sink()
        self.link.heartbeat("w", 10., web_seq=1)
        writer = threading.Thread(target=self.link.write, daemon=True)
        writer.start()
        self.assertTrue(entered.wait(timeout=1.))
        self.link.heartbeat("", 10., web_seq=2)
        self.link.heartbeat("a", 10., web_seq=3)
        resume.set()
        self.assertTrue(complete.wait(timeout=1.))
        self.link.outbox.close()
        writer.join(timeout=1.)
        self.assertFalse(writer.is_alive())
        self.assertEqual([m["keys"] for m in writes], ["w", "", "a"])
        self.assertEqual([m["web_seq"] for m in writes], [1, 2, 3])

    def test_web_sequence_and_timestamp_on_key_changes(self):
        server = self.console()
        for i, keys in enumerate(("w", "w", ""), 2):
            code, _ = server.exchange(dict(client="client", seq=i, command="ping", stamp=10., keys=keys))
            self.assertEqual(code, 200)
        code, _ = server.exchange(dict(client="client", seq=3, command="ping", stamp=10., keys="w"))
        self.assertEqual(code, 409)
        self.assertEqual(self.link.outbox.get()["keys"], "")
        self.log.close()
        rows = [json.loads(s) for s in self.log.path.read_text().splitlines()]
        self.assertEqual([(r["web_seq"], r["keys"]) for r in rows], [(2, "w"), (4, "")])
        self.assertLessEqual(rows[0]["mac_monotonic_s"], rows[1]["mac_monotonic_s"])

    def test_pause_does_not_renew_task_and_is_sent_even_without_fresh_telemetry(self):
        server = self.console()
        for i, lag in enumerate((0., 1.), 2):
            self.link.status = (dict(mode="task", stamp=10.), time.monotonic() - lag)
            self.link.action("resume", 10.)
            self.link.heartbeat("w", 10.)
            code, _ = server.exchange(dict(client="client", seq=i, command="pause", stamp=10.))
            self.assertEqual(code, 200)
            self.assertEqual(self.link.outbox.get()["command"], "pause")
            self.assertFalse(self.link.outbox.actions)
            self.assertIsNone(self.link.outbox.release)
            self.assertIsNone(self.link.outbox.held)

    def test_stale_telemetry_allows_release_but_not_new_presses(self):
        self.link.status = (dict(mode="manual", stamp=10.), time.monotonic() - 1.)
        self.link.heartbeat("w", 10.)
        server = self.console()
        for i, keys in enumerate(("", "d"), 2):
            server.exchange(dict(client="client", seq=i, command="ping", keys=keys, stamp=10.))
        release = self.link.outbox.get()
        self.assertEqual((release["keys"], release["stamp"]), ("", 0))
        self.assertIsNone(self.link.outbox.held)

    def test_failed_takeover_revokes_automatic_control_and_never_renews_it(self):
        server = self.console()
        for i, (lag, full, action) in enumerate(((0., False, "manual_on"),
                                                 (1., False, "stop"), (0., True, "stop")), 2):
            self.link.status = (dict(mode="task", stamp=10.), time.monotonic() - lag)
            if full:
                for _ in range(8):
                    self.link.action("resume", 10.)
            server.exchange(dict(client="client", seq=i, command="manual_on", stamp=10.))
            self.assertEqual(self.link.outbox.get()["command"], action)
            self.assertFalse(self.link.outbox.actions)
            self.assertIsNone(self.link.outbox.release)

    def test_even_final_packet_is_logged_without_overwriting_latest_task(self):
        self.link.task_log.path.write_text("previous")
        stream = self.link.process.stdout
        writes = [dict(event="motor_write", wheel_id=i, batch=1, pi_monotonic_s=1., pwm=i+10)
                  for i in range(4)]
        write_packet(stream, dict(mode="manual", stamp=1., motor_events=writes), b"")
        write_packet(stream, dict(motor_events=[dict(event="motor_target", pwm=[0]*4)]), b"")
        stream.seek(0)
        self.link.read()
        self.log.close()
        events = [json.loads(s) for s in self.log.path.read_text().splitlines()]
        self.assertEqual([e["wheel_id"] for e in events if e["event"] == "motor_write"], [0, 1, 2, 3])
        self.assertEqual(events[-2]["event"], "motor_target")
        self.assertNotIn("motor_events", self.link.status[0])
        self.assertEqual(self.link.task_log.path.read_text(), "previous")

    def test_invalid_log_event_does_not_silence_subsequent_writes(self):
        self.log.receive(dict(motor_events=[dict(event="bad", value=float("nan")),
                                            dict(event="motor_write", ok=False)]))
        self.log.close()
        self.assertIn("Motor log", self.log.error)
        self.assertEqual(json.loads(self.log.path.read_text().splitlines()[0])["event"], "motor_write")
