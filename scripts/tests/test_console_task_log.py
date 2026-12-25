import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mac_console import TaskLog


class ConsoleTaskLogTest(unittest.TestCase):
    def test_preserves_last_task_until_next_confirmed_start(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "console_logs" / "latest.jsonl"
            log = TaskLog(path)
            log.receive({"mode": "idle", "ack": 1})
            self.assertFalse(path.exists())
            log.receive({"task_events": [{"event": "start", "task_id": 2}]})
            log.receive({"mode": "task", "task_id": 2, "stamp": 7., "elapsed": .5,
                         "state": "ORBIT_BEHIND_PIECE", "paused": False, "yaw_rad": 0.,
                         "turn_deg_s": 0., "decel_peak": 0., "camera_fps": 15., "processing_fps": 10.,
                         "task_snapshot": {"target": "piece"}})
            log.receive({"task_events": [{"event": "recovery", "task_id": 2},
                                         {"event": "end", "task_id": 2}]})
            log.receive({"mode": "idle", "ack": 6})
            entries = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["event"] for row in entries], ["start", "sample", "recovery", "end"])
            self.assertEqual(entries[1]["detail"]["target"], "piece")
            self.assertIn("mac_received_at", entries[0])
            log = TaskLog(path)
            log.receive({"mode": "idle", "ack": 1})
            self.assertEqual(len(path.read_text().splitlines()), 4)
            log.receive({"task_events": [{"event": "start", "task_id": 1}]})
            log.disconnect("SSH disconnected")
            entries = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["event"] for row in entries], ["start", "end"])
            self.assertEqual({row["task_id"] for row in entries}, {1})
