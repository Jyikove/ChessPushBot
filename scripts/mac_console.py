"""Local web console for the Raspbot, using the camera and IMU telemetry."""
import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Full, Queue
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import webbrowser

import cv2
import numpy as np

from chessbot.console_wire import read_packet
from chessbot.console_vision import ConsoleVision, draw_push_goal, flow_preview

HERE = Path(__file__).resolve().parent
TASK_LOG_PATH = HERE.parent.parent / "console_logs" / "latest.jsonl"
# The Mac console and the simulation use the same state names and card positions.
sys.path.insert(0, str(HERE.parent))
from sim.runtime.flowchart import LIVE_LANES, LIVE_NODES, canonical_phase, phase_label


class TaskLog:
    """Persist only the last task confirmed by the Pi. Frames stay out of the log."""

    def __init__(self, path):
        self.path = path
        self.task_id = None

    def write(self, entry, mode="a"):
        received = datetime.now().astimezone().isoformat(timespec="milliseconds")
        with self.path.open(mode, encoding="utf-8") as stream:
            stream.write(json.dumps(dict(entry, mac_received_at=received), ensure_ascii=False) + "\n")

    def receive(self, status):
        for entry in status.get("task_events", ()):
            task_id, event = entry["task_id"], entry["event"]
            if event == "start":
                self.task_id = None
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.write(entry, "w")
                self.task_id = task_id
            elif task_id == self.task_id:
                self.write(entry)
                if event == "end":
                    self.task_id = None
        if self.task_id is not None and status.get("task_id") == self.task_id:
            self.write(dict(event="sample", task_id=self.task_id,
                            pi_monotonic_s=status["stamp"], elapsed_s=status["elapsed"],
                            state=status["state"], paused=status["paused"], yaw_rad=status["yaw_rad"],
                            turn_deg_s=status["turn_deg_s"], decel_peak=status["decel_peak"],
                            camera_fps=status["camera_fps"], processing_fps=status["processing_fps"],
                            camera_sequence=status.get("sequence"), detail=status.get("task_snapshot")))

    def disconnect(self, reason):
        if self.task_id is not None:
            self.write(dict(event="end", task_id=self.task_id, reason="SSH disconnected",
                            connection_detail=reason or None))
            self.task_id = None


class MotorLog:
    """One trace per SSH session. No image or disk I/O on the command path."""

    def __init__(self, directory):
        name = datetime.now().strftime("motor-%Y%m%d-%H%M%S-") + secrets.token_hex(4)
        self.path = directory / (name + ".jsonl")
        self.error = ""
        self.pending = Queue(maxsize=1024)
        self.worker = threading.Thread(target=self._write, name="motor-log", daemon=True)
        self.worker.start()

    def record(self, *events):
        if not events:
            return
        try:
            self.pending.put_nowait((time.monotonic(), datetime.now().astimezone(), events))
        except Full:
            self.error = "Motor log queue full: incomplete trace"

    def receive(self, status):
        events = status.get("motor_events") or ()
        rows = [v for v in events if isinstance(v, dict)] if isinstance(events, (list, tuple)) else []
        if status.get("mode") in ("task", "manual") or rows:
            snapshot = {k: status[k] for k in ("mode", "state", "task_id", "ack", "yaw_rad",
                                               "turn_deg_s", "paused") if k in status}
            rows.append(dict(event="telemetry", pi_monotonic_s=status.get("stamp"), **snapshot))
        self.record(*rows)

    def _write(self):
        while True:
            item = self.pending.get()
            if item is None:
                return
            at, wall, events = item
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as stream:
                    for event in events:
                        row = dict(event, mac_monotonic_s=at, mac_time=wall.isoformat(timespec="milliseconds"))
                        try:
                            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        except (ValueError, TypeError) as error:
                            self.error = f"Motor log: {error}"
            except OSError as error:
                self.error = f"Motor log: {error}"

    def close(self):
        try:
            self.pending.put(None, timeout=.2)
        except Full:
            self.error = "Motor log queue full: incomplete trace"
        self.worker.join(timeout=.5)


class CommandBuffer:
    """Coalesce held keys but always deliver a key-up before another press."""
    STOPS = {"manual_off": 1, "pause": 2, "stop": 3, "quit": 4}

    def __init__(self):
        self.condition = threading.Condition()
        self.actions = deque()
        self.release = self.held = None
        self.closing = False
        self.done = False

    def put(self, message):
        order = message["command"]
        with self.condition:
            if self.done or self.closing:
                return False
            if order in self.STOPS:
                # A later, weaker request must not replace a queued shutdown or stop.
                previous = self.actions[0] if self.actions else None
                self.actions.clear()
                self.held = self.release = None
                if previous and self.STOPS.get(previous["command"], 0) > self.STOPS[order]:
                    self.actions.append(previous)
                    return False
                self.actions.append(message)
                self.closing = order == "quit"
            elif order == "ping":
                if message["keys"]:
                    self.held = message
                else:
                    self.release = message
                    self.held = None
            else:
                if len(self.actions) >= 8:
                    return False
                self.held = None
                self.actions.append(message)
            self.condition.notify()
            return True

    def get(self):
        with self.condition:
            self.condition.wait_for(lambda: self.done or self.actions or self.release or self.held)
            if self.done:
                return None
            if self.actions and self.actions[0]["command"] in self.STOPS:
                return self.actions.popleft()
            if self.release:
                message, self.release = self.release, None
            elif self.actions:
                message = self.actions.popleft()
            else:
                message, self.held = self.held, None
            return message

    def close(self):
        with self.condition:
            self.done = True
            self.condition.notify_all()


class Link:
    def __init__(self, host, remote):
        self.host, self.remote = host, remote
        self.process = subprocess.Popen(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
             "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=2",
             host, remote],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.status = None
        self.frame = None
        self.error = ""
        self.log_error = ""
        self.task_log = TaskLog(TASK_LOG_PATH)
        self.motor_log = MotorLog(TASK_LOG_PATH.parent)
        self.outbox = CommandBuffer()
        self.done = threading.Event()
        self.serial = 0
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.writer = threading.Thread(target=self.write, daemon=True)
        self.reader.start()
        self.writer.start()
        threading.Thread(target=self.read_errors, daemon=True).start()

    def read(self):
        try:
            while not self.done.is_set():
                packet = read_packet(self.process.stdout)
                if packet is None:
                    break
                status, jpeg = packet
                received = time.monotonic()
                self.motor_log.receive(status)
                status.pop("motor_events", None)
                if "mode" in status:
                    self.status = (status, received)
                    if jpeg:
                        self.frame = (status, jpeg)
                try:
                    self.task_log.receive(status)
                    if self.task_log.task_id is not None:
                        self.log_error = ""
                except (OSError, KeyError, ValueError, TypeError) as error:
                    self.log_error = f"Task log: {error}"
        except (OSError, ValueError, EOFError) as error:
            self.error = str(error)
        finally:
            try:
                self.task_log.disconnect(self.error)
            except OSError as error:
                self.log_error = f"Task log: {error}"
            self.done.set()
            self.outbox.close()

    def read_errors(self):
        for line in self.process.stderr:
            message = line.decode(errors="replace").strip()
            if message:
                self.error = message

    def action(self, order, stamp=0., calibration=None, *, web_seq=None):
        self.serial += 1
        message = dict(command=order, id=self.serial, stamp=stamp, web_seq=web_seq)
        if calibration is not None:
            message["calibration"] = calibration
        return message["id"] if self.outbox.put(message) else None

    def heartbeat(self, keys, stamp, trims=None, *, web_seq=None):
        if self.status is not None:
            self.outbox.put(dict(command="ping", stamp=stamp, keys=keys, trims=trims, web_seq=web_seq))

    def write(self):
        try:
            last_keys = ""
            while (message := self.outbox.get()) is not None:
                self.process.stdin.write((json.dumps(message) + "\n").encode())
                self.process.stdin.flush()
                keys = message.get("keys", "")
                if message["command"] != "ping" or keys != last_keys:
                    self.motor_log.record(dict(event="ssh_send", command=message["command"],
                                               command_id=message.get("id"), keys=keys,
                                               web_seq=message["web_seq"], pi_stamp=message["stamp"]))
                last_keys = keys
        except (OSError, ValueError):
            self.done.set()
            self.outbox.close()

    def close(self):
        self.action("quit")
        try:
            self.process.wait(timeout=1.2)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.reader.join(timeout=.4)
        self.done.set()
        self.outbox.close()
        self.writer.join(timeout=.4)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()
        self.motor_log.close()


@dataclass(frozen=True)
class DisplayFrame:
    sequence: int
    raw: bytes
    display: bytes
    processed: bool
    camera_time: float | None = None
    front_boundary_m: float | None = None


def save_shot(frame, directory):
    directory.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + secrets.token_hex(3)
    with TemporaryDirectory(dir=directory, prefix=".shot-") as staging:
        folder = Path(staging)
        (folder / "raw.jpg").write_bytes(frame.raw)
        (folder / "vision.jpg").write_bytes(frame.display)
        folder.rename(directory / name)
    return name


class DisplayVision:
    def __init__(self, link, models, fp16):
        self.link = link
        self.history = deque(maxlen=32)
        self.lock = threading.Lock()
        self.error = ""
        self.models, self.fp16 = models, fp16
        threading.Thread(target=self.run, daemon=True).start()

    def frame(self, sequence=None):
        with self.lock:
            if sequence is None:
                return self.history[-1] if self.history else None
            return next((frame for frame in reversed(self.history) if frame.sequence == sequence), None)

    def run(self):
        vision = None
        try:
            vision = ConsoleVision(self.models, self.fp16) if self.models else flow_preview()
        except (OSError, ValueError, RuntimeError) as error:
            self.error = f"Vision: {error}"
        last = None
        sequence = 0
        while not self.link.done.is_set():
            frame = self.link.frame
            if frame is None or frame is last:
                time.sleep(.012)
                continue
            last = frame
            status, jpeg = frame
            try:
                image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                front_boundary_m = None
                if vision is not None:
                    threshold = status.get("opening", {}).get("detector_confidence")
                    if threshold is not None:
                        vision.detector_confidence = threshold
                    if self.models:
                        image = vision.render(image)
                    else:
                        team = "A" if status["team"] == "red" else "B"
                        yaw = status.get("yaw_rad")
                        image = vision.render(image, team, yaw if yaw is not None else 0.)
                        front_boundary_m = vision.front_boundary_distance()
                draw_push_goal(image, status)
                if status.get("mode") == "orbit" and (status.get("orbit") or {}).get("box"):
                    x, y, u, v = map(round, status["orbit"]["box"])
                    cv2.rectangle(image, (x, y), (u, v), (0, 200, 255), 3)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if ok:
                    sequence += 1
                    pair = DisplayFrame(sequence, jpeg, encoded.tobytes(), vision is not None,
                                        status.get("camera_time"), front_boundary_m)
                    with self.lock:
                        self.history.append(pair)
            except (cv2.error, ValueError, RuntimeError, IndexError) as error:
                self.error = f"Vision: {error}"


VEHICLE_PHASES = {
    "SEARCH_PIECE": "PATROL_FORWARD", "APPROACH_PIECE": "APPROACH_TARGET",
    "RETURN_COLLECT_PIECE": "PUSH_TOWARD_GOAL",
    "PUSH_PIECES": "PUSH_INTO_GOAL",
}
from chessbot.task_settings import FIELDS

COMMANDS = {"orbit_lock", "settings_save", "start", "pause", "resume", "stop", "reset", "switch",
            "manual_on", "manual_off", "quit", "cal_save", "cal_trial"}


def chart_html():
    lanes = []
    for title, rows in LIVE_LANES:
        cards = []
        for slot in rows:
            phases = slot if isinstance(slot, tuple) else (slot,)
            nodes = "".join(f'<span id="{p}">{escape(phase_label(p))}</span>' for p in phases)
            cards.append(f'<div class="phase-row">{nodes}</div>')
        lanes.append(f'<div class="lane"><h3>{escape(title)}</h3>{"".join(cards)}</div>')
    return "".join(lanes)


class WebConsole(ThreadingHTTPServer):
    def __init__(self, port, link, vision):
        super().__init__(("127.0.0.1", port), ConsoleRequest)
        self.link, self.vision = link, vision
        self.shot_dir = HERE.parent.parent / "shot"
        self.prefix = "/" + secrets.token_urlsafe(24) + "/"
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.url = self.origin + self.prefix
        page = (HERE / "mac_console.html").read_text().replace("<!--PHASES-->", chart_html())
        settings_page = (HERE / "task_settings.html").read_text().replace("/*FIELDS*/", json.dumps(FIELDS))
        page = page.replace("<!--TASK_SETTINGS-->", settings_page)
        page = page.replace("<!--ORBIT-->", (HERE / "orbit_calibration.html").read_text())
        self.page = page.replace("<!--CALIBRATION-->", (HERE / "wheel_calibration.html").read_text()).encode()
        self.lock = threading.Lock()
        self.owner = None
        self.last_seen = 0.
        self.sequence = 0
        self.last_web_keys = ""

    def exchange(self, msg):
        client, seq, order = msg["client"], msg["seq"], msg["command"]
        keys, stamp = msg.get("keys", ""), msg.get("stamp", 0)
        if (not isinstance(client, str) or not 1 <= len(client) <= 64 or type(seq) is not int
                or order not in COMMANDS | {"join", "release", "ping", "reconnect"}
                or not isinstance(keys, str) or any(k not in "wasdkl" for k in keys)
                or type(stamp) not in (float, int)):
            raise ValueError("Invalid console input")
        with self.lock:
            now = time.monotonic()
            if order in ("join", "reconnect"):
                if self.owner != client and self.owner and now - self.last_seen < 2:
                    return 409, {"message": "Console in use in another tab"}
                if self.owner != client:
                    self.sequence = 0
                self.owner = client
            if self.owner != client or seq <= self.sequence:
                return 409, {"message": "Session ended. Reload to reconnect."}
            self.last_seen, self.sequence = now, seq
            current = self.link.status
            live = bool(current and now-current[1] < .6 and not self.link.done.is_set())
            status = current[0] if live else {}
            # Echo only a timestamp already observed by the browser. Delayed input expires on the Pi.
            stamp = min(stamp, status.get("stamp", 0))
            if order != "ping" or keys != self.last_web_keys:
                self.link.motor_log.record(dict(event="web_input", command=order, keys=keys, web_seq=seq,
                                                pi_stamp=stamp, live=live, mode=status.get("mode")))
            self.last_web_keys = keys
            if order == "reconnect":
                self.link.close()
                self.link = Link(self.link.host, self.link.remote)
                self.vision = DisplayVision(self.link, self.vision.models, self.vision.fp16)
                live, status = False, {}
            elif order == "release":
                self.owner = None
                self.link.action("stop", web_seq=seq)
            elif order == "quit":
                self.link.action("quit", web_seq=seq)
                self.owner = None
            elif order in COMMANDS:
                if order == "manual_on" and not live:
                    # Losing telemetry during takeover must not leave the task running.
                    self.link.action("stop", web_seq=seq)
                elif live or order in CommandBuffer.STOPS:
                    if order not in CommandBuffer.STOPS and order != "manual_on":
                        self.link.heartbeat("", stamp, web_seq=seq)
                    cal = msg.get("calibration") if order in ("cal_save", "cal_trial", "settings_save") else None
                    if order in ("cal_save", "cal_trial", "settings_save") and not isinstance(cal, dict):
                        raise ValueError("Missing calibration")
                    queued = self.link.action(order, stamp, cal, web_seq=seq)
                    if order == "manual_on" and queued is None:
                        self.link.action("stop", web_seq=seq)
            elif order == "ping":
                # Stale telemetry strips both movement and the renewal timestamp.
                self.link.heartbeat(keys if status.get("mode") in ("manual", "orbit") else "", stamp,
                                    msg.get("trims"), web_seq=seq)
            phase = status.get("state") if status.get("mode") == "task" else None
            recovery = (status.get("task_snapshot") or {}).get("recovery") if phase else None
            phase = canonical_phase(recovery.upper() if recovery else phase)
            phase = VEHICLE_PHASES.get(phase, phase)
            frame = self.vision.frame()
            front_boundary_m = None
            if live and frame and frame.camera_time is not None and 0. <= status["stamp"] - frame.camera_time <= .35:
                front_boundary_m = frame.front_boundary_m
            return 200, dict(status=status, front_boundary_m=front_boundary_m, phase=phase if phase in LIVE_NODES else None,
                             phase_label=phase_label(phase) if phase else None,
                             frame=frame.sequence if live and frame else 0,
                             processed=bool(frame and frame.processed),
                             message=(self.link.log_error or self.link.motor_log.error or self.vision.error) if live
                             else self.link.error or "Waiting for SSH telemetry")


class ConsoleRequest(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, code, data, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def route(self):
        if self.headers.get("Host") != self.server.origin.removeprefix("http://"):
            return None
        path = self.path.partition("?")[0]
        return path[len(self.server.prefix):] if path.startswith(self.server.prefix) else None

    def do_GET(self):
        route = self.route()
        if route == "":
            self.reply(200, self.server.page, "text/html; charset=utf-8")
        elif route and route.startswith("frame/") and route[6:].isascii() and route[6:].isdecimal() and len(route) <= 24:
            frame = self.server.vision.frame(int(route[6:]))
            if frame is None:
                return self.send_error(404)
            self.reply(200, frame.display, "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self):
        route = self.route()
        if route not in {"control", "shot"} or self.headers.get("Origin") != self.server.origin:
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 8192:
                raise ValueError()
            msg = json.loads(self.rfile.read(length))
            if route == "shot":
                with self.server.lock:
                    if not self.server.owner or msg["client"] != self.server.owner:
                        return self.send_error(403)
                if type(msg["frame"]) is not int:
                    raise ValueError()
                frame = self.server.vision.frame(msg["frame"])
                if frame is None or not frame.processed:
                    code, result = 409, {"message": "Frame unavailable. Take another shot."}
                else:
                    try:
                        name = save_shot(frame, self.server.shot_dir)
                        code, result = 201, {"name": name}
                    except OSError:
                        code, result = 500, {"message": "Could not write to the shot folder."}
            else:
                code, result = self.server.exchange(msg)
        except (TypeError, KeyError, ValueError):
            return self.send_error(400)
        self.reply(code, json.dumps(result).encode(), "application/json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="SSH destination, e.g. pi@192.168.1.15")
    parser.add_argument("--remote", default='"$HOME/.local/bin/chess" console',
                        help="Pi command to start the console")
    parser.add_argument("--models", type=Path, help="override the simulation preview with a legacy shared graph")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--port", type=int, default=0, help="local HTTP port (default: automatically assigned)")
    parser.add_argument("--no-open", action="store_true", help="print the URL without opening a browser")
    args = parser.parse_args()
    if args.host.startswith("-"):
        parser.error("host must be an SSH destination")
    models = args.models.expanduser() if args.models else None
    required = ("shared.ncnn.param", "shared.ncnn.bin", "benchmark_config.json", "policy.json")
    missing = [name for name in required if models and not (models / name).is_file()]
    if missing:
        parser.error(f"{models} is missing {', '.join(missing)}")
    link = Link(args.host, args.remote)
    try:
        with WebConsole(args.port, link, DisplayVision(link, models, args.fp16)) as server:
            print(server.url, flush=True)
            if not args.no_open:
                webbrowser.open(server.url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        (server.link if "server" in locals() else link).close()


if __name__ == "__main__":
    main()
