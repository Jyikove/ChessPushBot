"""Read-only latest-frame service. A socket or encoding delay cannot block control."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import struct
import threading
import time
from urllib.parse import parse_qs, urlsplit

import cv2

FRAME_HEADER = struct.Struct("!I")


class FrameHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(1.0)
        super().setup()

    def do_GET(self):
        endpoint = urlsplit(self.path)
        if endpoint.path != "/frame":
            self.send_error(404)
            return
        sample = self.server.stream.latest
        after = parse_qs(endpoint.query).get("after", [""])[0]
        if sample is None or after == str(sample[0].sequence):
            self.send_response(204)
            self.end_headers()
            return
        frame, metadata = sample
        try:
            jpeg, source = self.server.stream.jpeg_for(frame)
            header = json.dumps({
                **metadata, "sequence": frame.sequence, "camera_time": frame.time,
                "pi_frame_age_ms": (time.monotonic() - frame.time) * 1000,
                "image_source": source,
            }, allow_nan=False, separators=(",", ":")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(FRAME_HEADER.size + len(header) + len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(FRAME_HEADER.pack(len(header)))
            self.wfile.write(header)
            self.wfile.write(jpeg)
        except (OSError, ValueError, cv2.error):
            # The viewer can reconnect on the next frame.
            return

    def log_message(self, *_):
        pass


class DebugStream:
    def __init__(self, port, fps=5):
        self.server = HTTPServer(("127.0.0.1", port), FrameHandler)
        self.server.stream = self
        self.port = self.server.server_port
        self.worker = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.1},
            name="debug-stream", daemon=True,
        )
        self.latest = None
        self.interval = 1 / fps
        self.cached_jpeg = None

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        # Close the listener immediately after the controller's hardware callbacks.
        self.server.shutdown()
        self.server.server_close()
        self.worker.join()

    def publish(self, frame, **metadata):
        if self.latest is None or frame.time - self.latest[0].time >= self.interval:
            self.latest = (frame, metadata)

    def jpeg_for(self, frame):
        # Only the HTTP thread invokes this method. Without a viewer there is no
        # fallback JPEG encoding or network transmission.
        if frame.jpeg is not None:
            return memoryview(frame.jpeg), "camera_mjpeg"
        if self.cached_jpeg is None or self.cached_jpeg[0] != frame.sequence:
            ok, encoded = cv2.imencode(".jpg", frame.bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise ValueError("could not encode camera frame")
            self.cached_jpeg = (frame.sequence, encoded.tobytes())
        return self.cached_jpeg[1], "jpeg_fallback"
