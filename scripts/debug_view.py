"""Show the Pi's read-only diagnostics over SSH from a Mac."""
import argparse
from http.client import HTTPException
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np

from chessbot.debug_stream import FRAME_HEADER
from chessbot.observations import FenceLine, Observation, Piece, Zone
from chessbot.preview import render, text

CONFIG = Path(__file__).resolve().parent / "config"
WINDOW = "ChessBot Debug"


def receive(url, sequence):
    with urlopen(f"{url}/frame?after={sequence}", timeout=0.8) as response:
        if response.status == 204:
            return None
        prefix = response.read(FRAME_HEADER.size)
        if len(prefix) != FRAME_HEADER.size:
            raise ValueError("truncated frame header")
        size, = FRAME_HEADER.unpack(prefix)
        if not 0 < size <= 256 * 1024:
            raise ValueError("invalid metadata size")
        metadata = json.loads(response.read(size))
        packet = response.read(2 * 1024 * 1024 + 1)
        if not packet or len(packet) > 2 * 1024 * 1024:
            raise ValueError("invalid JPEG size")
    image = cv2.imdecode(np.frombuffer(packet, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (480, 640, 3):
        raise ValueError("invalid camera frame")
    return metadata, image


def overlay(metadata, image, vision=None):
    data = metadata["observation"]
    if vision is not None:
        pieces, zone, fence, _, image = vision.sense(image, timestamp=metadata["camera_time"])
    elif data is not None:
        # Match the Pi's existing preview coordinates and image interpolation.
        image = cv2.resize(image, (416, 320), interpolation=cv2.INTER_AREA)
        pieces = tuple(Piece(**piece) for piece in data["pieces"])
        zone = Zone(**data["zone"]) if data["zone"] else None
        fence = FenceLine(**data["fence"]) if data["fence"] else None
    else:
        pieces, zone, fence = (), None, None
    observation = Observation(metadata["camera_time"], metadata["yaw_rad"], 0.,
                              pieces, zone, (), fence=fence)
    result = render(image, observation, metadata["state"])
    source = "Mac vision" if vision is not None else "Pi detections"
    camera_age = metadata["pi_frame_age_ms"]
    state_age = (metadata["camera_time"] - metadata["imu_time"]) * 1000
    text(result, f"{source} | {metadata['image_source']} | Pi frame {camera_age:.0f} ms | "
                 f"cam-IMU {state_age:+.0f} ms", 10, 20, scale=.47)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", type=Path, help="NCNN directory to recompute vision on this Mac")
    parser.add_argument("--policy", type=Path, default=CONFIG / "policy.json")
    parser.add_argument("--camera-profile", type=Path, default=CONFIG / "camera_pi.json")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    args = parser.parse_args()
    vision = None
    if args.model:
        from chessbot.vision import Vision
        vision = Vision(json.loads(args.policy.read_text()), json.loads(args.camera_profile.read_text()),
                        args.model.expanduser(), precision=args.precision)
    url = f"http://127.0.0.1:{args.port}"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    sequence, last_update, canvas = -1, -float("inf"), None
    try:
        while True:
            try:
                sample = receive(url, sequence)
                if sample is not None:
                    metadata, image = sample
                    # Reset the temporal matcher if the Pi started another run.
                    if vision is not None and metadata["sequence"] < sequence:
                        vision.prev_gray = None
                        if vision.box_tracking is not None:
                            from chessbot.box_tracking import BoxTracking
                            vision.box_tracking = BoxTracking(**vision.cfg["detector_tracking"])
                    sequence = metadata["sequence"]
                    if metadata["pi_frame_age_ms"] < 1000:
                        canvas, last_update = overlay(metadata, image, vision), time.monotonic()
            except (URLError, OSError, HTTPException, ValueError):
                pass
            if canvas is None or time.monotonic() - last_update > 1:
                display = np.zeros((518, 640, 3), np.uint8) if canvas is None else canvas.copy()
                text(display, "Waiting for a fresh Pi frame", 12, 65, (60, 190, 255))
            else:
                display = canvas
            cv2.imshow(WINDOW, display)
            if cv2.waitKey(30) & 255 in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
