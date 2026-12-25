"""Private SSH standard streams: JSON commands and framed telemetry/JPEG."""
import json
from struct import Struct

HEADER = Struct("!II")


def write_packet(stream, status, jpeg):
    data = json.dumps(status, allow_nan=False, separators=(",", ":")).encode()
    stream.write(HEADER.pack(len(data), len(jpeg)))
    stream.write(data)
    stream.write(jpeg)
    stream.flush()


def read_packet(stream):
    prefix = stream.read(HEADER.size)
    if not prefix:
        return None
    if len(prefix) != HEADER.size:
        raise EOFError("truncated telemetry header")
    size, frame_size = HEADER.unpack(prefix)
    if not 0 < size <= 256 * 1024 or frame_size > 2 * 1024 * 1024:
        raise ValueError("invalid telemetry lengths")
    data, jpeg = stream.read(size), stream.read(frame_size)
    if len(data) != size or len(jpeg) != frame_size:
        raise EOFError("truncated telemetry")
    return json.loads(data), jpeg
