"""Default frame rate and names for simulation recordings."""
from datetime import timedelta, timezone

VIDEO_FPS = 24
RECORDING_TIMEZONE = timezone(timedelta(hours=8))


def recording_label(started_at, kind, detail):
    return f"{started_at:%m-%d} {kind} {detail}"
