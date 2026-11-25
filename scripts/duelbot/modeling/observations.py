"""Per-frame measurements in the camera's calibrated vehicle frame, in metres."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Disk:
    forward: float
    lateral: float
    pixel: tuple[float, float]
    team: str | None
    points: int | None


@dataclass(frozen=True)
class Goal:
    team: str
    forward: float
    lateral: float
    far: float | None = None
