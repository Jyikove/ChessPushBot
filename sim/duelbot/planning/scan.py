"""Discrete visual scanning with IMU-relative headings."""
import math

from core import wrap

STEP_RAD = math.radians(30.)
DWELL_S = .5


class StepScan:
    def __init__(self, origin, offsets, *, dwell_s=DWELL_S):
        self.origin = origin
        self.offsets = iter(offsets)
        self.index = next(self.offsets, None)
        self.stopped_since = None
        self.dwell_s = dwell_s

    @property
    def heading(self):
        return wrap(self.origin + self.index * STEP_RAD)

    def stopped(self, now, yaw, rate):
        if abs(wrap(self.heading - yaw)) > .07 or abs(rate) > .20:
            self.stopped_since = None
            return False
        if self.stopped_since is None:
            self.stopped_since = now
        return True

    def ready(self, now):
        return self.stopped_since is not None and now - self.stopped_since + 1e-9 >= self.dwell_s

    def advance(self):
        self.index = next(self.offsets, None)
        self.stopped_since = None
        return self.index is not None
