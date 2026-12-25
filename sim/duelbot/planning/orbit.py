"""Keep a visible disk at the centre of a short approach arc."""
from collections import deque
import math

import numpy as np

from core import wrap

RADIUS_M = .31


class OrbitYawWindow:
    """Unwrapped IMU heading over the last two seconds of continuous drive."""
    duration = 2.
    threshold = math.radians(20.)

    def __init__(self):
        self.samples = deque()

    def add(self, stamp, yaw):
        if self.samples:
            last, angle = self.samples[-1]
            if stamp <= last:
                return
            yaw = angle + wrap(yaw - angle)
        self.samples.append((stamp, yaw))
        cutoff = stamp - self.duration
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()
        if len(self.samples) > 1 and self.samples[0][0] < cutoff:
            t0, a0 = self.samples[0]
            t1, a1 = self.samples[1]
            self.samples[0] = (cutoff, a0 + (a1-a0) * (cutoff-t0) / (t1-t0))

    @property
    def span(self):
        angles = [yaw for _, yaw in self.samples]
        return max(angles) - min(angles) if angles else 0.

    @property
    def low(self):
        return bool(self.samples) and self.span < self.threshold - 1e-10

    @property
    def triggered(self):
        return self.low and self.samples[-1][0] - self.samples[0][0] >= self.duration - 1e-9


class OrbitPID:
    """Two feedback loops, with independent memory and bounded integral output."""
    def __init__(self, settings):
        self.settings = settings
        self.history = {}

    def output(self, axis, error, now, low, high, feedforward=0.):
        kp, ki, kd = (self.settings[f"orbit_{axis}_{term}"] for term in "pid")
        previous, stamp, integral = self.history.get(axis, (error, now, 0.))
        dt = now - stamp
        if not 0 < dt <= .26:
            dt, integral = 0., 0.
        derivative = (error - previous) / dt if dt else 0.
        candidate = float(np.clip(integral + ki * error * dt, low, high))
        base = kp * error + kd * derivative + feedforward
        if low <= base + candidate <= high or (base + candidate > high and error < 0) or (base + candidate < low and error > 0):
            integral = candidate
        self.history[axis] = error, now, integral
        return float(np.clip(base + integral, low, high))


def orbit_command(disk, yaw, heading, pile_radius=None, direction=None, *,
                  reference_radius=RADIUS_M, tangent_limit=.175, turn_limit=1.15,
                  require_radius=True, pid=None, now=0.):
    radius = math.hypot(disk.forward, disk.lateral)
    bearing = math.atan2(disk.lateral, disk.forward)
    error = wrap(yaw + bearing - heading)
    reference = reference_radius if pile_radius is None else pile_radius
    radial_tolerance = .038 if pile_radius is None else .05
    angular_tolerance = .09 if abs(heading) == math.pi / 2 else .115
    aimed = (abs(error) < angular_tolerance and abs(bearing) < .10
             and (not require_radius or abs(radius - reference) < radial_tolerance))
    if aimed:
        if pid is not None:
            pid.history.clear()
        return (0., 0., 0.), True

    radial = float(np.clip(1.6 * (radius - reference), -.09, .12 if pile_radius is None else 0.))
    if pid is not None:
        radial = pid.output("range", radius - reference, now, -.09, .12 if pile_radius is None else 0.)
    # Come into range before starting the lateral arc.
    tangent = 0.
    if (radius <= .45 or pile_radius is not None) and abs(error) >= angular_tolerance:
        # Keep the selected arc through the wrap boundary. Use the short
        # correction in the final few degrees so overshoot cannot add a lap.
        arc_error = error
        if direction is not None and abs(error) >= .21:
            arc_error = -direction * ((-direction * error) % math.tau)
        tangent = math.copysign(float(np.clip(.42 * abs(arc_error), .065, tangent_limit)), arc_error)
    c, s = math.cos(bearing), math.sin(bearing)
    forward, lateral = radial * c - tangent * s, radial * s + tangent * c
    turn = float(np.clip(3.6 * bearing - tangent / max(radius, .16), -turn_limit, turn_limit))
    if pid is not None:
        turn = pid.output("aim", bearing, now, -turn_limit, turn_limit, -tangent / max(radius, .16))
    if abs(bearing) > .34:
        if pid is not None:
            pid.history.pop("range", None)
        forward = lateral = 0.
    return (forward, lateral, turn), False
