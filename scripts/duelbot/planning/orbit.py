"""Keep a visible disk at the centre of a short approach arc."""
import math

import numpy as np

from core import wrap

RADIUS_M = .31


def orbit_command(disk, yaw, heading, pile_radius=None):
    radius = math.hypot(disk.forward, disk.lateral)
    bearing = math.atan2(disk.lateral, disk.forward)
    error = wrap(yaw + bearing - heading)
    reference = RADIUS_M if pile_radius is None else pile_radius
    radial_tolerance = .038 if pile_radius is None else .05
    aimed = abs(error) < .09 and abs(bearing) < .085 and abs(radius - reference) < radial_tolerance
    if aimed:
        return (0., 0., 0.), True

    radial = float(np.clip(1.6 * (radius - reference), -.09, .12 if pile_radius is None else 0.))
    # Come into range before starting the lateral arc.
    tangent = float(np.clip(.26 * error, -.115, .115)) if radius <= .45 or pile_radius is not None else 0.
    c, s = math.cos(bearing), math.sin(bearing)
    forward, lateral = radial * c - tangent * s, radial * s + tangent * c
    turn = float(np.clip(2.8 * bearing - tangent / max(radius, .16), -.90, .90))
    if abs(bearing) > .34:
        forward = lateral = 0.
    return (forward, lateral, turn), False
