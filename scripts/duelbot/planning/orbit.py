"""Keep a visible disk at the centre of a short approach arc."""
import math

import numpy as np

from core import wrap

RADIUS_M = .31


def orbit_command(disk, yaw, heading, pile_radius=None, direction=None, *,
                  reference_radius=RADIUS_M, tangent_limit=.175, turn_limit=1.15,
                  require_radius=True):
    radius = math.hypot(disk.forward, disk.lateral)
    bearing = math.atan2(disk.lateral, disk.forward)
    error = wrap(yaw + bearing - heading)
    reference = reference_radius if pile_radius is None else pile_radius
    radial_tolerance = .038 if pile_radius is None else .05
    angular_tolerance = .09 if abs(heading) == math.pi / 2 else .115
    aimed = (abs(error) < angular_tolerance and abs(bearing) < .10
             and (not require_radius or abs(radius - reference) < radial_tolerance))
    if aimed:
        return (0., 0., 0.), True

    radial = float(np.clip(1.6 * (radius - reference), -.09, .12 if pile_radius is None else 0.))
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
    if abs(bearing) > .34:
        forward = lateral = 0.
    return (forward, lateral, turn), False
