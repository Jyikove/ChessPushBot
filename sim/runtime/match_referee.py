"""Competition scoring from terminal geometry and floor contact."""
import numpy as np
from field_spec import FIELD, FIELD_WIDTH_M, bounds
from piece_spec import HALF_HEIGHT_M, PIECES, RADIUS_M

# Use the printed inner edge on the three open sides and the physical wall
# on the fourth. Allow small contact penetration from the physics solver.
_goal_line_m = FIELD["line_widths_mm"]["goal_outline"] / 2000
WALL_CONTACT_TOLERANCE_M = .0001
_strict_margin_m = 1e-9
_ax0, _ay0, _ax1, _ay1 = bounds("goal_A")
_bx0, _by0, _bx1, _by1 = bounds("goal_B")
GOAL_INTERIORS = np.asarray([
    (_ax0, _ay0 + _goal_line_m, _ax1 - _goal_line_m, _ay1 - _goal_line_m),
    (_bx0 + _goal_line_m, _by0 + _goal_line_m, _bx1, _by1 - _goal_line_m),
])
SIDES = ("A", "B")
GOAL_SIDE = np.asarray([SIDES.index(p["team"]) for p in PIECES])
VALUES = np.asarray([p["points"] for p in PIECES])


def qualify(positions, axes, floor_contact):
    """A tilted finite cylinder's horizontal support and legal floor contact."""
    limits = GOAL_INTERIORS[GOAL_SIDE]
    xy_axis = np.abs(axes[:, :2])
    support = HALF_HEIGHT_M*xy_axis + RADIUS_M*np.sqrt(np.maximum(0.,1.-xy_axis**2))
    xy = positions[:, :2]
    lower, upper = xy - support, xy + support
    lateral_clear = ((lower[:, 1] > limits[:, 1] + _strict_margin_m)
                     & (upper[:, 1] < limits[:, 3] - _strict_margin_m))
    west_goal = ((lower[:, 0] >= -WALL_CONTACT_TOLERANCE_M)
                 & (upper[:, 0] < limits[:, 2] - _strict_margin_m))
    east_goal = ((lower[:, 0] > limits[:, 0] + _strict_margin_m)
                 & (upper[:, 0] <= FIELD_WIDTH_M + WALL_CONTACT_TOLERANCE_M))
    return floor_contact & lateral_clear & np.where(GOAL_SIDE == 0, west_goal, east_goal)


def score(positions, axes, floor_contact):
    valid = qualify(positions,axes,floor_contact)
    return {side: {"points":int(VALUES[valid & (GOAL_SIDE==i)].sum()),
                   "pieces":[p.copy() for p,ok in zip(PIECES,valid,strict=True) if ok and p["team"]==side]}
            for i,side in enumerate(SIDES)}
