"""Short, heading-only search moves between full visual scans."""
import math

from core import wrap
from .scan import DWELL_S

LEG_S = 1.
SPEED_M_S = .145
# Ranges have different origins. Compare each with its own threshold in metres.
SONAR_START_M, SONAR_STOP_M = .30, .25
WALL_START_M, WALL_STOP_M = .35, .27
FORWARD = (0, 1)
SIDES = ((1, 1), (1, -1))
HEADINGS = {FORWARD: 0., SIDES[0]: math.pi / 2, SIDES[1]: -math.pi / 2}


def sonar_distance(obs):
    """Pi reports a front range in mm. No echo and expired readings are unknown."""
    mm = obs.get("ultrasonic_mm")
    if obs.get("ultrasonic_available") and isinstance(mm, (int, float)) and 100 <= mm <= 2000:
        return mm / 1000.
    return None


def clear_to_drive(sonar_m, wall_m, visible_wall_m, floor_clear, *, starting):
    sonar_limit = SONAR_START_M if starting else SONAR_STOP_M
    wall_limit = WALL_START_M if starting else WALL_STOP_M
    if sonar_m is not None and sonar_m <= sonar_limit:
        return False
    if any(d is not None and d <= wall_limit for d in (wall_m, visible_wall_m)):
        return False
    return sonar_m is not None or wall_m is not None or floor_clear


class Patrol:
    def __init__(self):
        self.preferred_side = None
        self.next_scan()

    def next_scan(self):
        self.walls = {}
        self.echoes = {}
        self.tried = set()
        self.heading = self.direction = self.stopped_since = None

    def observe(self, walls, yaw, sonar_m):
        """Only call after settling. A scan can start between cardinal headings."""
        self.walls.update(walls)
        if sonar_m is not None:
            for direction, heading in HEADINGS.items():
                if abs(wrap(yaw - heading)) <= math.radians(15.) + 1e-9:
                    self.echoes[direction] = sonar_m

    def _margin(self, direction):
        # Scan samples rank directions only. Never drive on a remembered range.
        gaps = []
        if direction in self.walls:
            gaps.append(self.walls[direction] - WALL_START_M)
        if direction in self.echoes:
            gaps.append(self.echoes[direction] - SONAR_START_M)
        return min(gaps, default=None)

    def choose(self, yaw):
        def rank(direction):
            gap = self._margin(direction)
            # Continue along an obstructing wall instead of crossing back and
            # forth as the farther side changes after each small move.
            continue_side = (direction == self.preferred_side and gap is not None
                             and gap >= SPEED_M_S * LEG_S)
            return (direction == FORWARD, gap is not None, continue_side, gap,
                    direction == self.preferred_side, -abs(wrap(HEADINGS[direction] - yaw)))

        available = []
        for direction in HEADINGS:
            gap = self._margin(direction)
            if direction not in self.tried and (gap is None or gap > 0.):
                available.append(direction)
        if not available:
            return False
        self.direction = max(available, key=rank)
        self.tried.add(self.direction)
        self.heading = HEADINGS[self.direction]
        self.stopped_since = None
        return True

    def blocked(self):
        if self.direction in SIDES:
            self.preferred_side = (1, -self.direction[1])
        self.heading = self.direction = self.stopped_since = None

    def settled(self, now, yaw, rate):
        if abs(wrap(self.heading - yaw)) > .09 or abs(rate) > .22:
            self.stopped_since = None
            return False
        if self.stopped_since is None:
            self.stopped_since = now
        return True

    def observed_long_enough(self, now):
        return self.stopped_since is not None and now - self.stopped_since + 1e-9 >= DWELL_S
