"""Select targets using current camera measurements."""
from statistics import median


def collection_target(disks, team):
    eligible = [disk for disk in disks if disk.team in (None, team) and disk.forward >= .19]
    if not eligible:
        return None
    return min(eligible, key=lambda disk: disk.forward + .8 * abs(disk.lateral)
               + (.12 if disk.team is None else 0))


def sweep_target(disks):
    """Aim the push plate at the best visible group of scoring disks."""
    if not disks:
        return None
    def covered(center):
        return [disk for disk in disks if abs(disk.lateral - center.lateral) <= .115]
    center = max(disks, key=lambda disk: (
        sum(other.points or 1 for other in covered(disk)),
        -abs(disk.lateral), -disk.forward))
    return median(disk.lateral for disk in covered(center))


def opening_target(disks, team, own_goal=()):
    """Ten then five points. Otherwise select the furthest visible own disk."""
    eligible = [disk for disk in disks if disk.team == team and disk not in own_goal
                and disk.forward >= .22]
    return max(eligible, default=None, key=lambda disk: (
        {10: 2, 5: 1}.get(disk.points, 0), disk.forward, -abs(disk.lateral)))
