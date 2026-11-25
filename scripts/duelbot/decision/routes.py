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
