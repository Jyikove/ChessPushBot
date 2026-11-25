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


def opening_rejection(disk, team, own_goal):
    if disk.team is None:
        return "unknown_team"
    if disk.team != team:
        return "opponent"
    if disk in own_goal:
        return "own_goal"
    if disk.forward < .22:
        return "too_close"
    return None


def opening_target(disks, team, own_goal=()):
    """Ten then five points. Otherwise select the furthest visible own disk."""
    eligible = [disk for disk in disks if opening_rejection(disk, team, own_goal) is None]
    return max(eligible, default=None, key=lambda disk: (
        {10: 2, 5: 1}.get(disk.points, 0), disk.forward, -abs(disk.lateral)))


def return_pickup(disks, team, home_disks=()):
    """Choose a lateral nudge that keeps the current load within the plate."""
    load = [d.lateral for d in disks if d.team in (team, None) and .17 <= d.forward <= .28
            and abs(d.lateral) <= .13]
    candidates = [d for d in disks if d.team == team and d not in home_disks
                  and .28 < d.forward <= .64 and abs(d.lateral) <= .20]
    if not candidates:
        return 0., 0
    # Preserve room for the visible load before expanding to the next cluster.
    low = max(-.088, max(load, default=0.) - .128)
    high = min(.088, min(load, default=0.) + .128)
    if low > high:
        return 0., 0
    lanes = {min(high, max(low, offset)) for offset in [0., *(d.lateral for d in candidates)]}
    choices = [(lane, [d for d in candidates if abs(d.lateral - lane) <= .12]) for lane in lanes]
    best, group = max(choices, key=lambda choice: (
        len(choice[1]), sum(d.points or 1 for d in choice[1]), -abs(choice[0])))
    return best, len(group)
