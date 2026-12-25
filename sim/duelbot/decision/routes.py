"""Select targets using current camera measurements."""
from math import cos, hypot, sin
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
    if disk.team not in (None, team):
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


def westernmost_target(disks, yaw):
    """Rank by eastward displacement along the team's starting heading."""
    c, s = cos(yaw), sin(yaw)
    return min(disks, default=None, key=lambda disk: (
        c * disk.forward - s * disk.lateral, hypot(disk.forward, disk.lateral)))
