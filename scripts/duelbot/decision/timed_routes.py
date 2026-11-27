"""Rank camera-relative collection and denial opportunities against the match clock."""
from dataclasses import dataclass
import math
from ..modeling.observations import Disk

COLLECT_UNTIL = 60.
CLOSEOUT_FROM = 95.


@dataclass(frozen=True)
class Choice:
    disk: Disk
    intent: str
    seconds: float
    utility: float


def stage(now):
    if now < COLLECT_UNTIL:
        return "BUILD SCORE"
    if now < CLOSEOUT_FROM:
        return "CONTEST"
    return "CLOSE OUT"


def choose(disks, team, away_disks, home_goal, now, remaining, current=None):
    phase = stage(now)
    best = None
    for disk in disks:
        radius = math.hypot(disk.forward,disk.lateral)
        angle = abs(math.atan2(disk.lateral,disk.forward))
        approach = max(0.,radius-.42)/.18 + 2.*angle
        away = disk in away_disks
        if disk.team not in (team,None):
            if not away or phase=="BUILD SCORE":
                continue
            seconds = 4. + approach
            intent = "DENY"
            points = 1.25*(disk.points or 2)
        else:
            delivery = (home_goal.forward if home_goal is not None else 1.0)/.24
            seconds = 5. + approach + delivery + (3. if away else 0.)
            intent = "COLLECT"
            points = (disk.points or 2) if disk.team==team else .8
            nearby = sum((p.points or 2) for p in disks if p!=disk and p.team==team
                         and p not in away_disks and math.hypot(
                             p.forward-disk.forward,p.lateral-disk.lateral)<.17)
            points += .20*min(10,nearby)
        if phase=="CLOSE OUT" and seconds+1. > remaining:
            continue
        # A target already held in the same image area gets a modest margin.
        retained = (current is not None and current.team==disk.team
                    and math.hypot(current.forward-disk.forward,current.lateral-disk.lateral)<.13)
        utility = points/(seconds+2.)*(1.22 if retained else 1.)
        if best is None or utility>best.utility:
            best = Choice(disk,intent,seconds,utility)
    return best
