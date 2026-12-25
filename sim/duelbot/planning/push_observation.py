"""One active-time clock for both push phases, independent of camera frame rate.

Metric entry positions use metres forward/left at the home heading. A distant
paint patch supplies only a bearing in radians. Never mix those two estimates.
"""
import math
from statistics import median

from core import wrap
from ..settings import HOME_HEADING

PERIOD_S = 1.5
STOP_S = .30
MIN_CONFIDENCE = .65
MIN_BEARING_CONFIDENCE = .80
MIN_FRAMES = 2


def consensus(samples, tolerances):
    """Require two or more frames and a strict majority close to the median."""
    if len(samples) < MIN_FRAMES:
        return None
    center = [median(axis) for axis in zip(*samples)]
    group = [row for row in samples
             if all(abs(row[i]-center[i]) <= tol for i, tol in enumerate(tolerances))]
    if len(group) < MIN_FRAMES or 2*len(group) <= len(samples):
        return None
    return len(group), [median(axis) for axis in zip(*group)]


class PushObservation:
    def __init__(self, now):
        self.next_at = now + PERIOD_S
        self.clear()

    def clear(self):
        self.start = None
        self.invalidate()

    def invalidate(self):
        """Forget observations across transport gaps; keep the active-time schedule."""
        self.from_forward = False
        self.entries = []
        self.bearings = []
        self.last_stamp = None
        self.frames = self.detected = 0
        self.result = None
        self.slope = None

    @property
    def observing(self):
        return self.start is not None

    def update(self, now, stamp, was_forward, yaw, goal, vision, image, team):
        # Late frames cannot replay previous pauses or shift the cadence.
        if now + 1e-9 >= self.next_at:
            self.clear()
            due = self.next_at + math.floor((now + 1e-9 - self.next_at) / PERIOD_S) * PERIOD_S
            self.next_at = due + PERIOD_S
            if now < due + STOP_S:
                self.start = due
                self.from_forward = was_forward
        if self.start is None:
            return
        end = self.start + STOP_S
        if (stamp is not None and self.start < stamp <= min(end, now)
                and (self.last_stamp is None or stamp > self.last_stamp)):
            self.last_stamp = stamp
            self.frames += 1
            self._sample(yaw, goal, vision, image, team)
        if now + 1e-9 >= end:
            self._finish()
            self.start = None
            self.from_forward = False

    def _sample(self, yaw, goal, vision, image, team):
        if isinstance(getattr(vision, "goal_contradiction", None), dict):
            return
        angle = wrap(yaw - HOME_HEADING)
        if abs(angle) > .20:
            return
        if goal is not None:
            self.detected += 1
            confidence = getattr(vision, "own_goal_confidence", None)
            if not isinstance(confidence, (float, int)) or not MIN_CONFIDENCE <= confidence <= 1.:
                return
            x, y = goal.forward, goal.lateral
            if math.isfinite(x) and math.isfinite(y):
                c, s = math.cos(angle), math.sin(angle)
                self.entries.append((c*x - s*y, s*x + c*y, confidence))
            return
        # Only an image bearing is available outside the calibrated ground grid.
        measure = getattr(vision, "push_goal_bearing", None)
        observation = measure(image, team) if callable(measure) else None
        if isinstance(observation, tuple):
            self.detected += 1
            bearing, confidence = observation
            if math.isfinite(bearing) and MIN_BEARING_CONFIDENCE <= confidence <= 1.:
                self.bearings.append((wrap(angle + bearing), confidence))

    def _finish(self):
        result = dict(start_s=self.start, frames=self.frames, detected=self.detected,
                      reliable=len(self.entries)+len(self.bearings), inliers=0)
        self.result = result
        if not result["reliable"]:
            result["reason"] = "low_confidence" if self.detected else "not_visible"
            return
        # Close-range entrance geometry takes precedence over image direction.
        use_entry = len(self.entries) >= MIN_FRAMES
        samples = self.entries if use_entry else self.bearings
        fit = consensus(samples, (.06, .03) if use_entry else (math.radians(3.),))
        if fit is None:
            result["reason"] = "too_few_frames" if len(samples) < MIN_FRAMES else "inconsistent"
            return
        count, values = fit
        if use_entry:
            forward, left, confidence = values
            result.update(source="entry", forward_m=forward, left_m=left)
            # The entrance may already be under the chassis. Keep steering finite.
            self.slope = 0. if abs(left) <= .025 else max(-.4, min(.4, left / max(.30, forward)))
        else:
            angle, confidence = values
            result.update(source="bearing", bearing_deg=math.degrees(angle))
            self.slope = 0. if abs(angle) <= math.radians(2.) else max(-.25, min(.25, math.tan(angle)))
        result.update(reason="accepted", inliers=count, confidence=confidence, lateral_ratio=self.slope)

    def snapshot(self):
        if self.observing:
            return dict(observing=True, start_s=self.start, frames=self.frames,
                        detected=self.detected, reliable=len(self.entries)+len(self.bearings))
        return dict(observing=False, next_s=self.next_at, result=self.result)
