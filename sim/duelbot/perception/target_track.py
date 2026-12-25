"""Short-lived visual evidence for the identity of the selected disk."""
from dataclasses import dataclass

import cv2
import numpy as np

from ..modeling.observations import Disk


def same_outline(left, right):
    """Identify nested boxes on one visible face without merging front/back disks."""
    ax, ay, bx, by = left
    cx, cy, dx, dy = right
    width = min(bx - ax, dx - cx)
    height = min(by - ay, dy - cy)
    if width <= 0 or height <= 0 or abs(by - dy) > max(3., .25 * height):
        return False
    overlap = max(0., min(bx, dx) - max(ax, cx)) * max(0., min(by, dy) - max(ay, cy))
    small_area = min((bx - ax) * (by - ay), (dx - cx) * (dy - cy))
    return overlap >= .80 * small_area and abs(ax + bx - cx - dx) <= .60 * width


def _face(gray, box):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 15 or h < 11:
        return None
    x0, x1 = round(x0 + .18 * w), round(x1 - .18 * w)
    y0, y1 = round(y0 + .12 * h), round(y0 + .67 * h)
    patch = gray[max(y0, 0):y1, max(x0, 0):x1]
    if patch.size == 0:
        return None
    vector = cv2.resize(patch, (24, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    vector -= vector.mean()
    norm = np.linalg.norm(vector)
    return vector / norm if norm >= 100. else None


@dataclass(frozen=True)
class TargetImage:
    disk: Disk
    stamp: float
    gray: np.ndarray
    box: tuple
    face: np.ndarray | None

    @classmethod
    def capture(cls, disk, stamp, gray, box):
        return cls(disk, stamp, gray, box, _face(gray, box))

    def _predict_box(self, gray):
        x0, y0, x1, y1 = self.box
        w, h = x1 - x0, y1 - y0
        x_start, x_end = max(0, round(x0 + .15 * w)), round(x1 - .15 * w)
        y_start, y_end = max(0, round(y0 + .08 * h)), round(y0 + .66 * h)
        crop = self.gray[y_start:y_end, x_start:x_end]
        if min(crop.shape) < 7:
            return None
        start = cv2.goodFeaturesToTrack(crop, 18, .03, 3, blockSize=3)
        if start is None or len(start) < 5:
            return None
        start += np.array((x_start, y_start), dtype=np.float32)
        end, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, start, None, winSize=(15, 15), maxLevel=2)
        if end is None or status is None:
            return None
        back, returned, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, end, None, winSize=(15, 15), maxLevel=2)
        if back is None or returned is None:
            return None
        good = (status.ravel() == 1) & (returned.ravel() == 1)
        good &= np.linalg.norm(back - start, axis=2).ravel() <= .9
        before, after = start[good, 0], end[good, 0]
        if len(before) < max(5, .60 * len(start)) or np.ptp(before[:, 0]) < .24 * w:
            return None
        motion, inliers = cv2.estimateAffinePartial2D(before, after, method=cv2.RANSAC,
                                                      ransacReprojThreshold=1.5, maxIters=60)
        if motion is None or np.count_nonzero(inliers) < max(5, .75 * len(before)):
            return None
        scale = np.hypot(*motion[:, 0])
        if not .72 <= scale <= 1.40:
            return None
        x, y = motion @ np.array(((x0 + x1) / 2, (y0 + y1) / 2, 1.))
        return x - w*scale/2, y - h*scale/2, x + w*scale/2, y + h*scale/2

    def match(self, gray, candidates, *, pixel_shift=0., team=None):
        predicted = self._predict_box(gray)
        has_flow = predicted is not None
        if not has_flow:
            x0, y0, x1, y1 = self.box
            predicted = (x0 + pixel_shift, y0, x1 + pixel_shift, y1)
        x0, y0, x1, y1 = predicted
        area = (x1 - x0) * (y1 - y0)
        scores = []
        for disk, box in candidates:
            a, b, c, d = box
            intersection = max(0., min(x1, c) - max(x0, a)) * max(0., min(y1, d) - max(y0, b))
            overlap = intersection / max(1., area + (c - a) * (d - b) - intersection)
            if has_flow and overlap < .40:
                continue
            if not has_flow and (abs(a+c-x0-x1) > .36*(x1-x0)
                                 or abs(d-y1) > .65*(y1-y0)
                                 or not .72 <= (c-a)/(x1-x0) <= 1.40):
                continue
            face = _face(gray, box)
            similarity = float(np.sum(face * self.face)) if face is not None and self.face is not None else 0.
            team_conflict = team is not None and disk.team not in (None, team)
            if team_conflict:
                if overlap >= (.70 if has_flow else .54) and similarity >= .40:
                    scores.append((.80 * overlap + .20 * similarity - .08, disk, box))
            elif has_flow and (overlap >= .67 or similarity >= .45):
                scores.append((.82 * overlap + .18 * max(0., similarity), disk, box))
            elif not has_flow and similarity >= .70:
                scores.append((.32 * overlap + .68 * similarity, disk, box))
        scores.sort(key=lambda pair: pair[0], reverse=True)
        if scores:
            score, disk, box = scores[0]
            if all(score - other >= .085 or same_outline(box, other_box)
                   for other, _, other_box in scores[1:]):
                return disk
        return None
