"""Painted zone membership and wall clearance for the orbit strategy."""
import cv2
import numpy as np

from .vision import Vision


class OrbitVision(Vision):
    def reset(self):
        super().reset()
        self.paint_lines = {}

    @staticmethod
    def _contours(mask, pixel_grid):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lines = []
        for contour in contours:
            if cv2.contourArea(contour) < 60:
                continue
            vertices = cv2.approxPolyDP(contour, 1.8, True).reshape(-1, 2)
            points = [pixel_grid[y, x].astype(int).tolist() for x, y in vertices if pixel_grid[y, x, 0] >= 0]
            if len(points) >= 3:
                lines.append(points)
        return lines

    def approach_frame(self, image, disks):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
        mask = np.zeros_like(gray)
        mask[101:213, 12:308] = 255
        # Moving disks and the pusher cannot serve as stationary floor cues.
        mask[109:, 117:203] = 0
        for disk in disks:
            x, y = (round(v / 2) for v in disk.pixel)
            radius = int(np.clip(23. / max(disk.forward, .2), 18, 70))
            cv2.circle(mask, (x, y - radius // 2), radius, 0, -1)
        return gray, mask

    def floor_advance(self, previous, current):
        """Return a short visual forward-motion cue, in metres per frame."""
        gray, mask = previous
        new_gray, new_mask = current
        corners = cv2.goodFeaturesToTrack(gray, 55, .006, 5, mask=mask)
        if corners is None or len(corners) < 6:
            return None
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(gray, new_gray, corners, None)
        if tracked is None or status is None:
            return None
        returned, back_status, _ = cv2.calcOpticalFlowPyrLK(new_gray, gray, tracked, None)
        if returned is None or back_status is None:
            return None
        start, end = corners.reshape(-1, 2), tracked.reshape(-1, 2)
        good = (status.ravel() == 1) & (back_status.ravel() == 1)
        good &= np.linalg.norm(returned.reshape(-1, 2) - start, axis=1) < .8
        pixels = np.rint(end).astype(int)
        good &= (pixels[:, 0] >= 0) & (pixels[:, 0] < gray.shape[1])
        good &= (pixels[:, 1] >= 0) & (pixels[:, 1] < gray.shape[0])
        ids = np.flatnonzero(good)
        ids = ids[new_mask[pixels[ids, 1], pixels[ids, 0]] != 0]
        if len(ids) < 6 or np.ptp(start[ids, 0]) < 30:
            return None
        deltas = []
        for before, after in zip(start[ids], end[ids]):
            a, b = self._floor_point(*(2 * before)), self._floor_point(*(2 * after))
            if a is not None and b is not None and .27 < a[0] < 1.38:
                deltas.append(a[:2] - b[:2])
        if len(deltas) < 6:
            return None
        steps = np.asarray(deltas)
        forward, lateral = np.median(steps, axis=0)
        agrees = (abs(steps[:, 0] - forward) < .012) & (abs(steps[:, 1] - lateral) < .015)
        if np.count_nonzero(agrees) >= max(5, .60 * len(steps)) and abs(lateral) < .025:
            return float(forward)
        return None

    def inspect(self, image, team, *, debug=False, wide_detection=False, fill_own_goal=False):
        disks = self._disks(image, debug=debug, wide_detection=wide_detection)
        goals, masks = self._goals(image)
        if fill_own_goal and team in goals:
            visible = masks[team].astype(np.uint8)
            hull = cv2.convexHull(cv2.findNonZero(visible))
            cv2.fillConvexPoly(visible, hull, 1)
            masks[team] = visible.astype(bool)
        floor = cv2.remap(image, self.floor_uv, None, cv2.INTER_LINEAR).astype(np.float32)
        red, green, blue = np.moveaxis(floor, -1, 0)
        total = np.maximum(floor.sum(axis=-1), 1.)
        r, b = (red - green) / total, (blue - green) / total
        band = ((r >= .014) & (r < .041) & (abs(b) < .027) if team == "A"
                else (b >= .003) & (b < .036) & (r >= -.048) & (r < -.004))
        band &= self.valid & (total > 265)
        own_mask = masks[team] if team in goals else None
        if own_mask is not None:
            band &= ~cv2.dilate(own_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8))
        connected = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 70) + 1
        band = np.isin(labels, connected)
        if debug:
            self.paint_lines = {
                "goal": [line for side in goals for line in self._contours(masks[side], self.floor_uv)],
                "start": self._contours(band, self.floor_uv),
            }
        memberships = {side: tuple(d for d in disks if self._within_mask(d, masks[side])) for side in goals}
        outside = tuple(d for d in disks if d.team == team and self._within_mask(d, band)
                        and d not in memberships.get(team, ()))
        return disks, goals, memberships, outside, self.wall_distance(image)

    def wall_distance(self, image):
        # The wall/floor seam must agree over multiple image columns.
        wall = np.median(image[88:145, 155:485], axis=(0, 1))
        columns = np.arange(52, image.shape[1] - 51, 6)
        matching = np.max(np.abs(image[140:, columns] - wall), axis=2) <= 12
        supported = matching[:-4] | matching[1:-3] | matching[2:-2] | matching[3:-1] | matching[4:]
        rows = np.argmax(~supported, axis=0) + 140
        points = [self._floor_point(int(col), int(row)) for col, row in zip(columns, rows)
                  if 190 < row < 470]
        ranges = np.asarray([p[0] for p in points if p is not None and abs(p[1]) < .28])
        if len(ranges) >= 10:
            edge = float(np.quantile(ranges, .2))
            if np.count_nonzero(abs(ranges - edge) < .028) >= 8:
                return edge
        return None
