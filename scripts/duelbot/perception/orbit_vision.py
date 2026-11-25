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

    def inspect(self, image, team, *, debug=False):
        disks = self._disks(image)
        goals, masks = self._goals(image)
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
        return disks, goals, memberships, outside, self._occupied(image), self.wall_distance(image)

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
