"""Goal and boundary geometry for the orbit strategy."""
import cv2
import numpy as np

from dataclasses import dataclass

from field_spec import FIELD_DEPTH_M, bounds
from ..modeling.observations import Goal
from .vision import Vision
from .zone_quads import ZoneQuads

_GOAL = bounds("goal_A")
END_DEPTH_M = _GOAL[2] - _GOAL[0]
GOAL_WIDTH_M = _GOAL[3] - _GOAL[1]
PIECE_RADIUS_M = .0335
OPPONENT_REVIEW_RANGE_M = .60
OPPONENT_REVIEW_FRONT_BAND_M = .075
END_MARGIN_M = .020


@dataclass(frozen=True)
class EndGeometry:
    """Distances from the car along start axes, measured in the current frame."""

    sign: int
    end: float | None = None
    center_y: float | None = None
    goal_seen: bool = False

    @property
    def front(self):
        return None if self.end is None else self.end - END_DEPTH_M

    @property
    def goal_sides(self):
        if self.center_y is None:
            return None, None
        return self.center_y - GOAL_WIDTH_M / 2, self.center_y + GOAL_WIDTH_M / 2

    def classify(self, x, y):
        if self.front is None:
            return "unknown"
        depth = self.sign*x - self.front
        if self.sign == 1 and abs(depth) <= OPPONENT_REVIEW_FRONT_BAND_M and np.hypot(x, y) > OPPONENT_REVIEW_RANGE_M:
            return "end_far"
        if depth < -END_MARGIN_M or depth > END_DEPTH_M + END_MARGIN_M:
            return "outside"
        low, high = self.goal_sides
        if low is None or depth <= END_MARGIN_M or depth >= END_DEPTH_M + .005:
            return "end_unknown"
        if y < low - END_MARGIN_M or y > high + END_MARGIN_M:
            return "start"  # Route name for either geometric flank of the goal.
        if self.goal_seen and low + END_MARGIN_M < y < high - END_MARGIN_M:
            return "goal"
        return "end_unknown"


class OrbitVision(Vision):
    allow_partial_home = False

    def reset(self):
        super().reset()
        self.paint_lines = {}
        self.goal_contradiction = None
        self.wall_points = np.empty((0, 2))
        self.start_strip_disks = ()
        self.opponent_start_disks = ()
        self.start_zone_by_disk = {}
        self.opponent_zone_by_disk = {}
        self.end_geometry = {-1: EndGeometry(-1), 1: EndGeometry(1)}
        self.opponent_end_range = None
        self.opponent_goal_bounds = (None, None, None)
        self.opponent_front_range = None
        self.opponent_front_ahead = False
        self.own_end_range = None
        self.own_goal_far_range = None
        self.own_lower_goal_far_range = None

    @staticmethod
    def _rotation(yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array(((c, s), (-s, c)))

    def _piece_center(self, disk):
        rim = np.array((disk.forward, disk.lateral))
        ray = rim - self.camera_origin[:2]
        return rim + PIECE_RADIUS_M * ray / max(.05, np.linalg.norm(ray))

    @staticmethod
    def _consistent_center(walls):
        estimates = [sign*(distance - FIELD_DEPTH_M/2)
                     for (axis, sign), distance in walls.items() if axis == 1]
        if not estimates or max(estimates) - min(estimates) > .12:
            return None
        return float(np.mean(estimates))

    def _goal_extent(self, mask, yaw, sign, ground, *, allow_single_side=False):
        """Fit visible goal transitions. Missing boundaries stay unknown."""
        if mask is None:
            return None, None
        x, y = np.meshgrid(self.floor_x, self.floor_y)
        c, s = np.cos(yaw), np.sin(yaw)
        along, across = sign*(c*x-s*y), s*x+c*y
        outside = self.valid & ~mask if ground is None else self.valid & ground & ~mask

        def edge(distance, tangent, inward, span):
            hits, across_hits = [], []
            for axis in (0, 1):
                for direction in (-1, 1):
                    positive = np.roll(distance, direction, axis=axis) - distance
                    support = mask & np.roll(outside, direction, axis=axis) & (inward*positive > .006)
                    if axis == 0:
                        support[0 if direction == 1 else -1, :] = False
                    else:
                        support[:, 0 if direction == 1 else -1] = False
                    hits.extend((distance + positive*.5)[support])
                    across_hits.extend(tangent[support])
            if len(hits) < 7:
                return None
            hits, across_hits = np.asarray(hits), np.asarray(across_hits)
            best = None
            for candidate in np.unique(np.round(hits, 2)):
                accepted = abs(hits-candidate) <= .022
                if accepted.sum() >= 7 and np.ptp(across_hits[accepted]) >= span:
                    if best is None or accepted.sum() > best[0]:
                        best = (accepted.sum(), float(np.median(hits[accepted])))
            return None if best is None else best[1]

        front = edge(along, across, -1, .22)
        low = edge(across, along, -1, .15)
        high = edge(across, along, 1, .15)
        if low is None or high is None:
            if allow_single_side and (low is not None or high is not None):
                center = low + GOAL_WIDTH_M / 2 if low is not None else high - GOAL_WIDTH_M / 2
                return front, center
            return front, None
        if abs(high-low-GOAL_WIDTH_M) > .12:
            return front, None
        return front, (low+high)/2.

    def _end_observation(self, sign, walls, mask, yaw, ground=None, *, partial_side=False):
        end = walls.get((0, sign))
        center = self._consistent_center(walls)
        near_home = self.allow_partial_home and sign == -1 and end is not None and end <= .85
        front, goal_center = self._goal_extent(mask, yaw, sign, ground,
                                               allow_single_side=near_home or partial_side)
        if front is not None:
            inferred_end = front + END_DEPTH_M
            if end is None and inferred_end > .10:
                end = inferred_end
            elif end is not None and abs(end-inferred_end) > .13 and not near_home:
                # A colored patch need not be the scoring entrance.
                return EndGeometry(sign, end, center, False)
        if goal_center is not None:
            if center is not None and abs(center-goal_center) > .13:
                return EndGeometry(sign, end, center, False)
            center = goal_center
        seen = end is not None and center is not None and mask is not None
        if seen:
            points = self._mask_points(mask) @ self._rotation(yaw)
            inside = ((sign*points[:, 0] >= end-END_DEPTH_M-.045)
                      & (sign*points[:, 0] <= end+.035)
                      & (abs(points[:, 1]-center) <= GOAL_WIDTH_M/2+.04))
            seen = len(points) >= 36 and inside.sum() >= 28 and float(inside.mean()) >= .69
        return EndGeometry(sign, end, center, seen)

    def _region_at(self, disk, yaw, *, opponent):
        geometry = self.end_geometry[1 if opponent else -1]
        x, y = self._piece_center(disk) @ self._rotation(yaw)
        return geometry.classify(x, y)

    def _opponent_piece_region(self, disk, yaw, mask, partial=None):
        region = self._region_at(disk, yaw, opponent=True)
        if region != "end_unknown" or mask is None:
            return region
        # The disk occludes its own floor pixels. Look around its rim in
        # metric space, requiring paint on multiple sides of the same piece.
        cx, cy = self._piece_center(disk)
        along, across = np.array((cx, cy)) @ self._rotation(yaw)
        end = self.end_geometry[1]
        if not end.front < along < end.end:
            return region
        low, high = end.goal_sides
        if low is not None and not low < across < high:
            return region
        # A visible side and a confirmed end wall can locate the other side
        # using the goal width. Leave margins for ground projection error.
        if partial is not None and partial.goal_seen:
            left, right = partial.goal_sides
            if (partial.front + .045 < along < partial.end - .055
                    and left + .050 < across < right - .050):
                return "goal"
        dx = self.floor_x[None, :] - cx
        dy = self.floor_y[:, None] - cy
        r2 = dx*dx + dy*dy
        ring = self.valid & (r2 >= PIECE_RADIUS_M**2) & (r2 <= .085**2)
        supported = 0
        for half_x in (dx < 0, dx >= 0):
            for half_y in (dy < 0, dy >= 0):
                sector = ring & half_x & half_y
                if sector.sum() >= 5 and mask[sector].mean() >= .65:
                    supported += 1
        return "goal" if supported >= 3 else region

    def opponent_region_after_look(self, disk, disk_yaw, north_sign):
        """Reuse the locked bearing during a pure in-place scan."""
        if disk is None:
            return None
        region = self._region_at(disk, disk_yaw, opponent=True)
        if region == "start":
            return self.start_half_from_goal(disk, disk_yaw, north_sign, opponent=True)
        if region == "outside" and np.hypot(*self._piece_center(disk)) > OPPONENT_REVIEW_RANGE_M:
            return None
        return region if region in ("goal", "outside") else None

    def start_half_from_goal(self, disk, disk_yaw, north_sign, *, opponent=False):
        """Resolve the goal flank in the IMU-aligned axes of the shared pivot."""
        if disk is None or self._region_at(disk, disk_yaw, opponent=opponent) != "start":
            return None
        geometry = self.end_geometry[1 if opponent else -1]
        _, y = self._piece_center(disk) @ self._rotation(disk_yaw)
        return "upper" if north_sign*(y-geometry.center_y) > 0 else "lower"

    def _mask_points(self, mask):
        rows, cols = np.nonzero(mask)
        return np.column_stack((self.floor_x[cols], self.floor_y[rows]))

    def _clipped_home_marks(self, disks, mask, geometry, yaw, width):
        """Flag cropped detections at the own goal paint."""
        if geometry.end is None:
            return ()
        paint = self._mask_points(mask) if mask is not None else np.empty((0, 2))
        rotation = self._rotation(yaw)
        marks = []
        for disk in disks:
            x0, _, x1, _ = self.disk_boxes[disk]
            if disk.team is not None or (x0 > 8 and x1 < width - 8):
                continue
            center = self._piece_center(disk)
            x, y = center @ rotation
            if not -.035 <= geometry.end + x <= END_DEPTH_M + .045:
                continue
            near_paint = np.any(np.linalg.norm(paint - center, axis=1) <= .065)
            near_goal_corner = (
                geometry.center_y is not None
                and abs(geometry.end + x - END_DEPTH_M) <= .075
                and abs(abs(y - geometry.center_y) - GOAL_WIDTH_M / 2) <= .10
            )
            if near_paint or near_goal_corner:
                marks.append(disk)
        return tuple(marks)

    def conflicting_region(self, goal, regions, source):
        if goal is None:
            return None
        sample = (self.valid
                  & (self.floor_x[None, :] >= goal.forward + .035)
                  & (self.floor_x[None, :] <= goal.forward + .18)
                  & (abs(self.floor_y[:, None] - goal.lateral) <= .15))
        size = np.count_nonzero(sample)
        if size < 36:
            return None
        for label, region in regions.items():
            support = float(np.count_nonzero(sample & region) / size)
            if support >= .85:
                return dict(observed_region=label, label_support=support, source=source,
                            goal_body_m=[goal.forward, goal.lateral])
        return None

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

    def _floor_tracks(self, previous, current):
        """Return paired ground points in the respective vehicle frames."""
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
        pairs = []
        for before, after in zip(start[ids], end[ids]):
            a, b = self._floor_point(*(2 * before)), self._floor_point(*(2 * after))
            if a is not None and b is not None and .27 < a[0] < 1.38:
                pairs.append((a[:2], b[:2]))
        if len(pairs) < 6:
            return None
        return np.asarray(pairs).transpose(1, 0, 2)

    def floor_advance(self, previous, current):
        """Return a short visual forward-motion cue, in metres per frame."""
        tracks = self._floor_tracks(previous, current)
        if tracks is None:
            return None
        steps = tracks[0] - tracks[1]
        forward, lateral = np.median(steps, axis=0)
        agrees = (abs(steps[:, 0] - forward) < .012) & (abs(steps[:, 1] - lateral) < .015)
        if np.count_nonzero(agrees) >= max(5, .60 * len(steps)) and abs(lateral) < .025:
            return float(forward)
        return None

    def floor_motion(self, previous, current, yaw_delta, elapsed):
        """Map old ground coordinates into the new vehicle frame."""
        tracks = self._floor_tracks(previous, current)
        if tracks is None:
            return None
        return self._fit_floor_motion(*tracks, yaw_delta, elapsed)

    @staticmethod
    def _fit_floor_motion(old, new, yaw_delta, elapsed):
        model, inliers = cv2.estimateAffinePartial2D(
            np.ascontiguousarray(old), np.ascontiguousarray(new),
            method=cv2.RANSAC, ransacReprojThreshold=.024,
            maxIters=100, confidence=.99, refineIters=5)
        if model is None or inliers is None:
            return None
        keep = inliers.ravel().astype(bool)
        if np.count_nonzero(keep) < max(6, .65 * len(old)):
            return None
        before, after = old[keep], new[keep]
        if min(np.ptp(before, axis=0)) < .085:
            return None
        center_old, center_new = before.mean(axis=0), after.mean(axis=0)
        a, b = before - center_old, after - center_new
        c = np.einsum("ij,ij->", a, b)
        s = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        angle = float(np.arctan2(s, c))
        disagreement = np.arctan2(np.sin(angle + yaw_delta), np.cos(angle + yaw_delta))
        if abs(disagreement) > .045 or abs(np.hypot(*model[:, 0]) - 1.) > .10:
            return None
        # Fit a rigid transform, without the scale term used by OpenCV.
        rotation = OrbitVision._rotation(angle)
        translation = np.median(after - before @ rotation, axis=0)
        error = np.linalg.norm(after - (before @ rotation + translation), axis=1)
        if np.median(error) > .015 or np.linalg.norm(translation) > .9 * elapsed + .015:
            return None
        return float(translation[0]), float(translation[1]), angle

    def _scene(self, image, team, yaw, *, wide_detection=False):
        """Classical fallback: goal paint and a geometrically fitted wall seam."""
        _, masks = self._goals(image)
        return masks, None, self.wall_distance(image), None

    def inspect(self, image, team, *, debug=False, wide_detection=False, fill_own_goal=False,
                start_yaw=None):
        yaw = 0. if start_yaw is None else start_yaw
        rival = "B" if team == "A" else "A"
        masks, ground, wall, detections = self._scene(image, team, yaw, wide_detection=wide_detection)
        if detections is None:
            disks = self._disks(image, debug=debug, wide_detection=wide_detection)
        else:
            disks = self._disks(image, debug=debug, wide_detection=wide_detection, detections=detections)
        walls = self.wall_offsets(yaw)
        self.end_geometry = {
            sign: self._end_observation(sign, walls, masks.get(side), yaw, ground)
            for sign,side in ((-1,team),(1,rival))
        }
        own, away = self.end_geometry[-1], self.end_geometry[1]
        if self.allow_partial_home:
            marks = self._clipped_home_marks(disks, masks.get(team), own, yaw, image.shape[1])
            disks = tuple(disk for disk in disks if disk not in marks)
            for disk in marks:
                self.disk_boxes.pop(disk, None)
        self.own_end_range = own.end
        self.opponent_end_range, self.opponent_front_range = away.end, away.front
        away_low, away_high = away.goal_sides
        self.opponent_goal_bounds = (away.front, away_low, away_high) if away.goal_seen else (None,None,None)
        self.opponent_front_ahead = away.front is not None and abs((yaw+np.pi)%(2*np.pi)-np.pi) < .35
        low, high = own.goal_sides
        self.own_goal_far_range = (-low if team == "A" else high) if own.goal_seen else None
        self.own_lower_goal_far_range = (high if team == "A" else -low) if own.goal_seen else None
        self.start_zone_by_disk = {d:self._region_at(d, yaw, opponent=False) for d in disks}
        away_mask = masks.get(rival)
        partial = None
        if (disks and not away.goal_seen and away_mask is not None
                and 0 < walls.get((0, 1), float("inf")) <= 1.50):
            partial = self._end_observation(1, walls, away_mask, yaw, ground, partial_side=True)
        self.opponent_zone_by_disk = {
            d: self._opponent_piece_region(d, yaw, away_mask, partial) for d in disks
        }
        self.start_strip_disks = tuple(d for d in disks if self.start_zone_by_disk[d]=="start")
        self.opponent_start_disks = tuple(d for d in disks if self.opponent_zone_by_disk[d]=="start")

        goals, memberships = {}, {}
        self.paint_lines = {}
        self.goal_contradiction = None
        quads = ZoneQuads(self.floor_x, self.floor_y, self.valid) if debug else None
        rotation = self._rotation(yaw)
        for sign,side,zones in ((-1,team,self.start_zone_by_disk),(1,rival,self.opponent_zone_by_disk)):
            geometry = self.end_geometry[sign]
            if sign == 1:
                memberships[side] = tuple(d for d in disks if zones[d] == "goal")
            if not geometry.goal_seen:
                continue
            entry = np.array((sign*geometry.front, geometry.center_y)) @ rotation.T
            back = np.array((sign*geometry.end, geometry.center_y)) @ rotation.T
            # The home front edge may pass behind the axle before the loaded
            # blade finishes the push. Keep its lateral alignment cue.
            if entry[0] > -.08 or (self.allow_partial_home and sign == -1 and back[0] > .08):
                goals[side] = Goal(side, float(entry[0]), float(entry[1]), float(back[0]))
            if sign == -1:
                memberships[side] = tuple(d for d in disks if zones[d] == "goal")
            if quads is not None:
                a, b = geometry.goal_sides
                ends = np.array(((sign*geometry.front,a),(sign*geometry.front,b),
                                 (sign*geometry.end,b),(sign*geometry.end,a))) @ rotation.T
                self.paint_lines["goal_quad_lines" if sign==-1 else "away_goal"] = quads.project_edges(ends,self)
                if sign==-1:
                    self.paint_lines["entry_line"] = []
                    entry_edges = quads.project_edges(ends[:2],self,closed=False)
                    if entry_edges:
                        self.paint_lines["entry_line"] = entry_edges[0]
                    self.paint_lines["entry_body_m"] = entry.tolist()
        if debug:
            self.paint_lines["goal"] = [line for side in goals for line in self._contours(masks[side], self.floor_uv)]
        outside = self.start_strip_disks
        return disks, goals, memberships, outside, wall

    def wall_distance(self, image):
        # The wall/floor seam must agree over multiple image columns.
        wall = np.median(image[88:145, 155:485], axis=(0, 1))
        columns = np.arange(52, image.shape[1] - 51, 6)
        matching = np.max(np.abs(image[140:, columns] - wall), axis=2) <= 12
        supported = matching[:-4] | matching[1:-3] | matching[2:-2] | matching[3:-1] | matching[4:]
        rows = np.argmax(~supported, axis=0) + 140
        points = [self._floor_point(int(col), int(row)) for col, row in zip(columns, rows)
                  if 190 < row < 470]
        self.wall_points = np.asarray([p[:2] for p in points if p is not None]).reshape(-1, 2)
        ranges = self.wall_points[abs(self.wall_points[:, 1]) < .28, 0]
        if len(ranges) >= 10:
            edge = float(np.quantile(ranges, .2))
            if np.count_nonzero(abs(ranges - edge) < .028) >= 8:
                return edge
        return None

    def wall_offsets(self, yaw):
        """Visible wall planes relative to the car, in the starting heading axes."""
        c, s = np.cos(yaw), np.sin(yaw)
        local = self.wall_points @ np.array(((c, s), (-s, c)))
        walls = {}
        for axis in (0, 1):
            for sign in (-1, 1):
                offsets = sign * local[:, axis]
                best_support = 0
                for distance in offsets[offsets > .07]:
                    inliers = abs(offsets - distance) <= .025
                    count = np.count_nonzero(inliers)
                    if count >= 6 and count > best_support and np.ptp(local[inliers, 1-axis]) >= .14:
                        walls[axis, sign] = float(np.median(offsets[inliers]))
                        best_support = count
        return walls

    def wall_lines(self, yaw):
        """Fit visible wall/floor segments in the IMU-aligned ground plane for display."""
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array(((c, s), (-s, c)))
        local = self.wall_points @ rotation
        quads = ZoneQuads(self.floor_x, self.floor_y, self.valid)
        segments = []
        for (axis, sign), distance in self.wall_offsets(yaw).items():
            inliers = local[abs(sign * local[:, axis] - distance) <= .020]
            if len(inliers) < 8:
                continue
            along = np.quantile(inliers[:, 1-axis], (.05, .95))
            if np.ptp(along) < .18:
                continue
            ends = np.zeros((2, 2))
            ends[:, axis] = sign * distance
            ends[:, 1-axis] = along
            segments.extend(quads.project_edges(ends @ rotation.T, self, closed=False, clip_to_grid=False))
        return segments

    def piece_side_wall(self, disk, yaw, clearance):
        """Return the visible side wall sign if the piece is too near it to orbit."""
        c, s = np.cos(yaw), np.sin(yaw)
        local = self.wall_points @ np.array(((c, s), (-s, c)))
        lateral = float(disk.forward * s + disk.lateral * c)
        candidates = []
        for (axis, sign), distance in self.wall_offsets(yaw).items():
            gap = distance - sign * lateral
            if axis != 1 or not -.03 <= gap <= clearance:
                continue
            support = local[abs(sign * local[:, 1] - distance) <= .020, 0]
            if len(support) >= 8 and np.ptp(support) >= .18:
                candidates.append((gap, sign))
        return min(candidates)[1] if candidates else None
