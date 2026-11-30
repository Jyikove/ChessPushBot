"""Painted zone membership and wall clearance for the orbit strategy."""
import cv2
import numpy as np

from .vision import Vision
from .start_box import box_evidence
from .zone_quads import ZoneQuads

START_STRIP_DEPTH_M = .40
START_EDGE_MARGIN_M = .015
PIECE_RADIUS_M = .0335
OPPONENT_PAINT_MARGIN_M = .008
OPPONENT_WALL_MARGIN_M = .018
OPPONENT_REVIEW_RANGE_M = .60
OPPONENT_REVIEW_FRONT_BAND_M = .075


class OrbitVision(Vision):
    def reset(self):
        super().reset()
        self.paint_lines = {}
        self.goal_contradiction = None
        self.wall_points = np.empty((0, 2))
        self.home_strip_ahead = False
        self.start_strip_disks = ()
        self.opponent_start_disks = ()
        self.start_zone_by_disk = {}
        self.start_box_frame = None
        self.opponent_box_frame = None
        self.opponent_zone_by_disk = {}
        self.opponent_goal_points = np.empty((0, 2))
        self.opponent_end_range = None
        self.opponent_paint_bounds = (None, None, None)
        self.opponent_front_range = None
        self.opponent_front_ahead = False
        self.own_goal_points = np.empty((0, 2))
        self.own_end_range = None
        self.own_goal_far_range = None
        self.own_lower_goal_far_range = None

    @staticmethod
    def _band_mask(r, b, team):
        if team == "A":
            return (r >= .014) & (r < .041) & (abs(b) < .027)
        return (b >= -.010) & (b < .036) & (r >= -.048) & (r < -.019)

    @staticmethod
    def _paint_boundary(band, floor, x, y, direction):
        """Fit a paint transition from two independently identified surfaces."""
        axis = 1 if abs(direction[0]) >= abs(direction[1]) else 0
        step = direction[0] if axis == 1 else direction[1]
        a = (slice(None), slice(None, -1)) if axis == 1 else (slice(None, -1), slice(None))
        b = (slice(None), slice(1, None)) if axis == 1 else (slice(1, None), slice(None))
        inside, outside = (a, b) if step > 0 else (b, a)
        support = band[inside] & floor[outside]
        if np.count_nonzero(support) < 9:
            return None
        offsets = ((x[a] + x[b]) * .5)[support]
        across = ((y[a] + y[b]) * .5)[support]
        inset = abs(offsets - np.median(offsets)) < .017
        if np.count_nonzero(inset) >= 9 and inset.mean() >= .60 and np.ptp(across[inset]) >= .14:
            return float(np.median(offsets[inset]))
        return None

    @classmethod
    def _strip_front_distance(cls, band, floor, x, y, direction):
        edge = cls._paint_boundary(band, floor, x, y, direction)
        return None if edge is None else START_STRIP_DEPTH_M - edge

    def _own_goal_ranges(self, start, scoring, neutral, yaw, team):
        c, s = np.cos(yaw), np.sin(yaw)
        x = c * self.floor_x[None, :] - s * self.floor_y[:, None]
        y = s * self.floor_x[None, :] + c * self.floor_y[:, None]
        wall = self.wall_offsets(yaw).get((0, -1))
        self.own_end_range = wall if wall is not None else self._strip_front_distance(
            start | scoring, neutral, x, y, (c, -s))
        south = -1 if team == "A" else 1
        def goal_depth(sign):
            direction = sign * s, sign * c
            longitudinal = sign * y
            far = self._paint_boundary(scoring, start, longitudinal, x, direction)
            if far is not None:
                return far
            front = self._paint_boundary(start, scoring, longitudinal, x, direction)
            return None if front is None else front + .60

        self.own_goal_far_range = goal_depth(south)
        self.own_lower_goal_far_range = goal_depth(-south)

    def _start_zone_membership(self, disks, band, goal_mask, neutral_floor, yaw):
        """Use center and nearby paint at the same field latitude."""
        result = dict.fromkeys(disks, "unknown")
        if not disks:
            return result
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array(((c, s), (-s, c)))
        start_x = c * self.floor_x[None, :] - s * self.floor_y[:, None]
        start_y = s * self.floor_x[None, :] + c * self.floor_y[:, None]
        uncovered = self.valid.copy()
        u, v = self.floor_uv[..., 0], self.floor_uv[..., 1]
        for x0, y0, x1, y1 in self.disk_boxes.values():
            uncovered &= ~((u >= x0 - 2) & (u <= x1 + 2) & (v >= y0 - 2) & (v <= y1 + 2))
        wall = self.wall_offsets(yaw).get((0, -1))
        if wall is None:
            wall = self._strip_front_distance(band, neutral_floor, start_x, start_y, (c, -s))
        if wall is None:
            for disk in disks:
                x, y = self._piece_center(disk) @ rotation
                near_row = uncovered & (abs(start_y - y) <= .04)
                shoulders = tuple(near_row & (.045 <= side * (start_x - x))
                                  & (side * (start_x - x) <= .15) for side in (-1, 1))
                both_neutral = all(np.count_nonzero(patch) >= 6 and
                                   np.count_nonzero(patch & neutral_floor) >= .9 * np.count_nonzero(patch)
                                   for patch in shoulders)
                # The painted end strip spans the field width. Bare floor
                # beside the piece at the same depth supplies another cue
                # when one shoulder is hidden by the piece or a side wall.
                across = abs(start_y - y)
                beside = uncovered & (abs(start_x - x) <= .020) & (across >= .052) & (across <= .15)
                count = np.count_nonzero(beside)
                lateral_neutral = (count >= 10 and np.count_nonzero(beside & (start_x <= x)) >= 4
                                   and np.count_nonzero(beside & neutral_floor) >= .95 * count)
                if both_neutral or lateral_neutral:
                    result[disk] = "outside"
            return result
        start_x += wall
        visible_shoulder = uncovered & (start_x >= .012) & (start_x <= START_STRIP_DEPTH_M - .012)
        for disk in disks:
            x, y = self._piece_center(disk) @ rotation
            x += wall
            if x > START_STRIP_DEPTH_M + START_EDGE_MARGIN_M:
                result[disk] = "outside"
                continue
            if x < 0. or x >= START_STRIP_DEPTH_M - START_EDGE_MARGIN_M:
                continue
            distance = abs(start_x - x)
            same_row = visible_shoulder & (abs(start_y - y) <= .026) & (distance >= .045)
            sample = same_row & (distance <= .145)
            size = np.count_nonzero(sample)
            if size < 7:
                sample = same_row & (distance <= .21)
                size = np.count_nonzero(sample)
                if size < 7:
                    continue
            color_support = np.count_nonzero(sample & band) / size
            goal_support = np.count_nonzero(sample & goal_mask) / size
            if color_support >= .65 and goal_support <= .18:
                result[disk] = "start"
            elif goal_support >= .65:
                result[disk] = "outside"
        return result

    def _piece_center(self, disk):
        rim = np.array((disk.forward, disk.lateral))
        ray = rim - self.camera_origin[:2]
        return rim + PIECE_RADIUS_M * ray / max(.05, np.linalg.norm(ray))

    def _opponent_zone_membership(self, disks, band, scoring, neutral, yaw):
        """Classify the opponent's end strip from paint and observed boundary geometry."""
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array(((c, s), (-s, c)))
        x = c * self.floor_x[None, :] - s * self.floor_y[:, None]
        y = s * self.floor_x[None, :] + c * self.floor_y[:, None]
        clear = self.valid.copy()
        u, v = self.floor_uv[..., 0], self.floor_uv[..., 1]
        for x0, y0, x1, y1 in self.disk_boxes.values():
            clear &= ~((u >= x0 - 2) & (u <= x1 + 2) & (v >= y0 - 2) & (v <= y1 + 2))
        band, scoring, neutral = (mask & clear for mask in (band, scoring, neutral))
        front = self._paint_boundary(band | scoring, neutral, x, y, (c, -s))
        paint_front = front
        depth_margin = OPPONENT_PAINT_MARGIN_M if front is not None else OPPONENT_WALL_MARGIN_M
        wall = self.wall_offsets(yaw).get((0, -1))
        self.opponent_end_range = START_STRIP_DEPTH_M - front if front is not None else wall
        if front is None and wall is not None:
            front = START_STRIP_DEPTH_M - wall
        # A forward advance without a detected piece needs visible paint.
        # Use the near edge of a broad colored region as a range cue when
        # its paint transition is broken by the line or perspective.
        colored = band | scoring
        probe_front = front
        if probe_front is None and np.count_nonzero(colored) >= 65 and np.ptp(y[colored]) >= .18:
            probe_front = float(np.quantile(x[colored], .94))
        self.opponent_front_range = -probe_front if probe_front is not None else None
        self.opponent_front_ahead = np.count_nonzero(colored & (abs(self.floor_y[:, None]) < .16)) >= 12
        high = self._paint_boundary(scoring, band, y, x, (s, c))
        low = self._paint_boundary(band, scoring, y, x, (s, c))
        if low is not None and high is not None and abs(high - low - .60) > .05:
            low = high = None
        elif low is not None:
            high = low + .60 if high is None else high
        elif high is not None:
            low = high - .60
        self.opponent_paint_bounds = paint_front, low, high
        gy, gx = np.nonzero(scoring)
        self.opponent_goal_points = np.column_stack((self.floor_x[gx], self.floor_y[gy]))
        result = {}
        for disk in disks:
            center = self._piece_center(disk)
            forward, lateral = center @ rotation
            depth = None if front is None else front - forward
            if (probe_front is not None and abs(probe_front - forward) <= OPPONENT_REVIEW_FRONT_BAND_M
                    and np.linalg.norm(center) > OPPONENT_REVIEW_RANGE_M):
                result[disk] = "end_far"
                continue
            if depth is not None and (depth < -depth_margin or depth > .45):
                result[disk] = "outside"
                continue
            # Sample visible paint at the disk's latitude, including lateral
            # shoulders when its image hides the fore/aft patches.
            dx, dy = abs(x - forward), abs(y - lateral)
            neighborhood = clear & (((dy <= .026) & (dx <= .19)) | ((dy <= .055) & (dx <= .075)))
            if front is not None:
                neighborhood &= (x < front - .004) & (x >= front - .41)
            counts = [np.count_nonzero(neighborhood & paint) for paint in (band, scoring)]
            total = sum(counts)
            local = ("start" if total >= 7 and counts[0] >= .74 * total else
                     "goal" if total >= 7 and counts[1] >= .83 * total else "unknown")
            if depth is None or abs(depth) <= depth_margin:
                near_disk = clear & (dx <= .075) & (dy <= .045)
                if np.count_nonzero(near_disk & neutral) >= 8:
                    local = "unknown"
                elif depth is None and np.count_nonzero(near_disk & (band | scoring)) < 6:
                    local = "unknown"
            if low is not None and high is not None:
                gap = min(abs(lateral - low), abs(lateral - high))
                if gap <= OPPONENT_PAINT_MARGIN_M:
                    local = "unknown"
                elif local != "unknown" or (depth is not None and depth > depth_margin):
                    local = "goal" if low < lateral < high else "start"
            if local == "unknown" and depth is not None and -depth_margin <= depth <= .42:
                local = "end_unknown"
            result[disk] = local
        return result

    def opponent_region_after_look(self, disk, disk_yaw, north_sign):
        """Compare the last locked position with paint observed from the same pivot."""
        front, low, high = self.opponent_paint_bounds
        if front is None:
            return None
        c, s = np.cos(disk_yaw + np.pi), np.sin(disk_yaw + np.pi)
        forward, lateral = self._piece_center(disk) @ np.array(((c, s), (-s, c)))
        depth = front - forward
        if depth < -OPPONENT_PAINT_MARGIN_M:
            return "outside" if np.hypot(forward, lateral) <= OPPONENT_REVIEW_RANGE_M else None
        if not OPPONENT_PAINT_MARGIN_M < depth < START_STRIP_DEPTH_M or low is None or high is None:
            return None
        if lateral < low - OPPONENT_PAINT_MARGIN_M:
            return "upper" if north_sign > 0 else "lower"
        if lateral > high + OPPONENT_PAINT_MARGIN_M:
            return "lower" if north_sign > 0 else "upper"
        if low + OPPONENT_PAINT_MARGIN_M < lateral < high - OPPONENT_PAINT_MARGIN_M:
            return "goal"
        return None

    def start_half_from_goal(self, disk, disk_yaw, view_yaw, north_sign, *, opponent=False):
        """Compare a known strip piece against the visible scoring paint in field axes."""
        points = self.opponent_goal_points if opponent else self.own_goal_points
        if len(points) < 40:
            return None
        goal = north_sign * (points @ (np.sin(view_yaw), np.cos(view_yaw)))
        low, high = np.quantile(goal, (.04, .96))
        if high - low < .07:
            return None
        target = north_sign * (self._piece_center(disk) @ (np.sin(disk_yaw), np.cos(disk_yaw)))
        if target > high + .025:
            return "upper"
        if target < low - .025:
            return "lower"
        return None

    def _field_outline(self, quads, mask, limit):
        return [segment for quad in quads.fit_quads(mask, self.valid, limit)
                for segment in quads.project_edges(quad, self)]

    def start_box_evidence(self, disk, yaw, team, *, opponent=False):
        """Whether this strip contains the painted box, or None if unresolved."""
        frame = self.opponent_box_frame if opponent else self.start_box_frame
        disks = self.opponent_start_disks if opponent else self.start_strip_disks
        if frame is None or disk not in disks:
            return None
        image, labels = frame
        if opponent:
            yaw += np.pi
        row = int(np.argmin(abs(self.floor_y - disk.lateral)))
        col = int(np.argmin(abs(self.floor_x - disk.forward)))
        nearby = labels[max(0, row-2):row+3, max(0, col-2):col+3]
        counts = np.bincount(nearby.ravel())[1:]
        if not counts.size or not counts.max():
            return None
        ys, xs = np.nonzero(labels == 1 + counts.argmax())
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array(((c, s), (-s, c)))
        part = np.column_stack((self.floor_x[xs], self.floor_y[ys])) @ rotation
        walls = self.wall_offsets(yaw)
        end = self.opponent_end_range if opponent else walls.get((0, -1))
        if end is None:
            return None
        # The connected band containing the disk must fit within its 700 mm
        # half-strip under the box hypothesis, allowing for mask edge error.
        low, high = np.quantile(part[:, 1], (.02, .98))
        min_origin, max_origin = high - .73, low + .03
        if side := walls.get((1, -1)):
            min_origin, max_origin = max(min_origin, -side-.025), min(max_origin, -side+.025)
        if min_origin > max_origin:
            return None
        origins = np.linspace(min_origin, max_origin,
                              max(2, int(np.ceil((max_origin-min_origin)/.01)) + 1))
        return box_evidence(self, image, team, -end, origins, rotation)

    def _start_strip_ahead(self, mask):
        floor_ahead = ((self.floor_x[None, :] <= .55) & (abs(self.floor_y[:, None]) <= .20))
        return bool(np.count_nonzero(mask & self.valid & floor_ahead) >= 50)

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

    def inspect(self, image, team, *, debug=False, wide_detection=False, fill_own_goal=False,
                start_yaw=None):
        disks = self._disks(image, debug=debug, wide_detection=wide_detection)
        goals, masks = self._goals(image)
        if team in goals:
            rows, cols = np.nonzero(masks[team] & self.valid)
            self.own_goal_points = np.column_stack((self.floor_x[cols], self.floor_y[rows]))
        else:
            self.own_goal_points = np.empty((0, 2))
        display_masks = {side: masks[side] for side in goals} if debug else None
        if fill_own_goal and team in goals:
            visible = masks[team].astype(np.uint8)
            hull = cv2.convexHull(cv2.findNonZero(visible))
            cv2.fillConvexPoly(visible, hull, 1)
            masks[team] = visible.astype(bool)
        floor = cv2.remap(image, self.floor_uv, None, cv2.INTER_LINEAR).astype(np.float32)
        red, green, blue = np.moveaxis(floor, -1, 0)
        total = np.maximum(floor.sum(axis=-1), 1.)
        r, b = (red - green) / total, (blue - green) / total
        band = self._band_mask(r, b, team)
        band &= self.valid & (total > 265)
        rival = "B" if team == "A" else "A"
        regions = {"start_strip": band}
        if rival in goals:
            regions["opponent_score_zone"] = masks[rival]
        self.goal_contradiction = self.conflicting_region(goals.get(team), regions, "paint_classifier")
        own_mask = masks[team] if team in goals else None
        if own_mask is not None:
            band = band & ~cv2.dilate(own_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8))
        connected = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 70) + 1
        band = np.isin(labels, connected)
        self.start_box_frame = image, np.where(band, labels, 0)
        self.home_strip_ahead = self._start_strip_ahead(band)
        if debug:
            quads = ZoneQuads(self.floor_x, self.floor_y, self.valid)
            away_band = self._band_mask(r, b, rival) & self.valid & (total > 265)
            self.paint_lines = {
                "goal": [line for side in goals for line in self._contours(masks[side], self.floor_uv)],
                "start": self._contours(band, self.floor_uv),
                "goal_quad_lines": self._field_outline(quads, display_masks[team], 1)
                if team in display_masks else [],
                "away_goal": self._field_outline(quads, display_masks[rival], 1)
                if rival in display_masks else [],
                "start_quad_lines": self._field_outline(quads, band, 2)
                + self._field_outline(quads, away_band, 2),
            }
        memberships = {side: tuple(d for d in disks if self._within_mask(d, masks[side])) for side in goals}
        wall = self.wall_distance(image)
        if start_yaw is None:
            self.start_strip_disks = tuple(d for d in disks if d not in memberships.get(team, ())
                                           and self._within_mask(d, band))
        else:
            goal_region = masks[team] if team in goals else np.zeros_like(band)
            neutral_floor = self.valid & (total > 265) & (abs(r + .010) < .011) & (abs(b + .014) < .010)
            self._own_goal_ranges(regions["start_strip"], goal_region, neutral_floor, start_yaw, team)
            self.start_zone_by_disk = self._start_zone_membership(
                disks, regions["start_strip"], goal_region, neutral_floor, start_yaw)
            self.start_strip_disks = tuple(d for d in disks if self.start_zone_by_disk[d] == "start")
            rival_band = self._band_mask(r, b, rival) & self.valid & (total > 265)
            rival_goal = masks[rival] if rival in goals else np.zeros_like(band)
            self.opponent_zone_by_disk = self._opponent_zone_membership(
                disks, rival_band, rival_goal, neutral_floor, start_yaw + np.pi)
            self.opponent_start_disks = tuple(d for d in disks if self.opponent_zone_by_disk[d] == "start")
            memberships[rival] = tuple(d for d in disks if self.opponent_zone_by_disk[d] == "goal")
            _, rival_labels = cv2.connectedComponents(rival_band.astype(np.uint8))
            self.opponent_box_frame = image, rival_labels
            for disk in self.opponent_start_disks:
                if self.start_zone_by_disk[disk] == "unknown":
                    self.start_zone_by_disk[disk] = "outside"
        outside = tuple(d for d in self.start_strip_disks if d.team == team)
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
