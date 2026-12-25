"""Shared FP16 detection and field segmentation for relative geometry."""
import json
import math
from pathlib import Path

import cv2
import ncnn
import numpy as np

from shape_runtime import postprocess, prepare
from ..modeling.field_labels import LITE_FIELD_CLASSES
from .orbit_vision import OrbitVision, END_DEPTH_M

SIZE = (104, 80)
BACKGROUND, FLOOR, GOAL, WALL, OTHER = range(len(LITE_FIELD_CLASSES))


class HomeZoneVision(OrbitVision):
    def __init__(self, camera, model):
        super().__init__(camera)
        path = Path(model).resolve()
        stem = path/"field" if path.is_dir() else path
        meta = json.loads(stem.with_suffix(".json").read_text())
        if (tuple(meta["labels"]) != LITE_FIELD_CLASSES or meta["boundary"] != "wall_floor_seam"
                or meta["input_wh"] != [416, 320]):
            raise ValueError("Expected compact field model with five regions and a wall/floor seam")
        self.outputs = meta["outputs"]
        self.input_name = meta["input"]
        self.graph = ncnn.Net()
        options = self.graph.opt
        options.num_threads = 2
        options.use_vulkan_compute = False
        options.use_fp16_storage = True
        options.use_fp16_arithmetic = True
        options.use_fp16_packed = True
        if (self.graph.load_param(str(stem) + ".ncnn.param") != 0
                or self.graph.load_model(str(stem) + ".ncnn.bin") != 0):
            raise ValueError(f"Could not load shared vision graph {stem}")
        self.heading = 0.
        self.reset()

    def reset(self):
        super().reset()
        self.confirmed = ()
        self.previous_inside = ()
        self.previous_heading = self.heading
        self.entry = None
        self.entry_line = None
        self.home_finish_paint = False
        self.own_goal_confidence = None
        self.push_occupancy = None
        self.crowded_end_range = None
        self.crowded_gap_range = None
        self.home_wall_fills_view = False
        self.learned_wall_offsets = {}
        self.patrol_floor_clear = False

    def _predict(self, image):
        data, transform = prepare(image[:, :, ::-1], (416, 320))
        with self.graph.create_extractor() as extractor:
            if extractor.input(self.input_name, data) != 0:
                raise RuntimeError("Could not submit field image")
            outputs = []
            for key in ("detections", "region_logits", "boundary_logits"):
                code, result = extractor.extract(self.outputs[key])
                if code != 0:
                    raise RuntimeError(f"Failed to extract field model output {key}")
                outputs.append(np.array(result, np.float32, copy=True))
        raw, regions, seam = outputs
        if raw.shape != (5,2730) or regions.shape != (5,40,52) or seam.shape != (1,40,52):
            raise ValueError("Unexpected compact field network output")
        logits = cv2.resize(regions.transpose(1,2,0), SIZE, interpolation=cv2.INTER_LINEAR)
        labels = logits.argmax(axis=2).astype(np.uint8)
        # CameraVision can prepare a frame before the policy resets. Keep the
        # scores paired with that exact label array, never with the last goal.
        self._region_scores = labels, logits, transform
        edge = cv2.resize(seam[0], SIZE, interpolation=cv2.INTER_LINEAR)
        return labels, edge, raw, transform

    def _goal_confidence(self, labels, uv, mask):
        """Mean goal softmax over distinct image cells in the accepted home component."""
        scores = getattr(self, "_region_scores", None)
        if mask is None or scores is None or scores[0] is not labels:
            return None
        x, y = np.rint(uv[mask]).astype(np.int32).T
        h, w = labels.shape
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        cells = np.unique(y[valid] * w + x[valid])
        cells = cells[labels.ravel()[cells] == GOAL]
        if len(cells) < 4:
            return None
        return self._mean_goal_score(scores[1].reshape(h*w, -1)[cells])

    @staticmethod
    def _mean_goal_score(logits):
        # The selected class is already the argmax, so all exponents are <= 0.
        probability = 1. / np.exp(logits - logits[:, GOAL:GOAL+1]).sum(axis=1)
        return float(probability.mean())

    def push_goal_bearing(self, image, team):
        """Image cue only while facing home. Never supplies a range or confirms entry."""
        scores = getattr(self, "_region_scores", None)
        if scores is None:
            return None
        labels, logits, transform = scores
        _, components, stats, centers = cv2.connectedComponentsWithStats((labels == GOAL).astype(np.uint8))
        # Reject small patches, the bottom edge of the blade and ambiguous pairs.
        ids = [i for i, (x, y, w, h, area) in enumerate(stats) if i and area >= 80
               and w >= 20 and h >= 4 and y + h < labels.shape[0] and y > 0]
        if not ids:
            return None
        ids.sort(key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
        best = ids[0]
        if len(ids) > 1 and stats[ids[1], -1] >= .5 * stats[best, -1]:
            return None
        scale, left, top, _, _ = transform
        rows, cols = np.nonzero(components == best)
        x = np.rint((4*cols + 1.5 - left) / scale).astype(int)
        y = np.rint((4*rows + 1.5 - top) / scale).astype(int)
        inside = (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
        if inside.sum() < 80:
            return None
        pixels = image[y[inside], x[inside]].astype(np.int16)
        red_minus_blue = np.median(pixels[:, 0] - pixels[:, 2])
        if (red_minus_blue if team == "A" else -red_minus_blue) < 5:
            return None
        score = self._mean_goal_score(logits[rows, cols])
        u, v = (centers[best] * 4. + 1.5 - (left, top)) / scale
        return self.box_bearing((u, v, u, v)), score

    def _seam_points(self, labels, edge, transform, *, occluded=False):
        # A painted line can activate the boundary head. Require supporting
        # wall above and ground below before treating it as wall evidence.
        wall = labels == WALL
        floor = np.isin(labels, (FLOOR, GOAL))
        supported = np.zeros_like(wall)
        supported[2:-2] = (wall[0:-4] | wall[1:-3]) & (floor[3:-1] | floor[4:])
        supported &= edge >= 0
        if occluded:
            # The seam can remain visible in gaps even when pieces cover the floor.
            other = labels == OTHER
            supported[2:-2] |= (wall[:-4] & wall[1:-3]
                                 & (other[3:-1] | other[4:]) & (edge[2:-2] >= .60))
        score = np.where(supported, edge, -np.inf)
        ys = score.argmax(axis=0)
        columns = np.flatnonzero(supported.any(axis=0))
        scale,left,top,_,_ = transform
        points = []
        for col in columns:
            point = self._floor_point(((col+.5)*4-.5-left)/scale,
                                      ((ys[col]+.5)*4-.5-top)/scale)
            if point is not None and .12 < point[0] < 2.6:
                points.append(point[:2])
        return np.asarray(points).reshape(-1,2)

    def _crowded_end_range(self, labels, edge, transform, yaw, strict_points):
        """Fit a near end wall from separate gaps in the pile."""
        if len(strict_points) < 8 or math.cos(yaw) > -.949:
            return None
        # Use the seam's forward range in the camera/vehicle plane. Unlike the
        # navigation wall fit, this cue only needs to establish proximity.
        strict_ranges = strict_points[:, 0]
        points = self._seam_points(labels, edge, transform, occluded=True)
        ranges = points[:, 0]
        best_support, depth = 0, None
        for candidate in ranges[(ranges >= .12) & (ranges <= .38)]:
            inlier = abs(ranges - candidate) <= .022
            count = int(inlier.sum())
            if (count > best_support and count >= 12
                    and np.count_nonzero(abs(strict_ranges - candidate) <= .022) >= 8
                    and np.ptp(points[inlier, 1]) >= .09):
                best_support, depth = count, float(np.median(ranges[inlier]))
        return depth

    @staticmethod
    def _wall_fills_view(image, labels, transform, occupancy):
        """Recognize a continuous wall surface extending below the camera view."""
        if occupancy["pieces"] > .03:
            return False
        scale, left, top, width, height = transform
        col0, col1 = (round((left + scale * width * f) / 4) for f in (.08, .92))
        row0, row1 = (round((top + scale * height * f) / 4) for f in (.08, .60))
        upper_wall = labels[row0:row1, col0:col1] == WALL
        if upper_wall.mean() < .90:
            return False
        view = image[round(.08 * height):round(.98 * height), round(.08 * width):round(.92 * width)]
        small = cv2.resize(view, (84, 64), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.int16)
        # A close wall can be mislabeled as floor at the bottom by the model.
        # Check that the surface continues there without a floor or seam edge.
        upper = np.median(lab[:24], axis=(0, 1))
        lower = np.median(lab[-16:], axis=(0, 1))
        luminance = lab[:, :, 0]
        breaks = abs(luminance[2:] - luminance[:-2])
        return bool(upper[0] >= 85 and abs(upper[0] - lower[0]) <= 36
                    and np.max(abs(upper[1:] - lower[1:])) <= 7
                    and np.quantile(breaks, .95) <= 8 and np.max(np.median(breaks, axis=1)) <= 8)

    def _crowded_gap_range(self, image, labels, transform, detections):
        """Measure the dark wall foot through exposed gaps in a dense pile."""
        scale, left, top, width, height = transform
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.int16)
        columns = np.arange(round(.05 * width), round(.95 * width), 4)
        rows = np.arange(round(.47 * height), round(.85 * height), 2)
        label_columns = np.clip(((columns * scale + left) / 4).astype(int), 0, labels.shape[1] - 1)
        label_rows = np.clip((((rows - 23) * scale + top) / 4).astype(int), 0, labels.shape[0] - 1)
        wall = labels[np.ix_(label_rows, label_columns)] == WALL
        upper = gray[np.ix_(rows - 20, columns)]
        lower = gray[np.ix_(rows + 16, columns)]
        stripe = np.minimum.reduce([gray[np.ix_(rows + offset, columns)] for offset in (-2, 0, 2)])
        contrast = np.minimum(upper, lower) - stripe
        supported = wall & (upper >= 106) & (lower >= 115) & (contrast >= 33)
        for detection in detections:
            x0, y0, x1, y1 = detection["box"]
            supported &= ~(((rows >= y0) & (rows <= y1))[:, None]
                           & ((columns >= x0) & (columns <= x1))[None, :])
        chosen_rows = np.where(supported, contrast, -1).argmax(axis=0)
        candidates = []
        for index in np.flatnonzero(supported.any(axis=0)):
            point = self._floor_point(columns[index], rows[chosen_rows[index]])
            if point is not None and .22 <= point[0] <= .46:
                candidates.append((index, point[0]))
        if len(candidates) < 8:
            return None
        columns_found, ranges = np.asarray(candidates).T
        # A continuous strip outside the boxes distinguishes the wall foot from
        # disconnected highlights on individual pieces.
        segments = np.split(np.arange(len(ranges)), np.flatnonzero(np.diff(columns_found) > 2) + 1)
        best = []
        for segment in segments:
            if len(segment) < 8:
                continue
            depth = ranges[segment]
            consistent = segment[abs(depth - np.median(depth)) <= .025]
            if len(consistent) > len(best):
                best = consistent
        return float(np.median(ranges[best])) if len(best) >= 8 else None

    def _piece_boxes(self, raw, transform, wide_detection):
        if wide_detection:
            return postprocess(raw, transform)
        return postprocess(raw, transform, conf=.30, iou=.55)

    def _finish_paint(self, image, labels, transform, team, yaw, end):
        """Check exposed ground on both sides of the camera near the end wall."""
        c, s = np.cos(yaw), np.sin(yaw)
        if end is None or end > .30 or c > -.983:
            return False
        along, across = np.meshgrid(end - np.arange(.012, .09, .009),
                                    np.r_[np.arange(-.075, -.012, .009), np.arange(.018, .076, .009)])
        xyz = np.column_stack(((-c*along + s*across).ravel(),
                               (s*along + c*across).ravel(), np.zeros(along.size)))
        optical = (xyz - self.camera_origin) @ self.optical_to_car
        uv, _ = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), self.intrinsics, self.distortion)
        u, v = np.rint(uv[:, 0]).astype(int).T
        h, w = image.shape[:2]
        valid = (optical[:, 2] > .05) & (u >= 1) & (u < w-1) & (v >= h/3) & (v < h-1)
        scale, left, top, _, _ = transform
        for side in (-1, 1):
            keep = valid & (side*across.ravel() > 0)
            if keep.sum() < 5:
                return False
            x, y = u[keep], v[keep]
            model_x = np.clip(((x*scale + left)/4).astype(int), 0, labels.shape[1]-1)
            model_y = np.clip(((y*scale + top)/4).astype(int), 0, labels.shape[0]-1)
            if (labels[model_y, model_x] == GOAL).mean() >= .72:
                continue
            red, green, blue = image[y, x].astype(np.float32).T
            total = np.maximum(red + green + blue, 1.)
            primary = (red - green if team == "A" else blue - green) / total
            secondary = (blue - green if team == "A" else red - green) / total
            if ((primary >= .024) & (abs(secondary) <= .05)).mean() < .72:
                return False
        return True

    @staticmethod
    def _push_occupancy(labels, transform, detections):
        """Measure occupied area in the lower central image, in camera space."""
        scale, left, top, width, height = transform
        col0, col1 = np.rint((left + scale * width * np.array((.15, .85))) / 4).astype(int)
        row0, row1 = np.rint((top + scale * height * np.array((.56, .96))) / 4).astype(int)
        wall = labels[row0:row1, col0:col1] == WALL
        piece = np.zeros_like(wall)
        for detection in detections:
            x0, y0, x1, y1 = detection["box"]
            # Approximate rounded silhouettes, so empty box corners don't count.
            cx, cy = ((x0+x1)*.5*scale+left)/4, ((y0+y1)*.5*scale+top)/4
            rx, ry = (x1-x0)*scale/8, (y1-y0)*scale/8
            if rx <= 0 or ry <= 0:
                continue
            ix0, ix1 = max(col0, math.floor(cx-rx)), min(col1, math.ceil(cx+rx)+1)
            iy0, iy1 = max(row0, math.floor(cy-ry)), min(row1, math.ceil(cy+ry)+1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            dx = (np.arange(ix0, ix1)-cx)/rx
            dy = (np.arange(iy0, iy1)-cy)/ry
            piece[iy0-row0:iy1-row0, ix0-col0:ix1-col0] |= dy[:, None]**2 + dx**2 <= 1.
        return dict(pieces=float(piece.mean()), wall=float(wall.mean()),
                    combined=float((piece | wall).mean()))

    def _scene(self, image, team, yaw, *, wide_detection=False):
        labels, edge, raw, transform = self._predict(image)
        wall = self.wall_distance(image)
        classical_points = self.wall_points.copy()
        learned_points = self._seam_points(labels, edge, transform)
        self.wall_points = learned_points
        learned_walls = self.wall_offsets(yaw)
        self.learned_wall_offsets = learned_walls
        if not learned_walls:
            self.wall_points = classical_points
        elif wall is None:
            forward = self.wall_points[abs(self.wall_points[:,1]) < .28,0]
            if len(forward) >= 8:
                wall = float(np.quantile(forward,.2))
        walls = self.wall_offsets(yaw)
        scale,left,top,_,_ = transform
        uv = ((self.floor_uv * scale + (left,top) + .5)/4. - .5).astype(np.float32)
        ground_labels = cv2.remap(labels, uv, None, cv2.INTER_NEAREST)
        goal = (ground_labels == GOAL) & self.valid
        ground = np.isin(ground_labels, (FLOOR, GOAL))
        corridor = ((self.floor_x[None, :] >= .25) & (self.floor_x[None, :] <= .55)
                    & (abs(self.floor_y[:, None]) <= .11))
        visible = corridor & self.valid
        self.patrol_floor_clear = bool(visible.sum() >= .70 * corridor.sum()
                                       and ground[visible].mean() >= .84)
        self.home_finish_paint = self._finish_paint(image, labels, transform, team, yaw,
                                                    walls.get((0, -1)))
        # Assign a goal only when its ground-plane location agrees with a
        # visible end wall in the initial-heading axes.
        _, components, stats, _ = cv2.connectedComponentsWithStats(goal.astype(np.uint8))
        masks = {}
        opponent = "B" if team == "A" else "A"
        for sign, side in ((-1,team),(1,opponent)):
            distance = walls.get((0,sign))
            if distance is None:
                continue
            candidates = []
            for label in range(1,len(stats)):
                if stats[label,cv2.CC_STAT_AREA] < 36:
                    continue
                mask = components == label
                points = self._mask_points(mask) @ self._rotation(yaw)
                longitudinal = sign*points[:,0]
                agree = (longitudinal >= distance-END_DEPTH_M-.07) & (longitudinal <= distance+.045)
                if agree.mean() >= .72:
                    candidates.append((int(agree.sum()), label))
            if candidates:
                masks[side] = components == max(candidates)[1]
        self.own_goal_confidence = self._goal_confidence(labels, uv, masks.get(team))
        detections = self._piece_boxes(raw, transform, wide_detection)
        self.push_occupancy = self._push_occupancy(labels, transform, detections)
        self.home_wall_fills_view = (not len(learned_points)
                                     and self._wall_fills_view(image, labels, transform, self.push_occupancy))
        self.crowded_end_range = self.crowded_gap_range = None
        if self.push_occupancy["pieces"] >= .20 and self.push_occupancy["wall"] > 0.:
            self.crowded_end_range = self._crowded_end_range(labels, edge, transform, yaw, learned_points)
            if (self.crowded_end_range is None and math.cos(yaw) <= -.949
                    and self.push_occupancy["pieces"] >= .45 and self.push_occupancy["combined"] >= .75):
                self.crowded_gap_range = self._crowded_gap_range(image, labels, transform, detections)
        return masks, ground, wall, detections

    def inspect(self, image, team, *, debug=False, wide_detection=False, fill_own_goal=False,
                start_yaw=None):
        if start_yaw is not None:
            self.heading = start_yaw
        result = super().inspect(image, team, debug=debug, wide_detection=wide_detection,
                                 fill_own_goal=fill_own_goal, start_yaw=self.heading)
        disks, goals, memberships, _, _ = result
        self._confirm_memberships(memberships.get(team, ()))
        if team in memberships:
            memberships[team] = self.confirmed
        goal = goals.get(team)
        if goal is None:
            self.own_goal_confidence = None
        self.entry = (goal.forward, goal.lateral) if goal is not None else None
        self.entry_line = self.paint_lines.get("entry_line") or None
        return result

    def _confirm_memberships(self, candidates):
        delta = self.heading - self.previous_heading
        previous = [(np.cos(delta)*d.forward+np.sin(delta)*d.lateral,
                    -np.sin(delta)*d.forward+np.cos(delta)*d.lateral) for d in self.previous_inside]
        self.confirmed = tuple(d for d in candidates if any(
            np.hypot(x-d.forward,y-d.lateral) < .095 for x,y in previous))
        self.previous_inside = candidates
        self.previous_heading = self.heading
