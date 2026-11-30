"""Shared FP16 segmentation for the two home-zone decisions."""
from pathlib import Path

import cv2
import ncnn
import numpy as np

from shape_runtime import prepare
from .orbit_vision import OrbitVision
from .zone_quads import ZoneQuads

SIZE = (104, 80)
GOAL_LABEL = {"A": 2, "B": 3}
START_LABEL = {"A": 4, "B": 5}


class HomeZoneVision(OrbitVision):
    def __init__(self, camera, model):
        super().__init__(camera)
        stem = str(Path(model).resolve())
        self.graph = ncnn.Net()
        options = self.graph.opt
        options.num_threads = 2
        options.use_vulkan_compute = False
        options.use_fp16_storage = True
        options.use_fp16_arithmetic = True
        options.use_fp16_packed = True
        if (self.graph.load_param(stem + ".ncnn.param") != 0
                or self.graph.load_model(stem + ".ncnn.bin") != 0):
            raise ValueError(f"Could not load shared vision graph {stem}")
        self.quads = ZoneQuads(self.floor_x, self.floor_y, self.valid)
        self.heading = 0.
        self.reset()

    def reset(self):
        super().reset()
        self.confirmed = ()
        self.previous_inside = ()
        self.previous_heading = self.heading
        self.entry = None
        self.entry_line = None

    def _predict(self, image):
        data, transform = prepare(image[:, :, ::-1], (416, 320))
        with self.graph.create_extractor() as extractor:
            if extractor.input("in0", data) != 0:
                raise RuntimeError("Could not submit field image")
            outputs = []
            for name in ("out1", "out5"):
                code, result = extractor.extract(name)
                if code != 0:
                    raise RuntimeError(f"Failed to extract field model output {name}")
                outputs.append(np.array(result, np.float32, copy=True).transpose(1, 2, 0))
        coarse, zones = outputs
        labels = cv2.resize(coarse, SIZE).argmax(axis=2).astype(np.uint8)
        eligible = (labels >= 1) & (labels <= 5)
        labels[eligible] = 1 + zones[eligible].argmax(axis=1)
        return labels, transform

    def _entrance(self, visible, approach_ground):
        # Grid columns increase in forward distance. The open entry should
        # span the known goal width in lateral direction, near perpendicular
        # to the home heading, and have visible non-goal ground in front.
        row, column = np.where(visible & ~np.roll(visible, 1, axis=1))
        supported = (column > 2) & (column < visible.shape[1] - 3)
        row, column = row[supported], column[supported]
        supported = approach_ground[row, column - 2] & visible[row, column + 2]
        row, column = row[supported], column[supported]
        if len(row) < 26:
            return None, None
        x, y = self.floor_x[column], self.floor_y[row]
        main = abs(x - np.median(x)) < .095
        x, y = x[main], y[main]
        if len(x) < 26:
            return None, None
        ymin, ymax = np.quantile(y, [.04, .96])
        if not .44 <= ymax - ymin <= .64:
            return None, None
        slope, offset = np.polyfit(y, x, 1)
        if abs(slope) > .40 or np.quantile(abs(x - (slope*y+offset)), .8) > .034:
            return None, None
        low, high = np.argmin(y), np.argmax(y)
        image_line = self.floor_uv[row[main][[low, high]], column[main][[low, high]]]
        center = float((ymin+ymax)/2)
        return (float(slope*center+offset), center), image_line.astype(int).tolist()

    def _update_memberships(self, disks, visible, team):
        detected = []
        if cv2.countNonZero(visible) >= 55:
            hull = cv2.convexHull(cv2.findNonZero(visible))
            interior = np.zeros_like(visible)
            cv2.fillConvexPoly(interior, hull, 1)
            interior = cv2.erode(interior, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            for disk in disks:
                if disk.team != team:
                    continue
                # YOLO bottom center is approximately the near edge of a disk.
                radial = np.array((disk.forward, disk.lateral))
                center = radial * (1 + .0335 / np.linalg.norm(radial))
                row = int(np.argmin(abs(self.floor_y - center[1])))
                col = int(np.argmin(abs(self.floor_x - center[0])))
                if not (abs(self.floor_y[row]-center[1]) < .018
                        and abs(self.floor_x[col]-center[0]) < .018):
                    continue
                if interior[row, col] and self.valid[row, col]:
                    detected.append(disk)
        delta = self.heading - self.previous_heading
        c, s = np.cos(delta), np.sin(delta)
        previous = [(c*d.forward+s*d.lateral, -s*d.forward+c*d.lateral)
                    for d in self.previous_inside]
        possible = []
        for i, d in enumerate(detected):
            for j, (x, y) in enumerate(previous):
                distance = np.hypot(x-d.forward, y-d.lateral)
                if distance < .095:
                    possible.append((distance, i, j))
        used, confirmed = set(), {}
        for _, i, j in sorted(possible):
            if i not in confirmed and j not in used:
                confirmed[i] = detected[i]
                used.add(j)
        self.confirmed = tuple(confirmed.values())
        self.previous_inside = tuple(detected)
        self.previous_heading = self.heading

    def inspect(self, image, team, *, debug=False, wide_detection=False, fill_own_goal=False,
                start_yaw=None):
        baseline = super().inspect(image, team, debug=debug, wide_detection=wide_detection,
                                   fill_own_goal=fill_own_goal, start_yaw=start_yaw)
        labels, (scale, left, top, _, _) = self._predict(image)
        uv = (self.floor_uv * scale + (left, top)).astype(np.float32) / 4.
        projection = cv2.remap(labels, uv, None, cv2.INTER_NEAREST)
        self.home_strip_ahead = self._start_strip_ahead(projection == START_LABEL[team])
        rival = "B" if team == "A" else "A"
        if conflict := self.conflicting_region(baseline[1].get(team), {
            "start_strip": projection == START_LABEL[team],
            "opponent_score_zone": projection == GOAL_LABEL[rival],
        }, "segmentation"):
            self.goal_contradiction = conflict
        visible = ((projection == GOAL_LABEL[team]) & self.valid).astype(np.uint8)
        _, components, stats, _ = cv2.connectedComponentsWithStats(visible)
        if len(stats) > 1:
            visible = (components == 1+int(stats[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
        # A clipped display quadrilateral cannot replace the segmentation
        # used for excluding pieces. Keep the original mask for membership.
        self._update_memberships(baseline[0], visible, team)
        approach_ground = self.valid & np.isin(projection, (1, START_LABEL[team]))
        self.entry, self.entry_line = self._entrance(visible.astype(bool), approach_ground)
        if debug:
            opposite = "B" if team == "A" else "A"
            own = self.quads.fit(projection, GOAL_LABEL[team], START_LABEL[team], self.heading, True)
            away = self.quads.fit(projection, GOAL_LABEL[opposite], START_LABEL[opposite], self.heading, False)
            goal = own.goal if own is not None else None
            self.paint_lines = {"goal": [], "start": [], "away_goal": []}
            if own is not None:
                if goal is not None:
                    self.paint_lines["goal"] = self.quads.project_edges(goal, self)
                self.paint_lines["start"] = [edge for strip in own.strips
                                             for edge in self.quads.project_edges(strip, self)]
                if not own.strips and own.front_line is not None:
                    self.paint_lines["start"] = self.quads.project_edges(own.front_line, self, closed=False)
            if away is not None and away.goal is not None:
                self.paint_lines["away_goal"] = self.quads.project_edges(away.goal, self)
            self.paint_lines["goal_quad"] = None if goal is None else goal.tolist()
            if own is not None and own.entry is not None:
                candidate = own.entry.mean(axis=0)
                self.paint_lines["quad_entry_candidate_m"] = candidate.tolist()
                # Keep the control point from the independently observed
                # entrance. Its display line can snap to a confirmed quad edge.
                if self.entry is not None and np.linalg.norm(candidate-self.entry)<=.04:
                    edges = self.quads.project_edges(own.entry, self, closed=False)
                    if edges:
                        self.entry_line = [edges[0][0], edges[-1][-1]]
            if self.entry_line is not None:
                self.paint_lines["entry_line"] = self.entry_line
                self.paint_lines["entry_body_m"] = self.entry
        return baseline
