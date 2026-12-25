"""Camera-relative measurements for collection and goal approach."""
from pathlib import Path

import cv2
import numpy as np

from ..modeling.observations import Disk, Goal
from shape_runtime import Detector, postprocess, prepare


class Vision:
    def __init__(self, camera):
        self.intrinsics = np.asarray(camera["K"])
        self.distortion = np.asarray(camera["opencv_distortion"])
        self.optical_to_car = np.asarray(camera["R_ground_optical"])
        self.camera_origin = np.asarray(camera["camera_base_position_m"])
        self.detector = None
        self.disk_boxes = {}
        self.unprojected_boxes = []
        self.floor_x = np.arange(.20, 1.46, .015)
        self.floor_y = np.arange(-.75, .76, .015)
        x, y = np.meshgrid(self.floor_x, self.floor_y)
        xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        optical = (xyz - self.camera_origin) @ self.optical_to_car
        uv, _ = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), self.intrinsics, self.distortion)
        uv = uv.reshape(*x.shape, 2).astype(np.float32)
        self.valid = (optical[:, 2].reshape(x.shape) > .05)
        self.valid &= ((uv[..., 0] >= 1) & (uv[..., 0] < 639) & (uv[..., 1] >= 160) & (uv[..., 1] < 479))
        uv[~self.valid] = -1
        self.floor_uv = uv

    def reset(self):
        self.disk_boxes.clear()
        self.unprojected_boxes.clear()

    @staticmethod
    def motion_image(image):
        # A fixed image crop is only used to test for a change over time.
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray[155:350, 40:600], (112, 39), interpolation=cv2.INTER_AREA)

    def box_bearing(self, box):
        x0, y0, x1, y1 = box
        pixel = np.array([[[(x0 + x1) / 2, (y0 + y1) / 2]]])
        u, v = cv2.undistortPoints(pixel, self.intrinsics, self.distortion)[0, 0]
        ray = self.optical_to_car @ np.array([u, v, 1.])
        return float(np.arctan2(ray[1], ray[0]))

    def _floor_point(self, x, y, height=0.):
        pixel = np.asarray([[[x, y]]], dtype=float)
        u, v = cv2.undistortPoints(pixel, self.intrinsics, self.distortion)[0, 0]
        ray = self.optical_to_car @ np.array([u, v, 1.])
        if ray[2] < -.01:
            return self.camera_origin + (height - self.camera_origin[2]) / ray[2] * ray

    def _disks(self, image, *, debug=False, wide_detection=False, detections=None):
        # Reuse shared YOLO boxes, including an empty frame. The standalone
        # detector is needed only by simulations without a segmentation head.
        if detections is None:
            if self.detector is None:
                assets = Path(__file__).resolve().parents[2] / "resources"
                self.detector = Detector(assets / "detector", (416, 320), threads=1)
            tensor, transform = prepare(image[:, :, ::-1].copy(), self.detector.wh)
            raw = self.detector.forward(tensor)[0]
            detections = (postprocess(raw, transform) if wide_detection
                          else postprocess(raw, transform, conf=.30, iou=.55))
        disks = []
        self.disk_boxes = {}
        self.unprojected_boxes = []
        self.detection_count = 0
        if debug:
            self.projection_rejects = 0
        for detection in detections:
            box = tuple(detection["box"])
            self.detection_count += 1
            x0, _, x1, y1 = box
            pixel = ((x0 + x1) / 2, min(y1 - 1, image.shape[0]-1))
            relative = self._floor_point(*pixel)
            if relative is None or relative[0] <= 0. or (
                    not wide_detection and not .16 <= relative[0] <= 1.55):
                if wide_detection:
                    self.unprojected_boxes.append(box)
                if debug:
                    self.projection_rejects += 1
                continue
            disk = Disk(float(relative[0]), float(relative[1]), pixel, None, None)
            disks.append(disk)
            self.disk_boxes[disk] = box
        return tuple(disks)

    def _goals(self, image):
        floor = cv2.remap(image, self.floor_uv, None, cv2.INTER_LINEAR).astype(np.float32)
        red, green, blue = np.moveaxis(floor, -1, 0)
        total = np.maximum(floor.sum(axis=-1), 1.)
        chroma_r, chroma_b = (red - green) / total, (blue - green) / total
        masks = {
            "A": (chroma_r >= .041) & (np.abs(chroma_b) < .048),
            "B": (chroma_b >= .036) & (np.abs(chroma_r) < .033),
        }
        goals = {}
        for team, mask in masks.items():
            clean = ((mask & self.valid & (total > 260)).astype(np.uint8))
            clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            _, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
            candidates = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, len(stats))
                          if stats[i, cv2.CC_STAT_WIDTH] >= 6 and stats[i, cv2.CC_STAT_HEIGHT] >= 9
                          and stats[i, cv2.CC_STAT_AREA] >= 65]
            if not candidates:
                continue
            _, label = max(candidates)
            rows, cols = np.nonzero(labels == label)
            goals[team] = Goal(team, float(np.percentile(self.floor_x[cols], 12)),
                               float(np.median(self.floor_y[rows])),
                               float(np.percentile(self.floor_x[cols], 90)))
            masks[team] = labels == label
        return goals, masks

    def _occupied(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (8, 100, 40), (31, 255, 255))
        _, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, width, height, area in boxes[1:]:
            if width < 18 or area < 140:
                continue
            point = self._floor_point(x + width / 2, y + height - 2, .01)
            if point is not None and .15 < point[0] < .52 and abs(point[1]) < .22:
                return True
        return False

    def sense(self, image):
        disks = self._disks(image)
        goals, masks = self._goals(image)
        scoring = {}
        for team in goals:
            scoring[team] = tuple(disk for disk in disks if self._within_mask(disk, masks[team]))
        loose = tuple(disk for disk in disks if not any(
            self._within_mask(disk, masks[team]) for team in goals))
        return loose, goals, scoring, self._occupied(image)

    def _within_mask(self, disk, mask):
        row = int(np.argmin(abs(self.floor_y - disk.lateral)))
        col = int(np.argmin(abs(self.floor_x - disk.forward)))
        return np.count_nonzero(mask[max(0, row-2):row+3, max(0, col-2):col+3]) >= 8
