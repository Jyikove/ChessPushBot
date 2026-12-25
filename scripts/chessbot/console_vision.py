"""Mac inference using shared detection and field segmentation."""
from functools import cache
import json
import math

import cv2
import numpy as np

from .console_flow import FIELD_MODEL, HOME_PUSH_PHASES, SIM, Graph, RobotVision
from .preview import text
from duelbot.perception.home_zone import FLOOR, GOAL, WALL
from duelbot.settings import HOME_HEADING
from .yolo import postprocess, prepare, suppress_top_fragments

# Region IDs from the shared/refined field export, in BGR display order.
COLORS = np.array([(0, 0, 0), (120, 150, 130), (78, 70, 245), (246, 140, 55),
                   (125, 112, 234), (220, 190, 104), (85, 203, 255), (170, 128, 164)], np.uint8)

PUSH_COLORS = {"red": (36, 36, 255), "blue": (255, 95, 12)}
PUSH_STATES = {phase.upper() for phase in HOME_PUSH_PHASES}


@cache
def _camera_profile():
    return json.loads((SIM.parent / "scripts/config/camera_pi.json").read_text())


def draw_push_goal(image, status):
    """Project the Pi's accepted push observation into the native camera preview."""
    color = PUSH_COLORS.get(status.get("team"))
    if (color is None or status.get("mode") != "task" or status.get("state") not in PUSH_STATES
            or status.get("paused") or status.get("ready") is False):
        return
    task = status.get("task_snapshot") or {}
    view = task.get("push_observation") or {}
    result = view.get("result") or {}
    if (task.get("recovery") or view.get("observing") or result.get("reason") != "accepted"
            or status.get("elapsed", 0.) >= view.get("next_s", math.inf)):
        return
    yaw = status.get("yaw_rad")
    if yaw is None or not math.isfinite(yaw):
        return
    profile = _camera_profile()
    delta = yaw - HOME_HEADING
    if result.get("source") == "entry":
        # Metres forward/left in the home heading frame -> current camera origin.
        x, y = result.get("forward_m"), result.get("left_m")
        if x is None or y is None:
            return
        c, s = math.cos(delta), math.sin(delta)
        ray = np.array([c*x + s*y, -s*x + c*y, 0.]) - profile["camera_base_position_m"]
    elif result.get("source") == "bearing":
        # No range or elevation was measured. Use a horizontal direction ray.
        degrees = result.get("bearing_deg")
        if degrees is None or not math.isfinite(degrees):
            return
        bearing = math.radians(degrees) - delta
        ray = np.array([math.cos(bearing), math.sin(bearing), 0.])
    else:
        return
    optical = ray @ profile["R_ground_optical"]
    if optical[2] <= 0. or not np.isfinite(optical).all():
        return
    pixels, _ = cv2.projectPoints(optical.reshape(1, 3), np.zeros(3), np.zeros(3),
                                  np.asarray(profile["K"]), np.asarray(profile["opencv_distortion"]))
    height, width = image.shape[:2]
    u = pixels[0, 0, 0]
    if 0. <= u < 640.:
        col = min(width-1, round((u + .5) * width / 640. - .5))
        cv2.line(image, (col, 0), (col, height-1), color, 2, cv2.LINE_AA)


class ConsoleVision:
    def __init__(self, models, fp16):
        self.policy = json.loads((models / "policy.json").read_text())
        self.detector_confidence = self.policy["detector_confidence"]
        self.config = json.loads((models / "benchmark_config.json").read_text())
        self.shared = Graph(models / "shared", self.config["shared_threads"], fp16)

    def field(self, coarse, central, zones, seam):
        shape = tuple(self.config["mask_size"])

        def resize(logits):
            channels = logits.reshape(-1, *logits.shape[-2:])
            return cv2.resize(np.ascontiguousarray(channels.transpose(1, 2, 0)), shape)

        base = resize(coarse)
        labels = base.argmax(axis=2).astype(np.uint8)
        region = resize(central) >= self.config["central_threshold"]
        candidate = (labels == 1) | (labels == 6)
        displaced = candidate & ~region & (labels == 6)
        if displaced.any():
            base[:, :, 6] = -np.inf
            labels[displaced] = base[displaced].argmax(axis=1)
        labels[candidate & region] = 6
        goal = (labels >= 1) & (labels <= 5)
        labels[goal] = 1 + resize(zones)[goal].argmax(axis=1)
        edge = resize(seam) >= 0
        return labels, edge

    def render(self, image):
        tensor, transform = prepare(image, tuple(self.config["detection_size"]))
        raw, coarse, seam, central, zones = self.shared.run(tensor, [0, 1, 2, 3, 5])
        boxes = postprocess(raw, transform, self.detector_confidence,
                            self.policy["detector_nms_iou"])
        fragment = self.policy.get("detector_top_fragment_filter")
        if fragment:
            boxes = suppress_top_fragments(boxes, **fragment)
        labels, edge = self.field(coarse, central, zones, seam)
        out = image.copy()
        scale, left, top, width, height = transform
        dims = (width, height)
        input_size = tuple(self.config["detection_size"])

        def unletterbox(mask):
            resized = cv2.resize(mask, input_size, interpolation=cv2.INTER_NEAREST)
            content = resized[top:top + round(height * scale), left:left + round(width * scale)]
            return cv2.resize(content, dims, interpolation=cv2.INTER_NEAREST)

        mask = unletterbox(labels)
        active = (mask >= 1) & (mask < len(COLORS))
        alpha = np.where(mask[active] == 1, .10, .25)[:, None]
        out[active] = ((1. - alpha) * image[active] + alpha * COLORS[mask[active]]).astype(np.uint8)
        contours, _ = cv2.findContours(unletterbox(edge.astype(np.uint8)),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (226, 196, 107), 1, cv2.LINE_AA)
        for detection in boxes:
            x, y, u, v = map(round, detection["box"])
            cv2.rectangle(out, (x, y), (u, v), (85, 225, 76), 2)
            label = f"{detection['confidence']:.2f}"
            text(out, label, x, max(15, y - 4), (85, 225, 76), .45)
        return out


class FlowPreview(RobotVision):
    def _predict(self, image):
        labels, seam, raw, transform = super()._predict(image)
        self.overlay_masks = labels, seam, transform
        return labels, seam, raw, transform

    def _seam_points(self, labels, edge, transform, *, occluded=False):
        points = super()._seam_points(labels, edge, transform, occluded=occluded)
        if not occluded:
            self.detected_wall_points = points
        return points

    def front_boundary_distance(self):
        """Intersect the fitted visual seam with the forward vehicle centerline."""
        distance = self._fit_front_boundary(self.detected_wall_points)
        if distance is not None:
            return distance
        labels, seam, transform = self.overlay_masks
        distance = self._fit_front_boundary(super()._seam_points(labels, seam, transform, occluded=True))
        if distance is not None:
            return distance
        # The coarse segmentation can put the wall-floor transition a few cells
        # from the boundary head, especially near the distant side of the field.
        wall = labels == WALL
        ground = (labels == FLOOR) | (labels == GOAL)
        support = (wall[:-12] | wall[3:-9]) & (ground[9:-3] | ground[12:]) & (seam[6:-6] >= 0.)
        score = np.where(support, seam[6:-6], -np.inf)
        rows = score.argmax(axis=0) + 6
        scale, left, top, _, _ = transform
        points = []
        for col in np.flatnonzero(support.any(axis=0)):
            point = self._floor_point(((col+.5)*4-.5-left)/scale, ((rows[col]+.5)*4-.5-top)/scale)
            if point is not None and .12 <= point[0] <= 3.7:
                points.append(point[:2])
        return self._fit_front_boundary(np.asarray(points).reshape(-1, 2))

    @staticmethod
    def _fit_front_boundary(points):
        if len(points) < 6:
            return None
        forward, lateral = points.T
        sample = points[::max(1, len(points) // 32)]
        first, second = np.triu_indices(len(sample), 1)
        start, end = sample[first], sample[second]
        delta = end - start
        valid = (abs(delta[:, 1]) >= .10) & (abs(delta[:, 0]) <= 2.2 * abs(delta[:, 1]))
        start, delta = start[valid], delta[valid]
        slope = delta[:, 0] / delta[:, 1]
        intercept = start[:, 0] - slope * start[:, 1]
        error = abs(forward - slope[:, None] * lateral - intercept[:, None])
        support = error <= (.018 + .022 * forward) * np.hypot(slope[:, None], 1.)
        for index in np.argsort(-support.sum(axis=1), kind="stable"):
            inlier = support[index]
            if inlier.sum() < 6:
                break
            across = lateral[inlier]
            if np.ptp(across) < .12 or across.min() > .10 or across.max() < -.10:
                continue
            _, distance = np.polyfit(across, forward[inlier], 1)
            if .12 <= distance <= 3.7:
                return float(distance)
        return None

    def render(self, image, team, yaw):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if getattr(self, "last_team", None) != team:
            self.reset()
            self.last_team = team
        self.inspect(rgb, team, debug=True, wide_detection=True, fill_own_goal=True, start_yaw=yaw)
        labels, seam, (scale, left, top, w, h) = self.overlay_masks

        def restore(mask):
            full = cv2.resize(mask, (416, 320), interpolation=cv2.INTER_NEAREST)
            return cv2.resize(full[top:top+round(h*scale), left:left+round(w*scale)],
                              (w, h), interpolation=cv2.INTER_NEAREST)

        mask = restore(labels)
        colors = np.array([(0,0,0), (120,150,130), (78,160,245), (220,190,104), (170,128,164)], np.uint8)
        blended = cv2.addWeighted(image, .82, colors[mask], .18, 0)
        out = np.where((mask != 0)[:, :, None], blended, image)
        contours, _ = cv2.findContours(restore((seam >= 0).astype(np.uint8)),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (226,196,107), 1)
        for box in self.disk_boxes.values():
            x, y, u, v = map(round, box)
            cv2.rectangle(out, (x,y), (u,v), (85,225,76), 2)
        return out



def flow_preview():
    preview = FlowPreview(_camera_profile(), FIELD_MODEL)
    preview.allow_partial_home = True
    return preview
