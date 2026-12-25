"""Follow one visually associated disk while the operator holds an orbit key."""
import math
import cv2

from .console_flow import RobotVision  # Initializes the simulation module paths.
from duelbot.perception.target_track import TargetImage, same_outline
from duelbot.modeling.observations import Disk
from duelbot.planning.orbit import OrbitPID, orbit_command


class LiveOrbit:
    def __init__(self):
        self.target = None
        self.detector_anchor = None
        self.pid = None
        self.relocks = 0
        self.last_key = ""
        self.last_yaw = 0.
        self.last_velocity = (0., 0., 0.)

    def _recover(self, gray, boxes, yaw, stamp):
        # Predict in the calibrated ground plane. Camera yaw moves a nearby
        # disk many pixels even when its range changes very little.
        dt = stamp - self.target.stamp
        angle = yaw - self.last_yaw
        forward, left, _ = self.last_velocity
        travel = min(dt, .18)
        x = self.target.disk.forward - travel * forward
        y = self.target.disk.lateral - travel * left
        expected_x = math.cos(angle)*x + math.sin(angle)*y
        expected_y = math.cos(angle)*y - math.sin(angle)*x
        gate = min(.35, .09 + .60*dt)
        ref = self.target
        ranked = []
        for disk, box in boxes.items():
            distance = math.hypot(disk.forward-expected_x, disk.lateral-expected_y)
            area_ratio = ((box[2]-box[0])*(box[3]-box[1]) /
                          max(1., (ref.box[2]-ref.box[0])*(ref.box[3]-ref.box[1])))
            if not .20 <= area_ratio <= 5.:
                continue
            face = TargetImage.capture(disk, stamp, gray, box).face
            similarity = float((ref.face*face).sum()) if face is not None and ref.face is not None else 0.
            score = .80*similarity + .20*max(0., 1.-distance/gate)
            ranked.append((score, similarity, disk, box))
        ranked.sort(key=lambda row: row[0], reverse=True)
        if ranked:
            best, similarity, disk, box = ranked[0]
            if similarity >= .48 and best >= .57 and all(
                    best-other[0] >= .08 or same_outline(box, other[3]) for other in ranked[1:]):
                return disk
        return None

    @staticmethod
    def _patch_box(target, gray):
        # A partial disk at the frame edge can gain or lose a large fraction of
        # its box while the lettering inside it still translates coherently.
        x, y, u, v = target.box
        w, h = u-x, v-y
        a, b, c, d = (round(x+.10*w), round(y+.12*h), round(u-.10*w), round(y+.72*h))
        patch = target.gray[b:d, a:c]
        if min(patch.shape) < 8 or patch.std() < 12:
            return None
        rows, cols = gray.shape
        l, r, t, bottom = 0, cols, 0, rows
        region = gray[t:bottom, l:r]
        if region.shape[0] < patch.shape[0] or region.shape[1] < patch.shape[1]:
            return None
        scores = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (px, py) = cv2.minMaxLoc(scores)
        if peak < .62:
            return None
        rx, ry = max(3, int(.25*w)), max(3, int(.25*h))
        scores[max(0,py-ry):py+ry+1, max(0,px-rx):px+rx+1] = -1.
        if scores.max() > peak-.06:
            return None
        dx, dy = l+px-a, t+py-b
        return x+dx, y+dy, u+dx, v+dy

    def _patch_match(self, predicted, boxes):
        x, y, u, v = predicted
        w, h = u-x, v-y
        cx, cy = (x+u)/2, y+.42*h
        matches = []
        for disk, box in boxes.items():
            left, top, right, base = box
            if not left <= cx <= right or not top <= cy <= base:
                continue
            edge_error = abs(base-v)/h
            if edge_error > .28 or not .45*h <= base-top <= 1.8*h:
                continue
            center_error = abs((left+right-x-u)/2)/w
            # When a disk grows into view from an edge its exposed rim
            # remains trackable even as the detector recenters the whole box.
            if self.detector_anchor.box[0] <= 2 and left <= x:
                center_error = min(center_error, abs(right-u)/w)
            if center_error <= .50:
                matches.append((edge_error + .5*center_error, disk, box))
        matches.sort(key=lambda entry: entry[0])
        if matches:
            best, disk, box = matches[0]
            if all(other-best >= .12 or same_outline(box, other_box)
                   for other, _, other_box in matches[1:]):
                return disk
        return None

    @staticmethod
    def _ground_boxes(vision, detections, height):
        boxes = {}
        for detection in detections:
            box = detection["box"]
            pixel = ((box[0]+box[2])/2, min(box[3]-1, height-1))
            point = vision._floor_point(*pixel)
            if point is not None and point[0] > 0:
                boxes[Disk(float(point[0]), float(point[1]), pixel, None, None)] = box
        return boxes

    def observe(self, vision: RobotVision, image, team, yaw):
        rgb = vision.prepare_frame(image.bgr)
        # Orbit needs ground positions, not per-piece score inference. Reuse the
        # detector tensor and allow weak candidates once identity is established.
        _, _, raw, transform = vision._predict(rgb)
        detections = vision._piece_boxes(raw, transform, True,
                                        confidence=.01 if self.target is not None else None)
        boxes = self._ground_boxes(vision, detections, rgb.shape[0])
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        source = "detector"
        if self.target is None:
            disk = min(boxes, key=lambda d: math.hypot(d.forward, d.lateral), default=None)
        else:
            delta = math.remainder(yaw-self.last_yaw, 2*math.pi)
            shift = vision.intrinsics[0,0] * math.tan(max(-.4, min(.4, delta)))
            disk = (self.target.match(gray, boxes.items(), pixel_shift=shift) if boxes else None)
            if disk is None:
                predicted = self._patch_box(self.target, gray)
                if predicted is not None:
                    disk = self._patch_match(predicted, boxes)
                if disk is None and boxes:
                    disk = self._recover(gray, boxes, yaw, image.time)
                if disk is None:
                    # Anchor template-only tracking to an actual detection. This
                    # prevents successive small texture errors accumulating.
                    anchor = self.detector_anchor
                    box = predicted if self.target is anchor else self._patch_box(anchor, gray)
                    if box is None and image.time-self.target.stamp <= .25:
                        flow = self.target._predict_box(gray)
                        if flow is not None and anchor.face is not None:
                            face = TargetImage.capture(anchor.disk, image.time, gray, flow).face
                            if face is not None and float((face*anchor.face).sum()) >= .50:
                                box = flow
                    if box is not None:
                        rows, cols = gray.shape
                        left, top, right, bottom = box
                        pixel = ((left+right)/2, bottom-1)
                        if 0 <= pixel[0] < cols and 0 <= pixel[1] < rows:
                            point = vision._floor_point(*pixel)
                            if point is not None and point[0] > 0:
                                disk = Disk(float(point[0]), float(point[1]), pixel, None, None)
                                boxes[disk] = (max(0,left),max(0,top),min(cols,right),min(rows,bottom))
                                source = "texture"
        if disk is None and self.target is not None:
            # Reuse the exact acquisition threshold and fragment filter used by
            # the lock button, including when weak tracking candidates exist.
            candidates = vision._piece_boxes(raw, transform, True)
            boxes = self._ground_boxes(vision, candidates, rgb.shape[0])
            disk = min(boxes, key=lambda d: math.hypot(d.forward, d.lateral), default=None)
            if disk is not None:
                self.relocks += 1
                self.pid = None
                self.last_velocity = (0., 0., 0.)
        if disk is None:
            return {"searching": True, "relocks": self.relocks}
        self.last_yaw = yaw
        self.target = TargetImage.capture(disk, image.time, gray, boxes[disk])
        if source == "detector":
            self.detector_anchor = self.target
        return dict(source=source, relocks=self.relocks, distance=math.hypot(disk.forward, disk.lateral),
                    bearing=math.degrees(math.atan2(disk.lateral, disk.forward)),
                    box=list(map(float, self.target.box)))

    def velocity(self, key, settings, yaw, now):
        if not key or key != self.last_key or self.pid is None or self.pid.settings != settings:
            self.pid = OrbitPID(settings)
        self.last_key = key
        if key not in ("a", "d") or self.target is None:
            self.last_velocity = (0., 0., 0.)
            return self.last_velocity
        disk = self.target.disk
        bearing = math.atan2(disk.lateral, disk.forward)
        # Facing the disk, rightward translation traces a counterclockwise arc.
        heading = yaw + bearing + (math.pi / 2 if key == "a" else -math.pi / 2)
        command, _ = orbit_command(disk, yaw, heading, reference_radius=settings["orbit_radius"],
                                   tangent_limit=settings["orbit_tangent"], turn_limit=settings["orbit_turn"],
                                   pid=self.pid, now=now)
        self.last_velocity = command
        return command
