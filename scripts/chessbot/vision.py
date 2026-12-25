"""YOLO and image-relative field features for the current camera profile."""
import cv2
import numpy as np

from .box_tracking import BoxTracking
from .observations import FenceLine, Piece, Zone
from .yolo import Detector, prepare, postprocess, suppress_top_fragments

SIZE = (416, 320)


class Vision:
    def __init__(self, cfg, camera, model_dir, stress=None, seed=0, precision="fp32", threads=2):
        self.cfg, self.camera, self.stress = cfg, camera, stress
        self.team = None
        self.detector = Detector(model_dir, SIZE, threads=threads, precision=precision)
        tracking = cfg.get("detector_tracking")
        self.box_tracking = BoxTracking(**tracking) if tracking else None
        self.rng = np.random.default_rng(seed)
        self.k = np.array(camera["K"], dtype=float)
        self.dist = np.array(camera["opencv_distortion"], dtype=float)
        self.rot = np.array(camera["R_ground_optical"], dtype=float)
        self.origin = np.array(camera["camera_base_position_m"], dtype=float)
        self.rx = 640/SIZE[0]
        self.ry = 480/SIZE[1]
        self.floor_step = .015
        self.floor_x = np.arange(.23, 1.22, self.floor_step)
        self.floor_y = np.arange(-.68, .69, self.floor_step)
        x, y = np.meshgrid(self.floor_x, self.floor_y)
        uv, depth = self.project(np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]))
        uv *= SIZE
        self.floor_visible = ((depth > .03) & (uv[:, 0] >= 2.) & (uv[:, 0] < SIZE[0]-2)
                              & (uv[:, 1] >= SIZE[1]*.34) & (uv[:, 1] < SIZE[1]-2)).reshape(x.shape)
        self.floor_uv = uv.reshape(*x.shape, 2).astype(np.float32)
        self.floor_uv[~self.floor_visible] = -1
        offsets = np.arange(.09, .47, .015)
        self.fence_fits = np.array([(slope, lateral)
                                   for lateral in np.r_[-offsets[::-1], offsets]
                                   for slope in np.arange(-.18, .181, .03)])
        slopes, laterals = self.fence_fits.T[:, :, None]
        y = laterals + slopes*(self.floor_x-.42)
        self.fence_columns = np.arange(len(self.floor_x))
        self.fence_rows = np.rint(
            (y + np.sign(laterals)*np.array([-.045, -.018, .018, .045, .075])[:, None, None]
             - self.floor_y[0])/self.floor_step).astype(int)
        self.fence_visible = self.floor_visible[self.fence_rows, self.fence_columns].all(axis=0)
        # Sample the vertical panel at two heights above the candidate seam.
        wall_points = np.stack(np.broadcast_arrays(
            self.floor_x, y + np.sign(laterals)*.012, .042), axis=-1)
        uv, depth = self.project(wall_points)
        uv *= SIZE
        self.fence_face_uv = uv.reshape(*y.shape, 2).astype(np.float32)
        self.fence_visible &= ((depth > 0.) & (uv[:, 0] >= 1) & (uv[:, 0] < SIZE[0]-1)
                               & (uv[:, 1] >= 1) & (uv[:, 1] < SIZE[1]-1)).reshape(y.shape)
        wall_points[..., 2] = .19
        uv, depth = self.project(wall_points)
        uv *= SIZE
        self.fence_upper_face_uv = uv.reshape(*y.shape, 2).astype(np.float32)
        self.fence_upper_visible = ((depth > 0.) & (uv[:, 0] >= 1) & (uv[:, 0] < SIZE[0]-1)
                                    & (uv[:, 1] >= 1) & (uv[:, 1] < SIZE[1]-1)).reshape(y.shape)
        self.prev_gray = None
        self.zone_slopes = np.tan(np.radians(np.arange(-25, 26, 5)))
        self.zone_col = np.arange(len(self.floor_x))
        shifts = np.rint(self.zone_slopes[:, None]*self.floor_y/self.floor_step).astype(int)
        columns = self.zone_col[None, :, None] + shifts[:, None, :]
        self.zone_rows = np.arange(len(self.floor_y))[None, None, :]
        self.zone_columns = np.clip(columns, 0, len(self.floor_x)-1)
        self.zone_inside_grid = (columns >= 3) & (columns+9 < len(self.floor_x))
        self.zone_samples = [np.clip(self.zone_col+offset, 0, len(self.floor_x)-1)
                             for offset in (-3, -1, 1, 3, 9)]
        self.zone_visible = np.logical_and.reduce([self.floor_visible[:, c] for c in self.zone_samples])

    def fence_line(self, image):
        # A wall-floor seam separates two broad surfaces along the body X axis.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        floor = cv2.remap(gray, self.floor_uv, None, cv2.INTER_LINEAR).astype(np.int16)
        inside, inner, outer, outside, far = floor[self.fence_rows, self.fence_columns]
        jump = outer-inner
        contrast = np.abs(jump)
        face = cv2.remap(image, self.fence_face_uv, None, cv2.INTER_LINEAR)
        face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.int16)
        upper_face = cv2.remap(gray, self.fence_upper_face_uv, None, cv2.INTER_LINEAR).astype(np.int16)
        # Compare two heights on the candidate wall so floor shadows do not
        # qualify just because they form a neutral, high-contrast edge.
        neutral_face = np.ptp(face, axis=2) <= np.maximum(26, .30*face_gray)
        rail = neutral_face & self.fence_upper_visible & (np.abs(upper_face-face_gray) <= 18)
        support = (self.fence_visible & (contrast >= 26) & (np.abs(inside-inner) < 19)
                   & (np.abs(outside-outer) < 24) & (np.abs(far-outside) < 30)
                   & rail & (np.abs(face_gray-outer) <= 24))
        best, rank = None, 0.
        for polarity in (jump > 0, jump < 0):
            hits = support & polarity
            counts = hits.sum(axis=1)
            for i in np.flatnonzero(counts >= 11):
                x = self.floor_x[hits[i]]
                span = x[-1]-x[0]
                n = int(counts[i])
                if span < .18 or n*self.floor_step < .50*span:
                    continue
                median_contrast = np.median(contrast[i, hits[i]])
                if median_contrast < 32:
                    continue
                strength = n*median_contrast
                if strength > rank:
                    rank, best = strength, (i, x[0], x[-1], n, span)
        if best is None:
            return None
        i, lo, hi, n, span = best
        slope, lateral = self.fence_fits[i]
        uv, _ = self.project([(x, lateral+slope*(x-.42), 0.) for x in (lo, hi)])
        return FenceLine(float(lateral), tuple(map(tuple, uv.tolist())), n, float(span))

    def image_motion(self, gray, pieces):
        prev, prev_mask = self.prev_gray or (None, None)
        w, h = SIZE
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        mask[:int(.25*h)] = 0
        for p in pieces:
            x, y, u, v = np.rint(np.asarray(p.box)*[w,h,w,h]).astype(int)
            cv2.rectangle(mask, (x-5, y-5), (u+5, v+5), 0, -1)
        self.prev_gray = (gray, mask)
        if prev is None:
            return None
        background = mask & prev_mask
        features = cv2.goodFeaturesToTrack(prev, 60, .02, 9, mask=background)
        if features is not None and len(features) >= 5:
            matched, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, features, None,
                                                          winSize=(17, 17), maxLevel=2)
            valid = status.ravel().astype(bool) & np.isfinite(matched).all(axis=(1, 2))
            if np.count_nonzero(valid) >= 5:
                return float(np.median(np.linalg.norm((matched-features)[valid, 0], axis=1)))
        # A clipped view at a wall may contain edges and too few corners for LK.
        edges = cv2.Canny(prev, 35, 80).astype(bool) & (background != 0)
        if np.count_nonzero(edges) < 60:
            return None
        return float(np.percentile(cv2.absdiff(gray, prev)[edges], 75)/8.)

    def project(self, body):
        optical = (np.asarray(body).reshape(-1, 3)-self.origin)@self.rot
        uv = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), self.k, self.dist)[0].reshape(-1, 2)
        return uv / [640, 480], optical[:, 2]

    def body_rays(self, uv):
        points = cv2.undistortPointsIter(
            np.asarray(uv, dtype=float).reshape(-1, 1, 2), self.k, self.dist, None, None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-9))
        return np.column_stack([points.reshape(-1, 2), np.ones(len(points))]) @ self.rot.T

    def pieces_from_detections(self, detections):
        if not detections:
            return ()
        boxes = np.asarray([d["box"] for d in detections])
        rays = self.body_rays(np.column_stack([(boxes[:, 0]+boxes[:, 2])/2, boxes[:, 3]]))
        valid = rays[:, 2] < -.012
        ranges = [None]*len(boxes)
        positions = [None]*len(boxes)
        for idx in np.flatnonzero(valid):
            ray = rays[idx]
            ground = self.origin-ray*(self.origin[2]/ray[2])
            if ground[0] > 0 and np.isfinite(ground).all():
                ranges[idx] = float(np.linalg.norm(ground[:2]))
                positions[idx] = tuple(ground[:2].tolist())
        normalized = boxes / [640, 480, 640, 480]
        return tuple(Piece(tuple(box), d["confidence"], distance, position)
                     for box, d, distance, position in
                     zip(normalized, detections, ranges, positions, strict=True))

    def reset_history(self):
        self.prev_gray = None
        tracking = self.cfg.get("detector_tracking")
        self.box_tracking = BoxTracking(**tracking) if tracking else None

    def score_zone(self, image):
        """Fit the visible front edge of a scoring zone."""
        sampled = cv2.remap(image, self.floor_uv, None, cv2.INTER_LINEAR).astype(np.float32)
        blue, green, red = np.moveaxis(sampled, -1, 0)
        total = sampled.sum(axis=-1)
        chroma = np.stack((red-green, blue-green), axis=-1)/np.maximum(total[..., None], 1.)
        near, before, after, far, inside = (chroma[:, c] for c in self.zone_samples)
        dr, db = np.moveaxis(far-near, -1, 0)
        inner_r, inner_b = np.moveaxis(inside-near, -1, 0)
        er, eb = np.moveaxis(after-before, -1, 0)
        valid_edge = self.zone_visible & np.logical_and.reduce([total[:, c] >= 185 for c in self.zone_samples])
        # The far patch must continue beyond its first sample. This rejects
        # narrow painted outlines and short color changes on individual pieces.
        valid_edge &= (np.max(np.abs(inside-far), axis=-1) <= .028)
        goal_a = (np.minimum(dr, inner_r) >= .043) & (np.abs(db) <= .041)
        goal_b = (np.minimum(db, inner_b) >= .032) & (np.abs(dr) <= .033)
        if self.team == "red":
            goal_b[:] = False
        elif self.team == "blue":
            goal_a[:] = False
        goal_mask = valid_edge & ((goal_a & (er > .008)) | (goal_b & (eb > .007)))
        goal_strength = np.where(goal_a, er, eb)
        goal = self.zone_edge(goal_mask, goal_strength, min_span=.12, max_span=.72)
        if goal is None:
            return None
        slope, intercept, right, left, count = goal
        margin = min(self.cfg["entry_half_width_m"], .47*(left-right))
        y = float(np.clip(0., right+margin, left-margin))
        x, point, line = self.zone_pixels(slope, intercept, y, right, left)
        return Zone(point, y, x, left, right, count, line)

    def zone_edge(self, mask, strength, *, min_span, max_span):
        mask = mask[self.zone_rows, self.zone_columns] & self.zone_inside_grid
        strength = strength[self.zone_rows, self.zone_columns]
        counts = mask.sum(axis=-1)
        score = np.where(mask, np.clip(strength, 0., .10), 0.).sum(axis=-1)
        score[counts*self.floor_step < min_span] = 0.
        candidates = np.argsort(score.ravel())[-12:][::-1]
        best, best_rank = None, 0.
        for candidate in candidates:
            si, xi = np.unravel_index(candidate, score.shape)
            if score[si, xi] <= 0.:
                break
            hits = np.flatnonzero(mask[si, xi])
            for segment in np.split(hits, np.flatnonzero(np.diff(hits)>4)+1):
                span = self.floor_y[segment[-1]]-self.floor_y[segment[0]]
                if not min_span <= span <= max_span or len(segment)*self.floor_step < .62*span:
                    continue
                rank = np.clip(strength[si, xi, segment], 0., .10).sum()
                if rank > best_rank:
                    best_rank = rank
                    best = (float(self.zone_slopes[si]), float(self.floor_x[self.zone_col[xi]]),
                            float(self.floor_y[segment[0]]), float(self.floor_y[segment[-1]]),
                            len(segment))
        return best

    def zone_pixels(self, slope, intercept, y, right, left):
        x = float(intercept+slope*y)
        uv, _ = self.project([(x,y,0.), (intercept+slope*left,left,0.),
                              (intercept+slope*right,right,0.)])
        return x, tuple(uv[0].tolist()), tuple(map(tuple, uv[1:].tolist()))

    def sense(self, bgr, *, timestamp=None):
        # This profile uses 640x480 pixels before detector resize and letterbox.
        if bgr.shape != (480, 640, 3) or bgr.dtype != np.uint8:
            raise ValueError("vision requires a 640x480 BGR uint8 camera frame")
        if self.stress:
            bgr = np.clip(bgr.astype(np.float32) + self.rng.normal(
                0, self.stress["camera_pixel_noise_std"], bgr.shape), 0, 255).astype(np.uint8)
        inp, transform = prepare(bgr, SIZE)
        raw, _ = self.detector.forward(inp)
        detections = postprocess(raw, transform, self.cfg["detector_confidence"], self.cfg["detector_nms_iou"])
        fragment_filter = self.cfg.get("detector_top_fragment_filter")
        if fragment_filter:
            detections = suppress_top_fragments(detections, **fragment_filter)
        pieces = self.pieces_from_detections(detections)
        if self.box_tracking is not None:
            pieces = self.box_tracking.update(pieces, timestamp)
        display = cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA)
        zone = self.score_zone(display)
        gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
        fence = self.fence_line(display)
        motion = self.image_motion(gray, pieces)
        return pieces, zone, fence, motion, display
