"""Onboard disk ranks from the tracked detector and score CNN."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from shape_runtime import Detector, postprocess, prepare


class PieceValues:
    def __init__(self, *, use_detector=True, score_logits=None):
        assets = Path(__file__).resolve().parents[2] / "resources"
        model = assets / "score" / "score_cnn.onnx"
        meta = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
        if hashlib.sha256(model.read_bytes()).hexdigest() != meta["onnx_sha256"]:
            raise ValueError("Score CNN does not match its metadata")
        self.score_logits = score_logits
        self.net = cv2.dnn.readNetFromONNX(str(model))
        self.detector = Detector(assets / "detector", (416, 320), threads=1) if use_detector else None
        self.classes = meta["classes"]
        self.threshold = meta["min_score_confidence"]
        self.top = meta["view_top_fractions"][0]

    def observe(self, rgb, *, keep_unclassified=False, wide_detection=False, detections=None):
        rows, cols = rgb.shape[:2]
        if detections is None:
            raw, transform = prepare(rgb[:, :, ::-1].copy(), self.detector.wh)
            boxes_raw = self.detector.forward(raw)[0]
            detections = (postprocess(boxes_raw, transform) if wide_detection
                          else postprocess(boxes_raw, transform, conf=.30, iou=.55))
        # Train and infer on the same top section of the 416-pixel-wide view.
        view = cv2.resize(rgb, (416, 312), interpolation=cv2.INTER_LINEAR)
        crops, boxes, result = [], [], []
        for d in detections:
            x0, y0, x1, y1 = d["box"]
            if not (1 < x0 < x1 < cols - 1 and 1 < y0 < y1 < rows - 1 and
                    x1 - x0 > 20 and y1 - y0 > 9):
                if keep_unclassified:
                    result.append(((x0, y0, x1, y1), None, None))
                continue
            a, c = int(x0 * 416 / cols), int(np.ceil(x1 * 416 / cols))
            b, e = int(y0 * 312 / rows), int(np.ceil(y1 * 312 / rows))
            crop = view[b:b + max(2, round((e-b)*self.top)), a:c]
            crops.append(cv2.resize(crop, (96, 96), interpolation=cv2.INTER_LINEAR))
            boxes.append((x0, y0, x1, y1))
        if not boxes:
            return result
        pixels = np.ascontiguousarray(np.stack(crops).transpose(0, 3, 1, 2), dtype=np.float32)
        pixels = pixels * (2. / 255.) - 1.
        if self.score_logits is None:
            self.net.setInput(pixels)
            logits = self.net.forward()
        else:
            logits = self.score_logits(pixels)
        for i, (box, row) in enumerate(zip(boxes, logits, strict=True)):
            team, value, margin = self.rank(row)
            # Recheck decisions near either acceptance boundary with the reference graph.
            if self.score_logits is not None and margin < .025:
                self.net.setInput(pixels[i:i+1])
                team, value, _ = self.rank(self.net.forward()[0])
            if team is not None or keep_unclassified:
                result.append((box, team, value))
        return result

    def rank(self, logits):
        faces = np.exp(logits - logits.max())
        faces /= faces.sum()
        team = self.classes[int(faces.argmax())][0]
        probabilities = {}
        for probability, (side, _, value) in zip(faces, self.classes, strict=True):
            if team == side:
                probabilities[value] = probabilities.get(value, 0.) + float(probability)
        confidence = sum(probabilities.values())
        if confidence < .90:
            return None, None, .90 - confidence
        value = max(probabilities, key=probabilities.get)
        score_confidence = probabilities[value]
        margin = min(confidence - .90, abs(score_confidence - self.threshold))
        return team, value if score_confidence >= self.threshold else None, margin
