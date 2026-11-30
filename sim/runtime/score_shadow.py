"""Optional onboard score diagnostics. Simulator identities are used only for evaluation."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import mujoco
import numpy as np

from camera_alignment_adapter import warp
from piece_spec import PIECES

INPUT_WIDTH, CONTENT_HEIGHT, TOP_PAD = 416, 312, 4
ROI = (0.10, 0.50, 0.90, 0.90)
MIN_IOU = 0.50
UNKNOWN = "UNKNOWN"


def score_output(prediction, threshold):
    confidence = prediction["score_conf"]
    if not np.isfinite(confidence) or confidence < threshold:
        return UNKNOWN
    return prediction["score_pred"]


def eligible(box):
    x0, y0, x1, y1 = box
    left, top, right, bottom = ROI
    return (0 < x0 < x1 < INPUT_WIDTH and TOP_PAD < y0 < y1 < TOP_PAD + CONTENT_HEIGHT
            and left <= (x0+x1)/(2*INPUT_WIDTH) <= right
            and top <= (y1-TOP_PAD)/CONTENT_HEIGHT <= bottom)


def letterbox(image, mask=False):
    interpolation = cv2.INTER_NEAREST_EXACT if mask else cv2.INTER_LINEAR
    content = cv2.resize(image, (INPUT_WIDTH, CONTENT_HEIGHT), interpolation=interpolation)
    return cv2.copyMakeBorder(content, TOP_PAD, TOP_PAD, 0, 0, cv2.BORDER_CONSTANT,
                              value=0 if mask else (114, 114, 114))


def overlap(first, second):
    a, b, c, d = first
    w, x, y, z = second
    shared = max(0, min(c,y)-max(a,w))*max(0, min(d,z)-max(b,x))
    return shared / ((c-a)*(d-b)+(y-w)*(z-x)-shared)


def match_boxes(detections, truth):
    candidates = [(overlap(box, target), index, instance)
                  for index, box in detections.items() for instance, target in truth.items()]
    matches, used_pieces = {}, set()
    for iou, index, instance in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
        if iou < MIN_IOU:
            break
        if index not in matches and instance not in used_pieces:
            matches[index] = (instance, iou)
            used_pieces.add(instance)
    return matches


class ScoreShadow:
    def __init__(self, model_path, env, capture_dir=None):
        self.model_path = Path(model_path)
        self.meta = json.loads(self.model_path.with_suffix(".json").read_text(encoding="utf-8"))
        if hashlib.sha256(self.model_path.read_bytes()).hexdigest() != self.meta["onnx_sha256"]:
            raise ValueError("Score ONNX hash differs from its metadata")
        self.classes = self.meta["classes"]
        self.scores = self.meta["scores"]
        self.groups = self.meta["score_groups"]
        self.min_score_confidence = float(self.meta.get("min_score_confidence", 0.))
        if not 0. <= self.min_score_confidence <= 1.:
            raise ValueError("min_score_confidence must be in [0, 1]")
        self.top_fractions = tuple(self.meta.get("view_top_fractions", [self.meta.get("top_fraction", 1.)]))
        if not self.top_fractions or any(not 0. < part <= 1. for part in self.top_fractions):
            raise ValueError("Score model view fractions must be in (0, 1]")
        if self.meta["input_shape"] != [3*len(self.top_fractions),96,96]:
            raise ValueError("The score model must accept 96x96 RGB for each view")
        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))
        self.env = env
        self.geom_instance = np.zeros(env.m.ngeom+1, np.uint8)
        for i, body in enumerate(env.pieces, 1):
            self.geom_instance[np.flatnonzero(env.m.geom_bodyid == body)+1] = i
        self.frames = []
        self.rows = []
        self.overlays = {}
        self.capture_dir = capture_dir
        if capture_dir is not None:
            capture_dir.mkdir()

    def _piece_boxes(self):
        renderer = self.env.renderer
        renderer.update_scene(self.env.d, camera="onboard", scene_option=self.env.onboard_opt)
        renderer.enable_segmentation_rendering()
        try:
            seg = renderer.render()
        finally:
            renderer.disable_segmentation_rendering()
        ids = np.where(seg[...,1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[...,0]+1, 0)
        mask = letterbox(warp(self.geom_instance[ids], self.env.map, nearest=True), mask=True)
        boxes = {}
        ys,xs = np.nonzero(mask)
        instances = mask[ys,xs]
        for instance in np.unique(instances):
            selected = instances==instance
            xx, yy = xs[selected], ys[selected]
            box = (int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1))
            if eligible(box):
                boxes[int(instance)] = box
        return boxes

    def _predict(self, frame, boxes):
        if not boxes:
            return [], 0.
        start = perf_counter()
        crops = []
        for x0,y0,x1,y1 in boxes:
            crop = frame[y0:y1,x0:x1]
            views = []
            for fraction in self.top_fractions:
                top = crop[:max(2, round(len(crop)*fraction))]
                interpolation = cv2.INTER_AREA if min(top.shape[:2])>=96 else cv2.INTER_LINEAR
                views.append(cv2.resize(top, (96,96), interpolation=interpolation))
            crops.append(np.concatenate(views, axis=2) if len(views)>1 else views[0])
        # The onboard frame is already RGB, like the CNN training input.
        batch = np.ascontiguousarray(np.stack(crops).transpose(0,3,1,2),dtype=np.float32)
        self.net.setInput(batch*(2./255.)-1.)
        logits = self.net.forward()
        exp = np.exp(logits-logits.max(axis=1,keepdims=True))
        faces = exp/exp.sum(axis=1,keepdims=True)
        scores = np.column_stack([faces[:, indices].sum(axis=1) for indices in self.groups])
        result = []
        for face_prob, score_prob in zip(faces,scores,strict=True):
            team, char, _ = self.classes[int(face_prob.argmax())]
            rank = int(score_prob.argmax())
            result.append(dict(score_pred=self.scores[rank],score_conf=float(score_prob[rank]),
                               team_pred=team,char_pred=char))
        return result, (perf_counter()-start)*1000.

    def observe(self, observation, boxes):
        rgb = observation["rgb"]
        height,width = rgb.shape[:2]
        detections = {}
        for index, det in enumerate(boxes):
            a,b,c,d = det["box"]
            box = (int(np.floor(a*INPUT_WIDTH/width)), int(np.floor(b*CONTENT_HEIGHT/height))+TOP_PAD,
                   int(np.ceil(c*INPUT_WIDTH/width)), int(np.ceil(d*CONTENT_HEIGHT/height))+TOP_PAD)
            if eligible(box):
                detections[index] = box
        time_s = observation["image_time_s"]
        frame = letterbox(rgb)
        detected, inference_ms = self._predict(frame, list(detections.values()))
        outputs = [score_output(p,self.min_score_confidence) for p in detected]
        self.overlays = {}
        for i,p,value in zip(detections,detected,outputs,strict=True):
            label = UNKNOWN if value == UNKNOWN else f"{value}pt"
            self.overlays[i] = f'{label} {p["score_conf"]:.0%}'

        # Both predictions use the same RGB image. Only this evaluation path sees truth.
        truth = self._piece_boxes()
        matches = match_boxes(detections, truth)
        oracle, _ = self._predict(frame,[truth[instance] for instance,_ in matches.values()])
        oracle_by_id = dict(zip(matches, oracle, strict=True))
        self.frames.append(dict(time_s=time_s, yolo_boxes=len(boxes), eligible=len(detections),
                                score_unknown=outputs.count(UNKNOWN),
                                truth_visible_roi=len(truth), matched=len(matches), cnn_crop_batch_ms=inference_ms))
        for index, p, value in zip(detections,detected,outputs,strict=True):
            record = dict(time_s=time_s,det_index=index,yolo_conf=boxes[index]["confidence"],
                          yolo_box_416=detections[index],score_output=value,**p)
            if index in matches:
                instance,iou = matches[index]
                item = PIECES[instance-1]
                record.update(instance_id=instance, iou=iou, true_box_416=truth[instance],
                              score_true=item["points"], team_true=item["team"], char_true=item["character"],
                              oracle_score=oracle_by_id[index]["score_pred"])
                if self.capture_dir is not None:
                    a,b,c,d = detections[index]
                    image = np.ascontiguousarray(frame[b:d,a:c,::-1])
                    name = f"{len(self.frames):04d}_{index:03d}.png"
                    path = self.capture_dir/name
                    ok, encoded = cv2.imencode(".png",image)
                    if not ok:
                        raise RuntimeError(f"Could not encode {path}")
                    path.write_bytes(encoded.tobytes())
                    record["crop"] = f"{self.capture_dir.name}/{name}"
            self.rows.append(record)

    def save(self, report_dir):
        matched = [r for r in self.rows if "instance_id" in r]
        accepted = [r for r in matched if r["score_output"] != UNKNOWN]
        accepted_correct = sum(r["score_true"]==r["score_output"] for r in accepted)
        unknown = sum(r["score_output"] == UNKNOWN for r in self.rows)
        by_score, by_face = defaultdict(Counter), defaultdict(Counter)
        seen = set()
        confusions = Counter()
        for r in matched:
            score_ok = r["score_true"] == r["score_pred"]
            face_ok = (r["team_true"],r["char_true"]) == (r["team_pred"],r["char_pred"])
            face = ("红_" if r["team_true"] == "A" else "白_")+r["char_true"]
            seen.add(r["instance_id"])
            confusions[f'{r["score_true"]}->{r["score_pred"]}'] += 1
            for group, key, ok in ((by_score,r["score_true"],score_ok),(by_face,face,face_ok)):
                group[key]["observations"] += 1
                group[key]["correct"] += ok
        latency = [f["cnn_crop_batch_ms"] for f in self.frames if f["eligible"]]
        result = dict(model=self.meta, roi_normalized=ROI, match_iou=MIN_IOU,
                      camera_frames=len(self.frames), yolo_boxes=sum(f["yolo_boxes"] for f in self.frames),
                      eligible_yolo_boxes=len(self.rows), matched_detections=len(matched),
                      truth_roi_observations=sum(f["truth_visible_roi"] for f in self.frames),
                      unmatched_yolo_boxes=len(self.rows)-len(matched), unique_pieces=len(seen),
                      score_correct=sum(r["score_true"]==r["score_pred"] for r in matched),
                      score_acceptance=dict(threshold=self.min_score_confidence, unknown=unknown,
                                            matched_unknown=len(matched)-len(accepted),
                                            matched_accepted=len(accepted), matched_correct=accepted_correct,
                                            matched_coverage=len(accepted)/len(matched) if matched else None,
                                            accepted_accuracy=accepted_correct/len(accepted) if accepted else None),
                      oracle_score_correct=sum(r["score_true"]==r["oracle_score"] for r in matched),
                      face_correct=sum(c["correct"] for c in by_face.values()),
                      per_score=by_score, per_face=by_face, score_confusions=confusions,
                      score_5_as_1=confusions["5->1"], score_1_as_5=confusions["1->5"],
                      cnn_crop_batch_ms={k:float(np.percentile(latency,p)) if latency else None
                                         for k,p in (("median",50),("p95",95))})
        (report_dir/"score_shadow_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",
                                                           encoding="utf-8")
        for filename, rows in (("score_shadow_frames.csv",self.frames),("score_shadow_predictions.csv",self.rows)):
            fields = list(dict.fromkeys(field for row in rows for field in row))
            with (report_dir/filename).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f,fields)
                writer.writeheader()
                writer.writerows(rows)
