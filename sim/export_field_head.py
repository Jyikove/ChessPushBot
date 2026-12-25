"""Export the compact field head with the frozen YOLO detector as one FP16 NCNN graph."""
import argparse
import hashlib
import json
from pathlib import Path

import ncnn
import numpy as np
import pnnx
import torch

from duelbot.modeling.field_labels import LITE_FIELD_CLASSES
from duelbot.perception.field_head import FIELD_HEADS, FrozenYoloField

REPO = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BlendedFieldHead(torch.nn.Module):
    """Run two trained field heads on taps from the same frozen detector."""

    def __init__(self, primary, secondary, primary_layers, secondary_layers, secondary_weight):
        super().__init__()
        self.primary = primary
        self.secondary = secondary
        taps = sorted(set(primary_layers) | set(secondary_layers))
        self.uses_pooled_rgb = primary.uses_pooled_rgb or secondary.uses_pooled_rgb
        self.primary_indices = [taps.index(layer) for layer in primary_layers]
        self.secondary_indices = [taps.index(layer) for layer in secondary_layers]
        if primary.uses_pooled_rgb:
            self.primary_indices.append(len(taps))
        if secondary.uses_pooled_rgb:
            self.secondary_indices.append(len(taps))
        self.secondary_weight = secondary_weight

    def forward(self, *features):
        first = self.primary(*(features[index] for index in self.primary_indices))
        second = self.secondary(*(features[index] for index in self.secondary_indices))
        w = self.secondary_weight
        return tuple((1. - w) * a + w * b for a, b in zip(first, second))


def export(checkpoint, detector, output, secondary=None, secondary_weight=.25):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if tuple(saved["labels"]) != LITE_FIELD_CLASSES or saved["yolo_sha256"] != digest(detector):
        raise ValueError("Field checkpoint and frozen detector do not match")
    architecture = saved.get("architecture", "standard")
    model = FrozenYoloField.from_checkpoint(detector, region_classes=len(LITE_FIELD_CLASSES),
                                           architecture=architecture)
    if tuple(saved["feature_layers"]) != model.feature_layers:
        raise ValueError("Field checkpoint uses incompatible YOLO feature taps")
    model.field_head.load_state_dict(saved["state_dict"])
    blend = None
    if secondary is not None:
        other = torch.load(secondary, map_location="cpu", weights_only=True)
        if tuple(other["labels"]) != LITE_FIELD_CLASSES or other["yolo_sha256"] != saved["yolo_sha256"]:
            raise ValueError("Secondary field checkpoint does not match the frozen detector")
        other_architecture = other.get("architecture", "standard")
        other_head = FIELD_HEADS[other_architecture](len(LITE_FIELD_CLASSES))
        other_taps = tuple(sorted((*FrozenYoloField.FEATURE_LAYERS, *other_head.extra_feature_layers)))
        if tuple(other["feature_layers"]) != other_taps:
            raise ValueError("Secondary field checkpoint uses incompatible YOLO feature taps")
        other_head.load_state_dict(other["state_dict"])
        model.field_head = BlendedFieldHead(model.field_head, other_head, model.feature_layers,
                                             other_taps, secondary_weight)
        model.feature_layers = tuple(sorted(set(model.feature_layers) | set(other_taps)))
        blend = dict(secondary_sha256=digest(secondary), architecture=other_architecture,
                     secondary_weight=secondary_weight)
    model.eval()
    model.detector.fuse(verbose=False)
    model.detector.end2end = False
    head = model.detector.model[-1]
    head.export = True
    head.format = "ncnn"
    head.dynamic = False
    head.xyxy = False
    image = torch.rand((1, 3, 320, 416), generator=torch.Generator().manual_seed(4569))
    output.mkdir(parents=True, exist_ok=False)
    stem = output/"field"
    with torch.no_grad():
        reference = [value[0].numpy() for value in model(image)]
        pnnx.export(model, str(stem.with_suffix(".pt")), image, check_trace=False, fp16=True)

    graph = ncnn.Net()
    graph.opt.num_threads = 2
    graph.opt.use_vulkan_compute = False
    graph.opt.use_fp16_storage = True
    graph.opt.use_fp16_packed = True
    graph.opt.use_fp16_arithmetic = True
    param, weights = (output/f"field.ncnn.{ext}" for ext in ("param", "bin"))
    if graph.load_param(str(param)) or graph.load_model(str(weights)):
        raise RuntimeError("Could not load the exported graph")
    deltas = {}
    named_outputs = ("detections", "region_logits", "boundary_logits")
    with graph.create_extractor() as extractor:
        if extractor.input("in0", ncnn.Mat(image[0].numpy()).clone()):
            raise RuntimeError("Could not submit the exported graph input")
        for index, (name, expected) in enumerate(zip(named_outputs, reference, strict=True)):
            code, tensor = extractor.extract(f"out{index}")
            actual = np.array(tensor, np.float32, copy=True)
            if code or actual.shape != expected.shape or not np.isfinite(actual).all():
                raise RuntimeError(f"Invalid exported output {name}: {actual.shape}")
            delta = float(np.abs(actual-expected).mean())
            if delta > (1. if index == 0 else .15):
                raise RuntimeError(f"Large export deviation for {name}: {delta}")
            deltas[name] = delta
    metadata = dict(input_wh=[416, 320], labels=LITE_FIELD_CLASSES, boundary="wall_floor_seam",
                    field_head_architecture=architecture, feature_layers=list(model.feature_layers),
                    logits_wh=[52, 40], input="in0",
                    outputs={name:f"out{i}" for i,name in enumerate(named_outputs)},
                    weights_precision="fp16", detector_sha256=digest(detector),
                    field_checkpoint_sha256=digest(checkpoint),
                    exported_sha256={p.name:digest(p) for p in (param,weights)},
                    fp16_mean_absolute_difference=deltas)
    if blend is not None:
        metadata["field_head_blend"] = blend
    (output/"field.json").write_text(json.dumps(metadata, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--detector", type=Path, default=REPO/"artifacts/real-yolo26/best.pt")
    parser.add_argument("--secondary", type=Path)
    parser.add_argument("--secondary-weight", type=float, default=.25)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(REPO):
        parser.error("Write model artifacts outside the repository")
    if not 0. < args.secondary_weight < 1.:
        parser.error("--secondary-weight must be between zero and one")
    torch.set_num_threads(4)
    export(args.checkpoint, args.detector, args.output, args.secondary, args.secondary_weight)


if __name__ == "__main__":
    main()
