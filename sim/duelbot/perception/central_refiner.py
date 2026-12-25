"""Refine only the central field class using shallower frozen YOLO features."""
from contextlib import ExitStack

import torch
from torch import nn
from torch.nn import functional as F

from ..modeling.field_labels import FIELD_CLASSES
from .field_head import ContextFieldHead, FrozenYoloField

CENTRAL = FIELD_CLASSES.index("central_placement")
FLOOR = FIELD_CLASSES.index("floor")


class CentralRefiner(nn.Module):
    """Predict a correction and a separate contour logit at stride 4."""

    FEATURE_LAYER = 2

    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(nn.Conv2d(64, 24, 1), nn.GroupNorm(6, 24), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(len(FIELD_CLASSES), 8, 1), nn.SiLU())
        self.fusion = nn.Sequential(
            ContextFieldHead.separable(35, 40, 1),
            ContextFieldHead.separable(40, 40, 2),
            ContextFieldHead.separable(40, 32, 4),
        )
        self.logits = nn.Conv2d(32, 2, 1)
        nn.init.normal_(self.logits.weight, std=.01)
        nn.init.zeros_(self.logits.bias)

    def forward(self, detail, coarse, color):
        shape = detail.shape[-2:]
        context = F.interpolate(self.context(coarse), shape, mode="bilinear", align_corners=False)
        region, contour = self.logits(self.fusion(torch.cat((self.detail(detail), context, color), 1))).unbind(1)
        base = F.interpolate(coarse, shape, mode="bilinear", align_corners=False)
        other = torch.cat((base[:, :CENTRAL], base[:, CENTRAL+1:]), 1)
        margin = base[:, CENTRAL] - other.amax(dim=1)
        return margin.clamp(-4., 4.) + region, contour


class FrozenFieldWithRefiner(FrozenYoloField):
    """Use the existing detector and field head, adding the central outputs."""

    def __init__(self, detector):
        super().__init__(detector)
        self.field_head = ContextFieldHead().requires_grad_(False).eval()
        self.central_refiner = CentralRefiner()

    def train(self, mode=True):
        super().train(mode)
        self.field_head.eval()
        return self

    def shared_features(self, image):
        features = []

        def capture(_, _inputs, output):
            features.append(output)

        with ExitStack() as hooks:
            for index in (self.central_refiner.FEATURE_LAYER, *self.FEATURE_LAYERS):
                handle = self.detector.model[index].register_forward_hook(capture)
                hooks.callback(handle.remove)
            with torch.no_grad():
                detections = self.detector(image)
                coarse, seam = self.field_head(*features[1:])
        return detections, coarse, seam, features[0], F.avg_pool2d(image, 4)

    def forward(self, image):
        detections, coarse, seam, detail, color = self.shared_features(image)
        logits, contour = self.central_refiner(detail, coarse, color)
        return detections, coarse, seam, logits, contour


def central_mask(coarse, central_logits, threshold, shape):
    """Reassign central and ordinary ground, protecting the other region labels."""
    base = F.interpolate(coarse, shape, mode="bilinear", align_corners=False)
    baseline = base.argmax(1)
    other = torch.cat((base[:, :CENTRAL], base[:, CENTRAL+1:]), 1).argmax(1)
    other = other + (other >= CENTRAL).long()
    refined = F.interpolate(central_logits[:, None], shape, mode="bilinear", align_corners=False)[:, 0]
    eligible = (baseline == CENTRAL) | (baseline == FLOOR)
    selected = torch.where(refined >= threshold, CENTRAL, other)
    return torch.where(eligible, selected, baseline)
