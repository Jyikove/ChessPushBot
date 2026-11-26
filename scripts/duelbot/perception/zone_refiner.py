"""Fine-scale scoring and starting-strip segmentation over frozen features."""
import torch
from torch import nn
from torch.nn import functional as F

from ..modeling.field_labels import FIELD_CLASSES
from .central_refiner import FrozenFieldWithRefiner
from .field_head import ContextFieldHead

ZONE_CLASSES = tuple(FIELD_CLASSES.index(name) for name in
                     ("floor", "red_goal", "blue_goal", "red_start", "blue_start"))


class ZoneRefiner(nn.Module):
    """Distinguish the two goals and starting strips at stride four."""

    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(nn.Conv2d(64, 32, 1), nn.GroupNorm(8, 32), nn.SiLU())
        self.prior = nn.Sequential(nn.Conv2d(len(FIELD_CLASSES), 16, 1), nn.SiLU())
        self.fusion = nn.Sequential(
            ContextFieldHead.separable(51, 48, 1),
            ContextFieldHead.separable(48, 48, 2),
            ContextFieldHead.separable(48, 48, 4),
        )
        self.logits = nn.Conv2d(48, len(ZONE_CLASSES), 1)
        nn.init.normal_(self.logits.weight, std=.01)
        nn.init.zeros_(self.logits.bias)

    def forward(self, detail, coarse, color):
        size = detail.shape[-2:]
        context = F.interpolate(self.prior(coarse), size, mode="bilinear", align_corners=False)
        residual = self.logits(self.fusion(torch.cat((self.detail(detail), context, color), dim=1)))
        baseline = F.interpolate(coarse[:, ZONE_CLASSES], size, mode="bilinear", align_corners=False)
        baseline = (baseline - baseline.amax(dim=1, keepdim=True)).clamp_min(-5.)
        return baseline + residual


class FrozenFieldWithZones(FrozenFieldWithRefiner):
    def __init__(self, detector):
        super().__init__(detector)
        self.central_refiner.requires_grad_(False).eval()
        self.zone_refiner = ZoneRefiner()

    def train(self, mode=True):
        super().train(mode)
        self.central_refiner.eval()
        return self

    def forward(self, image):
        detections, coarse, seam, detail, color = self.shared_features(image)
        with torch.no_grad():
            central, contour = self.central_refiner(detail, coarse, color)
        zones = self.zone_refiner(detail, coarse, color)
        return detections, coarse, seam, central, contour, zones


def zone_mask(baseline, zone_logits):
    """Update zone and floor pixels while preserving wall and central labels."""
    shape = baseline.shape[-2:]
    local_logits = F.interpolate(zone_logits, shape, mode="bilinear", align_corners=False)
    choices = torch.as_tensor(ZONE_CLASSES, device=local_logits.device)
    refined = choices[local_logits.argmax(dim=1)]
    allowed = (baseline[..., None] == choices).any(dim=-1)
    return torch.where(allowed, refined, baseline)
