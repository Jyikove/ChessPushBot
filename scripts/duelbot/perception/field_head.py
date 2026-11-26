"""Train a field-segmentation head from frozen YOLO26 feature maps."""
from contextlib import ExitStack

import torch
from torch import nn
from torch.nn import functional as F

# Region indices are used by the training masks and the output logits.
FIELD_CLASSES = (
    "background", "floor", "red_goal", "blue_goal", "red_start",
    "blue_start", "central_placement", "wall",
)


class FieldHead(nn.Module):
    """Fuse stride-8 and stride-16 maps and predict regions and the wall/floor seam."""

    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(nn.Conv2d(128, 16, kernel_size=1), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(128, 16, kernel_size=1), nn.SiLU())
        self.fusion = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32),
            nn.Conv2d(32, 24, kernel_size=1),
            nn.SiLU(),
        )
        self.logits = nn.Conv2d(24, len(FIELD_CLASSES) + 1, kernel_size=1)

    def forward(self, stride8, stride16):
        detail = self.detail(stride8)
        context = F.interpolate(self.context(stride16), size=detail.shape[-2:],
                                mode="bilinear", align_corners=False)
        logits = self.logits(self.fusion(torch.cat((detail, context), dim=1)))
        return logits[:, :-1], logits[:, -1:]


class FrozenYoloField(nn.Module):
    """Return the native YOLO output, region logits and independent seam logits."""

    FEATURE_LAYERS = (4, 6)

    def __init__(self, detector):
        super().__init__()
        self.detector = detector.requires_grad_(False).eval()
        self.field_head = FieldHead()

    @classmethod
    def from_checkpoint(cls, path):
        from ultralytics import YOLO

        return cls(YOLO(str(path)).model)

    def train(self, mode=True):
        super().train(mode)
        # Keep the frozen detector's BatchNorm running statistics intact.
        self.detector.eval()
        return self

    def forward(self, image):
        features = []

        def capture(_, _inputs, output):
            features.append(output)

        with ExitStack() as hooks:
            for index in self.FEATURE_LAYERS:
                handle = self.detector.model[index].register_forward_hook(capture)
                hooks.callback(handle.remove)
            with torch.no_grad():
                detections = self.detector(image)

        regions, seam = self.field_head(*features)
        return detections, regions, seam
