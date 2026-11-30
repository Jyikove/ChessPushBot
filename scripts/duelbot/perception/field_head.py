"""Train a field-segmentation head from frozen YOLO26 feature maps."""
from contextlib import ExitStack

import torch
from torch import nn
from torch.nn import functional as F

from ..modeling.field_labels import FIELD_CLASSES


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


class ContextFieldHead(FieldHead):
    """Wider field head with dilated spatial context and identical output format."""

    def __init__(self):
        nn.Module.__init__(self)
        self.detail = nn.Sequential(nn.Conv2d(128, 32, 1), nn.GroupNorm(8, 32), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(128, 32, 1), nn.GroupNorm(8, 32), nn.SiLU())
        self.fusion = nn.Sequential(
            self.separable(64, 48, 1),
            self.separable(48, 48, 2),
            self.separable(48, 48, 4),
        )
        self.logits = nn.Conv2d(48, len(FIELD_CLASSES) + 1, 1)

    @staticmethod
    def separable(channels_in, channels_out, dilation):
        return nn.Sequential(
            nn.Conv2d(channels_in, channels_in, 3, padding=dilation,
                      dilation=dilation, groups=channels_in),
            nn.Conv2d(channels_in, channels_out, 1),
            nn.GroupNorm(8, channels_out),
            nn.SiLU(),
        )
