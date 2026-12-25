"""Train a field-segmentation head from frozen YOLO26 feature maps."""
from contextlib import ExitStack

import torch
from torch import nn
from torch.nn import functional as F

from ..modeling.field_labels import FIELD_CLASSES


class FieldHead(nn.Module):
    """Fuse stride-8 and stride-16 maps and predict regions and the wall/floor seam."""

    uses_pooled_rgb = False
    extra_feature_layers = ()
    uses_paint_targets = False

    def __init__(self, region_classes=len(FIELD_CLASSES)):
        super().__init__()
        self.detail = nn.Sequential(nn.Conv2d(128, 16, kernel_size=1), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(128, 16, kernel_size=1), nn.SiLU())
        self.fusion = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32),
            nn.Conv2d(32, 24, kernel_size=1),
            nn.SiLU(),
        )
        self.logits = nn.Conv2d(24, region_classes + 1, kernel_size=1)

    def forward(self, stride8, stride16):
        detail = self.detail(stride8)
        context = F.interpolate(self.context(stride16), size=detail.shape[-2:],
                                mode="bilinear", align_corners=False)
        logits = self.logits(self.fusion(torch.cat((detail, context), dim=1)))
        return logits[:, :-1], logits[:, -1:]


class NarrowFieldHead(FieldHead):
    """Lower-width projections with wider context from the same YOLO features."""

    def __init__(self, region_classes=len(FIELD_CLASSES)):
        nn.Module.__init__(self)
        self.detail = nn.Sequential(nn.Conv2d(128, 8, 1), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(128, 8, 1), nn.SiLU())
        self.fusion = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1, groups=16),
            nn.Conv2d(16, 12, 1),
            nn.SiLU(),
        )
        self.logits = nn.Conv2d(12, region_classes + 1, 1)

    def forward(self, stride8, stride16):
        detail = self.detail(stride8)
        context = self.context(stride16)
        context = context + F.avg_pool2d(context, kernel_size=5, stride=1, padding=2)
        context = F.interpolate(context, size=detail.shape[-2:],
                                mode="bilinear", align_corners=False)
        logits = self.logits(self.fusion(torch.cat((detail, context), dim=1)))
        return logits[:, :-1], logits[:, -1:]


class SpatialFieldHead(FieldHead):
    """Use deeper spatial context while preserving the shared graph outputs."""

    def __init__(self, region_classes=len(FIELD_CLASSES)):
        nn.Module.__init__(self)
        self.detail = self.projection(131 if self.uses_pooled_rgb else 128, 32)
        self.context = nn.Sequential(self.projection(128, 32), self.spatial_block(32, 2))
        self.fusion = self.projection(64, 48)
        self.refine = nn.ModuleList(self.spatial_block(48, rate) for rate in (1, 2, 4, 1))
        self.logits = nn.Conv2d(48, region_classes + 1, 1)

    @staticmethod
    def projection(channels_in, channels_out):
        return nn.Sequential(nn.Conv2d(channels_in, channels_out, 1, bias=False),
                             nn.BatchNorm2d(channels_out), nn.SiLU())

    @classmethod
    def spatial_block(cls, channels, dilation):
        return nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation,
                      groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.SiLU(), cls.projection(channels, channels),
        )

    def forward(self, stride8, stride16):
        detail = self.detail(stride8)
        context = F.interpolate(self.context(stride16), size=detail.shape[-2:],
                                mode="bilinear", align_corners=False)
        return self.decode(detail, context)

    def decode(self, detail, context):
        return self.decode_features(self.fusion(torch.cat((detail, context), dim=1)))

    def decode_features(self, feature):
        for block in self.refine:
            feature = feature + block(feature)
        logits = self.logits(feature)
        return logits[:, :-1], logits[:, -1:]


class ColorSpatialFieldHead(SpatialFieldHead):
    """Retain image color differences that the frozen detector may suppress."""

    uses_pooled_rgb = True

    def forward(self, stride8, stride16, rgb):
        return super().forward(torch.cat((stride8, rgb), dim=1), stride16)


class PyramidFieldHead(SpatialFieldHead):
    """Give the field head access to the shared backbone's global context."""

    extra_feature_layers = (10,)

    def __init__(self, region_classes=len(FIELD_CLASSES)):
        super().__init__(region_classes)
        self.global_context = self.projection(256, 24)
        self.context_fusion = self.projection(56, 32)

    def forward(self, stride8, stride16, stride32):
        detail = self.detail(stride8)
        context = self.context(stride16)
        scene = F.interpolate(self.global_context(stride32), size=context.shape[-2:],
                              mode="bilinear", align_corners=False)
        context = self.context_fusion(torch.cat((context, scene), dim=1))
        context = F.interpolate(context, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        return self.decode(detail, context)


class TextureFieldHead(SpatialFieldHead):
    """Fuse shallow paint and boundary details before spatial refinement."""

    extra_feature_layers = (2,)

    def __init__(self, region_classes=len(FIELD_CLASSES)):
        super().__init__(region_classes)
        self.shallow = nn.Sequential(
            nn.Conv2d(64, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.SiLU(),
        )
        self.detail_fusion = self.projection(48, 32)

    def forward(self, stride4, stride8, stride16):
        detail = self.detail_fusion(torch.cat((self.detail(stride8), self.shallow(stride4)), dim=1))
        context = F.interpolate(self.context(stride16), size=detail.shape[-2:],
                                mode="bilinear", align_corners=False)
        return self.decode(detail, context)


class SceneFieldHead(TextureFieldHead):
    """Carry wall and paint-edge evidence across large, cropped scoring areas."""

    def __init__(self, region_classes=len(FIELD_CLASSES)):
        super().__init__(region_classes)
        self.scene = nn.Sequential(nn.AvgPool2d(4), self.projection(48, 24),
                                   self.spatial_block(24, 1), self.spatial_block(24, 2),
                                   self.spatial_block(24, 4), nn.Conv2d(24, 48, 1, bias=False))
        nn.init.zeros_(self.scene[-1].weight)

    def decode(self, detail, context):
        feature = self.fusion(torch.cat((detail, context), dim=1))
        scene = F.interpolate(self.scene(feature), size=feature.shape[-2:],
                              mode="bilinear", align_corners=False)
        return self.decode_features(feature + scene)


class PaintFieldHead(SpatialFieldHead):
    """Train separate red and blue appearance channels under the same goal class."""

    uses_paint_targets = True

    def __init__(self, region_classes=5):
        if region_classes != 5:
            raise ValueError("Paint supervision requires the compact field schema")
        super().__init__(region_classes + 1)

    def forward(self, stride8, stride16, *, with_paint=False):
        regions, seam = super().forward(stride8, stride16)
        red, blue = regions[:, 2:3], regions[:, 5:6]
        peak = torch.maximum(red, blue)
        combined = peak + ((red - peak).exp() + (blue - peak).exp()).log()
        compact = torch.cat((regions[:, :2], combined, regions[:, 3:5]), dim=1)
        return (compact, seam, torch.cat((red, blue), dim=1)) if with_paint else (compact, seam)


FIELD_HEADS = {
    "standard": FieldHead, "narrow": NarrowFieldHead,
    "spatial": SpatialFieldHead, "color_spatial": ColorSpatialFieldHead,
    "pyramid": PyramidFieldHead, "texture": TextureFieldHead,
    "scene": SceneFieldHead, "paint": PaintFieldHead,
}


class FrozenYoloField(nn.Module):
    """Return the native YOLO output, region logits and independent seam logits."""

    FEATURE_LAYERS = (4, 6)

    def __init__(self, detector, region_classes=len(FIELD_CLASSES), *, architecture="standard"):
        super().__init__()
        self.detector = detector.requires_grad_(False).eval()
        self.field_head = FIELD_HEADS[architecture](region_classes)
        self.feature_layers = tuple(sorted((*self.FEATURE_LAYERS, *self.field_head.extra_feature_layers)))

    @classmethod
    def from_checkpoint(cls, path, **kwargs):
        from ultralytics import YOLO

        return cls(YOLO(str(path)).model, **kwargs)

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
            for index in self.feature_layers:
                handle = self.detector.model[index].register_forward_hook(capture)
                hooks.callback(handle.remove)
            with torch.no_grad():
                detections = self.detector(image)

        if self.field_head.uses_pooled_rgb:
            features.append(F.avg_pool2d(image, 8, stride=8))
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
