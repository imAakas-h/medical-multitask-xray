"""End-to-end network joining a shared encoder with denoising and localization tasks."""

from __future__ import annotations

from collections import OrderedDict

from torch import Tensor, nn
from torch.nn import functional as F

from .denoiser import AttentionUNetDecoder
from .encoder import SharedResNet34Encoder
from .localization import LocalizationHead


class MultiTaskChestXrayModel(nn.Module):
    """Shared ResNet-34 encoder with attention denoising and heatmap prediction heads."""

    def __init__(self, pretrained_encoder: bool = False) -> None:
        super().__init__()
        self.encoder = SharedResNet34Encoder(pretrained=pretrained_encoder)
        self.denoiser = AttentionUNetDecoder()
        self.localization_head = LocalizationHead()
        self.last_feature_shapes: dict[str, tuple[int, ...]] = {}

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Predict a denoised image and pathology heatmap from grayscale input ``x``."""
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected grayscale tensor [B, 1, H, W], received {tuple(x.shape)}")
        features: OrderedDict[str, Tensor] = self.encoder(x)
        self.last_feature_shapes = {name: tuple(feature.shape) for name, feature in features.items()}
        denoised = self.denoiser(features)
        heatmap = self.localization_head(features["layer4"])
        # ResNet's strided stages round odd input dimensions.  Restore the exact
        # input shape so both targets and downstream visualizations always align.
        if denoised.shape[-2:] != x.shape[-2:]:
            denoised = F.interpolate(denoised, size=x.shape[-2:], mode="bilinear", align_corners=False)
        if heatmap.shape[-2:] != x.shape[-2:]:
            heatmap = F.interpolate(heatmap, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {
            "denoised": denoised,
            "heatmap": heatmap,
        }
