"""Attention U-Net decoder that reconstructs a clean radiograph from shared features."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import AttentionGate, ConvBlock


class UpBlock(nn.Module):
    """Learned 2x upsampling followed by a convolutional refinement block."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.refine = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(torch.cat((x, skip), dim=1))


class AttentionUNetDecoder(nn.Module):
    """Decoder with attention-gated ResNet skips and a full-resolution image output."""

    def __init__(self) -> None:
        super().__init__()
        self.gate3 = AttentionGate(skip_channels=256, gate_channels=512, inter_channels=128)
        self.gate2 = AttentionGate(skip_channels=128, gate_channels=256, inter_channels=64)
        self.gate1 = AttentionGate(skip_channels=64, gate_channels=128, inter_channels=32)
        self.decode3 = UpBlock(512, 256, 256)
        self.decode2 = UpBlock(256, 128, 128)
        self.decode1 = UpBlock(128, 64, 64)
        self.full_resolution = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            ConvBlock(32, 32),
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            ConvBlock(16, 16),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, features: Mapping[str, Tensor]) -> Tensor:
        """Decode layer1--layer4 features to a [B, 1, 256, 256] reconstruction."""
        layer1, layer2 = features["layer1"], features["layer2"]
        layer3, layer4 = features["layer3"], features["layer4"]
        x = self.decode3(layer4, self.gate3(layer3, layer4))
        x = self.decode2(x, self.gate2(layer2, x))
        x = self.decode1(x, self.gate1(layer1, x))
        return self.full_resolution(x)
