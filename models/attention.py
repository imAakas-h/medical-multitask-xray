"""Attention gates and reusable convolutional blocks for the U-Net decoder."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    """Two convolution-normalization-activation stages preserving spatial size."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class AttentionGate(nn.Module):
    """Use decoder context to suppress irrelevant pixels in an encoder skip map."""

    def __init__(self, skip_channels: int, gate_channels: int, inter_channels: int) -> None:
        super().__init__()
        self.skip_projection = nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False)
        self.gate_projection = nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False)
        self.score = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, skip: Tensor, gate: Tensor) -> Tensor:
        projected_skip = self.skip_projection(skip)
        projected_gate = self.gate_projection(gate)
        projected_gate = F.interpolate(
            projected_gate, size=projected_skip.shape[-2:], mode="bilinear", align_corners=False
        )
        attention = self.score(projected_skip + projected_gate)
        return skip * attention
