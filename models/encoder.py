"""Shared ResNet-34 feature extractor adapted for single-channel radiographs."""

from __future__ import annotations

import warnings
from collections import OrderedDict

import torch
from torch import Tensor, nn
from torchvision.models import ResNet34_Weights, resnet34


class SharedResNet34Encoder(nn.Module):
    """ImageNet-initialized (when requested) ResNet-34 encoder for grayscale X-rays.

    Output maps are ``layer1`` through ``layer4`` at 1/4, 1/8, 1/16 and 1/32
    of the input resolution, with 64, 128, 256, and 512 channels respectively.
    """

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        loaded_pretrained_weights = pretrained
        try:
            backbone = resnet34(weights=weights)
        except Exception as error:  # Keeps local/offline smoke tests operational.
            if not pretrained:
                raise
            warnings.warn(
                f"Could not obtain pretrained ResNet-34 weights ({error}); using random initialization.",
                RuntimeWarning,
                stacklevel=2,
            )
            backbone = resnet34(weights=None)
            loaded_pretrained_weights = False

        original_conv = backbone.conv1
        grayscale_conv = nn.Conv2d(
            1,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            if loaded_pretrained_weights:
                # Preserve ImageNet filters while adapting RGB weights to grayscale input.
                grayscale_conv.weight.copy_(original_conv.weight.mean(dim=1, keepdim=True))
            else:
                # Do not average three independent random filters: that would shrink variance.
                nn.init.kaiming_normal_(grayscale_conv.weight, mode="fan_out", nonlinearity="relu")
        backbone.conv1 = grayscale_conv

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: Tensor) -> OrderedDict[str, Tensor]:
        """Return hierarchical shared representations for both task-specific heads."""
        x = self.stem(x)
        layer1 = self.layer1(x)
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        layer4 = self.layer4(layer3)
        return OrderedDict(layer1=layer1, layer2=layer2, layer3=layer3, layer4=layer4)
