"""Dense pathology-localization head operating on the shared deep representation."""

from __future__ import annotations

from torch import Tensor, nn

from .attention import ConvBlock


class LocalizationHead(nn.Module):
    """Upsample the deepest shared feature map into a probability heatmap."""

    def __init__(self) -> None:
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            ConvBlock(256, 256),
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            ConvBlock(128, 128),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            ConvBlock(64, 64),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            ConvBlock(32, 32),
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            ConvBlock(16, 16),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, deep_feature: Tensor) -> Tensor:
        """Return a single-channel, full-resolution pathology probability map."""
        return self.decoder(deep_feature)
