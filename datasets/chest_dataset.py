"""Chest X-ray loading, normalization, train/validation splitting, and corruption."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

try:  # Supports both ``python train.py`` and ``python -m medical_multitask.train``.
    from ..utils.noise import apply_random_noise
except ImportError:  # pragma: no cover - used for script execution from project root.
    from utils.noise import apply_random_noise


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class ChestXrayDataset(Dataset[tuple[Tensor, Tensor]]):
    """Load grayscale X-rays and synthesize a different noisy-view training input.

    Each item is a tuple ``(noisy_image, clean_image)`` with shape ``[1, H, W]``
    and float32 values in [0, 1].  The clean image remains the denoising target.
    """

    def __init__(
        self,
        image_dir: str | Path,
        image_size: int = 256,
        image_paths: Sequence[str | Path] | None = None,
        apply_noise: bool = True,
        seed: int | None = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        if image_size < 64:
            raise ValueError("image_size must be at least 64 pixels for the ResNet-34 training path")
        self.image_size = image_size
        self.apply_noise = apply_noise
        self.seed = seed
        self._epoch = 0
        if image_paths is None:
            if not self.image_dir.exists():
                raise FileNotFoundError(f"Image directory does not exist: {self.image_dir}")
            self.image_paths = sorted(
                path for path in self.image_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES
            )
        else:
            self.image_paths = [Path(path) for path in image_paths]
        if not self.image_paths:
            raise ValueError(f"No supported image files found in: {self.image_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_image(self, path: Path) -> np.ndarray:
        """Read, resize, and normalize one image as a 2-D float array."""
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Unable to read image file: {path}")
        interpolation = cv2.INTER_AREA if max(image.shape) >= self.image_size else cv2.INTER_LINEAR
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=interpolation)
        return image.astype(np.float32) / 255.0

    def set_epoch(self, epoch: int) -> None:
        """Advance the deterministic noise stream used for the next loader pass."""
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self._epoch = epoch

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        clean = self._load_image(self.image_paths[index])
        if self.apply_noise:
            # Reproducible per-index noise that is refreshed on every training epoch.
            noise_seed = None if self.seed is None else self.seed + self._epoch * len(self) + index
            rng = np.random.default_rng(noise_seed)
            noisy = apply_random_noise(clean, rng)
        else:
            noisy = clean.copy()
        return torch.from_numpy(noisy).unsqueeze(0), torch.from_numpy(clean).unsqueeze(0)


def split_chest_xray_dataset(
    image_dir: str | Path,
    validation_fraction: float = 0.2,
    image_size: int = 256,
    seed: int = 42,
) -> tuple[ChestXrayDataset, ChestXrayDataset]:
    """Create non-overlapping train and validation datasets from one image directory."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must lie strictly between 0 and 1")

    source = ChestXrayDataset(image_dir, image_size=image_size, apply_noise=False)
    paths = list(source.image_paths)
    if len(paths) < 2:
        raise ValueError("At least two images are required for a train/validation split")
    rng = np.random.default_rng(seed)
    rng.shuffle(paths)
    validation_count = min(max(1, round(len(paths) * validation_fraction)), len(paths) - 1)
    validation_paths, train_paths = paths[:validation_count], paths[validation_count:]
    return (
        ChestXrayDataset(image_dir, image_size, train_paths, apply_noise=True, seed=seed),
        ChestXrayDataset(image_dir, image_size, validation_paths, apply_noise=True, seed=seed + 10_000),
    )
