"""Publication-friendly visualizations for corruption and model-output inspection."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Safe for headless servers and CI.
import matplotlib.pyplot as plt
import numpy as np
from torch import Tensor

from .noise import add_gaussian_noise, add_poisson_noise, add_speckle_noise


def _to_image(value: Tensor | np.ndarray) -> np.ndarray:
    """Convert a [1,H,W], [B,1,H,W], or 2-D tensor/array to a display image."""
    if isinstance(value, Tensor):
        value = value.detach().float().cpu().numpy()
    image = np.asarray(value)
    image = np.squeeze(image)
    if image.ndim != 2:
        raise ValueError(f"Expected a single grayscale image, got shape {image.shape}")
    return np.clip(image, 0.0, 1.0)


def _save_figure(figure: plt.Figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def save_noise_examples(clean_image: Tensor | np.ndarray, output_path: str | Path) -> Path:
    """Save Original, Gaussian, Poisson, and Speckle views in one four-panel figure."""
    clean = _to_image(clean_image)
    rng = np.random.default_rng(7)
    examples = (
        ("Original", clean),
        ("Gaussian", add_gaussian_noise(clean, rng)),
        ("Poisson", add_poisson_noise(clean, rng)),
        ("Speckle", add_speckle_noise(clean, rng)),
    )
    figure, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for axis, (title, image) in zip(axes, examples, strict=True):
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(title)
        axis.axis("off")
    return _save_figure(figure, output_path)


def save_sample_result(
    clean_image: Tensor | np.ndarray,
    noisy_image: Tensor | np.ndarray,
    denoised_image: Tensor | np.ndarray,
    heatmap: Tensor | np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save Original, Noisy, Denoised, and Localization Heatmap in one figure."""
    examples = (
        ("Original Image", _to_image(clean_image), "gray", 0.0, 1.0),
        ("Noisy Image", _to_image(noisy_image), "gray", 0.0, 1.0),
        ("Denoised Output", _to_image(denoised_image), "gray", 0.0, 1.0),
        ("Localization Heatmap", _to_image(heatmap), "magma", 0.0, 1.0),
    )
    figure, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for axis, (title, image, cmap, lower, upper) in zip(axes, examples, strict=True):
        axis.imshow(image, cmap=cmap, vmin=lower, vmax=upper)
        axis.set_title(title)
        axis.axis("off")
    return _save_figure(figure, output_path)
