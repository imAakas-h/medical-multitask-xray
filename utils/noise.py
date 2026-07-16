"""Noise operators used to synthesize realistic corrupted radiographs."""

from __future__ import annotations

from typing import Callable

import numpy as np


Array = np.ndarray
NoiseFunction = Callable[[Array, np.random.Generator | None], Array]


def _as_unit_float(image: Array) -> Array:
    """Return a clipped float32 image in the [0, 1] interval."""
    image = np.asarray(image, dtype=np.float32)
    if image.max(initial=0.0) > 1.0:
        image = image / 255.0
    return np.clip(image, 0.0, 1.0)


def add_gaussian_noise(
    image: Array,
    rng: np.random.Generator | None = None,
    std: float = 0.06,
) -> Array:
    """Add zero-mean Gaussian acquisition noise to an image in [0, 1]."""
    generator = rng or np.random.default_rng()
    clean = _as_unit_float(image)
    return np.clip(clean + generator.normal(0.0, std, clean.shape), 0.0, 1.0).astype(np.float32)


def add_poisson_noise(
    image: Array,
    rng: np.random.Generator | None = None,
    peak: float = 255.0,
) -> Array:
    """Add signal-dependent Poisson noise, a common low-dose imaging model."""
    generator = rng or np.random.default_rng()
    clean = _as_unit_float(image)
    noisy = generator.poisson(clean * peak) / peak
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def add_speckle_noise(
    image: Array,
    rng: np.random.Generator | None = None,
    std: float = 0.10,
) -> Array:
    """Apply multiplicative speckle noise to an image in [0, 1]."""
    generator = rng or np.random.default_rng()
    clean = _as_unit_float(image)
    noisy = clean + clean * generator.normal(0.0, std, clean.shape)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def apply_random_noise(
    image: Array,
    rng: np.random.Generator | None = None,
) -> Array:
    """Sample one supported corruption process and apply it to ``image``."""
    generator = rng or np.random.default_rng()
    noise_functions: tuple[NoiseFunction, ...] = (
        add_gaussian_noise,
        add_poisson_noise,
        add_speckle_noise,
    )
    function = noise_functions[int(generator.integers(0, len(noise_functions)))]
    return function(image, generator)
