"""Small deterministic synthetic X-rays used only for runnable demonstrations."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _synthetic_xray(image_size: int, rng: np.random.Generator) -> np.ndarray:
    """Create an anatomy-inspired grayscale image for smoke-testing the pipeline."""
    y, x = np.mgrid[:image_size, :image_size].astype(np.float32)
    cx, cy = image_size / 2, image_size / 2
    image = np.full((image_size, image_size), 0.04, dtype=np.float32)
    body = ((x - cx) / (0.40 * image_size)) ** 2 + ((y - cy) / (0.48 * image_size)) ** 2 < 1.0
    image[body] = 0.52
    for lung_cx in (0.36 * image_size, 0.64 * image_size):
        lung = ((x - lung_cx) / (0.18 * image_size)) ** 2 + ((y - 0.53 * image_size) / (0.31 * image_size)) ** 2 < 1.0
        image[lung] = 0.20
    mediastinum = ((x - cx) / (0.10 * image_size)) ** 2 + ((y - 0.55 * image_size) / (0.24 * image_size)) ** 2 < 1.0
    image[mediastinum] = 0.62
    image = cv2.GaussianBlur(image, (0, 0), sigmaX=1.2)

    # Soft bony arcs and one simulated focal opacity make the test image non-trivial.
    canvas = (image * 255).astype(np.uint8)
    cv2.ellipse(canvas, (int(cx), int(0.28 * image_size)), (int(0.32 * image_size), int(0.16 * image_size)), 0, 200, 340, 145, 2)
    cv2.ellipse(canvas, (int(cx), int(0.74 * image_size)), (int(0.30 * image_size), int(0.15 * image_size)), 0, 20, 160, 135, 2)
    lesion_x = int(rng.uniform(0.30, 0.70) * image_size)
    lesion_y = int(rng.uniform(0.42, 0.70) * image_size)
    cv2.circle(canvas, (lesion_x, lesion_y), int(0.035 * image_size), 175, -1)
    image = cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), sigmaX=1.0)
    image += rng.normal(0.0, 0.01, image.shape).astype(np.float32)
    return np.clip(image, 0.0, 1.0)


def create_demo_xray_dataset(
    output_dir: str | Path,
    count: int = 6,
    image_size: int = 256,
    seed: int = 42,
) -> Path:
    """Write a tiny synthetic dataset to disk and return its directory.

    It lets users run the complete project before obtaining a real, appropriately
    licensed chest X-ray dataset.  It is not intended for scientific evaluation.
    """
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for index in range(count):
        image = (_synthetic_xray(image_size, rng) * 255).astype(np.uint8)
        path = destination / f"demo_xray_{index:02d}.png"
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"Could not write demo image: {path}")
    return destination
