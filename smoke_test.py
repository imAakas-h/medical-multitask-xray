"""Forward-pass verification for the shared encoder and both task outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

try:  # Supports ``python smoke_test.py`` and module execution.
    from .config import DEFAULT_CONFIG
    from .datasets.chest_dataset import ChestXrayDataset
    from .models.multitask_model import MultiTaskChestXrayModel
    from .utils.demo import create_demo_xray_dataset
    from .utils.visualization import save_noise_examples, save_sample_result
except ImportError:  # pragma: no cover
    from config import DEFAULT_CONFIG
    from datasets.chest_dataset import ChestXrayDataset
    from models.multitask_model import MultiTaskChestXrayModel
    from utils.demo import create_demo_xray_dataset
    from utils.visualization import save_noise_examples, save_sample_result


def _ensure_dataset(data_dir: Path, image_size: int, seed: int) -> ChestXrayDataset:
    """Load one dataset or create deterministic demo X-rays for an offline smoke test."""
    try:
        return ChestXrayDataset(data_dir, image_size=image_size, seed=seed)
    except (FileNotFoundError, ValueError):
        print(f"No input images found; creating demo X-rays in {data_dir}")
        create_demo_xray_dataset(data_dir, image_size=image_size, seed=seed)
        return ChestXrayDataset(data_dir, image_size=image_size, seed=seed)


def main() -> None:
    """Load a sample, run a forward pass, print shapes, and save both output figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CONFIG.data_dir)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(DEFAULT_CONFIG.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(DEFAULT_CONFIG.seed)
    dataset = _ensure_dataset(args.data_dir, DEFAULT_CONFIG.image_size, DEFAULT_CONFIG.seed)
    noisy, clean = dataset[0]
    model = MultiTaskChestXrayModel(pretrained_encoder=args.pretrained).to(device).eval()
    with torch.no_grad():
        outputs = model(noisy.unsqueeze(0).to(device))

    expected_shape = tuple(noisy.unsqueeze(0).shape)
    if tuple(outputs["denoised"].shape) != expected_shape:
        raise RuntimeError(f"Denoiser shape mismatch: expected {expected_shape}, got {tuple(outputs['denoised'].shape)}")
    if tuple(outputs["heatmap"].shape) != expected_shape:
        raise RuntimeError(f"Heatmap shape mismatch: expected {expected_shape}, got {tuple(outputs['heatmap'].shape)}")

    print(f"Input shape: {tuple(noisy.unsqueeze(0).shape)}")
    print("Feature shapes:")
    for name, shape in model.last_feature_shapes.items():
        print(f"  {name}: {shape}")
    print(f"Denoised output shape: {tuple(outputs['denoised'].shape)}")
    print(f"Heatmap output shape: {tuple(outputs['heatmap'].shape)}")

    output_dir = DEFAULT_CONFIG.output_dir
    save_noise_examples(clean, output_dir / "noise_examples.png")
    save_sample_result(
        clean,
        noisy,
        outputs["denoised"][0],
        outputs["heatmap"][0],
        output_dir / "sample_result.png",
    )
    print(f"Saved: {output_dir / 'noise_examples.png'}")
    print(f"Saved: {output_dir / 'sample_result.png'}")


if __name__ == "__main__":
    main()
