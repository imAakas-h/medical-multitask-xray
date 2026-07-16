"""One-epoch baseline training entry point for the multi-task chest X-ray model."""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.optim import AdamW
from torch.utils.data import DataLoader

try:  # Supports package and direct-script execution.
    from .config import DEFAULT_CONFIG, ExperimentConfig
    from .datasets.chest_dataset import IMAGE_SUFFIXES, ChestXrayDataset, split_chest_xray_dataset
    from .losses import MultiTaskLoss
    from .models.multitask_model import MultiTaskChestXrayModel
    from .utils.demo import create_demo_xray_dataset
    from .utils.visualization import save_noise_examples, save_sample_result
except ImportError:  # pragma: no cover
    from config import DEFAULT_CONFIG, ExperimentConfig
    from datasets.chest_dataset import IMAGE_SUFFIXES, ChestXrayDataset, split_chest_xray_dataset
    from losses import MultiTaskLoss
    from models.multitask_model import MultiTaskChestXrayModel
    from utils.demo import create_demo_xray_dataset
    from utils.visualization import save_noise_examples, save_sample_result


def set_seed(seed: int) -> None:
    """Set all relevant random seeds for reproducible phase-one experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def weak_localization_target(clean_images: Tensor) -> Tensor:
    """Derive a local-contrast pseudo-mask when no pixel annotations are supplied.

    The dataset intentionally returns only noisy/clean image pairs.  This weak
    target makes the localization branch trainable for an end-to-end demo; replace
    it with radiologist masks for any scientific experiment or reported metric.
    """
    local_mean = torch.nn.functional.avg_pool2d(clean_images, kernel_size=21, stride=1, padding=10)
    contrast = (clean_images - local_mean).abs()
    flattened = contrast.flatten(start_dim=1)
    thresholds = torch.quantile(flattened, q=0.93, dim=1, keepdim=True).view(-1, 1, 1, 1)
    return (contrast > thresholds).to(dtype=clean_images.dtype)


def run_epoch(
    model: MultiTaskChestXrayModel,
    loader: DataLoader[tuple[Tensor, Tensor]],
    optimizer: AdamW,
    criterion: MultiTaskLoss,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    """Optimize the model over one full loader pass and return mean loss values."""
    if isinstance(loader.dataset, ChestXrayDataset):
        loader.dataset.set_epoch(epoch)
    model.train()
    totals = {"denoise": 0.0, "localization": 0.0, "total": 0.0}
    for noisy_images, clean_images in loader:
        noisy_images, clean_images = noisy_images.to(device), clean_images.to(device)
        targets = weak_localization_target(clean_images)
        optimizer.zero_grad(set_to_none=True)
        loss_terms = criterion(model(noisy_images), clean_images, targets)
        loss_terms["total"].backward()
        optimizer.step()
        for key in totals:
            totals[key] += float(loss_terms[key].detach())
    return {key: value / len(loader) for key, value in totals.items()}


@torch.no_grad()
def save_validation_visuals(
    model: MultiTaskChestXrayModel,
    dataset: ChestXrayDataset,
    device: torch.device,
    output_dir: Path,
) -> None:
    """Create the required corruption and model-output visualizations."""
    model.eval()
    noisy, clean = dataset[0]
    outputs = model(noisy.unsqueeze(0).to(device))
    save_noise_examples(clean, output_dir / "noise_examples.png")
    save_sample_result(
        clean,
        noisy,
        outputs["denoised"][0],
        outputs["heatmap"][0],
        output_dir / "sample_result.png",
    )


def _prepare_data_dir(data_dir: Path, image_size: int, seed: int) -> Path:
    """Create small demo images only when the default data directory is empty."""
    has_images = data_dir.exists() and any(
        path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES for path in data_dir.rglob("*")
    )
    if not has_images:
        print(f"No X-rays found in {data_dir}; creating a synthetic smoke-test dataset there.")
        create_demo_xray_dataset(data_dir, image_size=image_size, seed=seed)
    return data_dir


def parse_args(config: ExperimentConfig) -> argparse.Namespace:
    """Parse a minimal, reproducible command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=config.data_dir)
    parser.add_argument("--epochs", type=int, default=config.epochs)
    parser.add_argument("--batch-size", type=int, default=config.batch_size)
    parser.add_argument("--learning-rate", type=float, default=config.learning_rate)
    parser.add_argument("--image-size", type=int, default=config.image_size)
    parser.add_argument("--pretrained", action="store_true", help="Request ImageNet weights for ResNet-34.")
    parser.add_argument("--device", default=None, help="Default: CUDA when available, otherwise CPU.")
    return parser.parse_args()


def main() -> None:
    """Train for the configured number of epochs, checkpoint, and write visual results."""
    config = DEFAULT_CONFIG
    args = parse_args(config)
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must both be positive")
    set_seed(config.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir = _prepare_data_dir(args.data_dir, args.image_size, config.seed)
    train_dataset, validation_dataset = split_chest_xray_dataset(
        data_dir,
        validation_fraction=config.validation_fraction,
        image_size=args.image_size,
        seed=config.seed,
    )
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = MultiTaskChestXrayModel(pretrained_encoder=args.pretrained or config.pretrained_encoder).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    criterion = MultiTaskLoss()
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        metrics = run_epoch(model, loader, optimizer, criterion, device, epoch - 1)
        print(
            f"Epoch {epoch}/{args.epochs} | denoise loss: {metrics['denoise']:.4f} | "
            f"localization loss: {metrics['localization']:.4f} | total loss: {metrics['total']:.4f}"
        )
        checkpoint_path = config.checkpoint_dir / f"multitask_epoch_{epoch:03d}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
                "metrics": metrics,
            },
            checkpoint_path,
        )
        print(f"Saved checkpoint: {checkpoint_path}")

    save_validation_visuals(model, validation_dataset, device, config.output_dir)
    print(f"Saved visualizations: {config.output_dir / 'noise_examples.png'} and {config.output_dir / 'sample_result.png'}")


if __name__ == "__main__":
    main()
