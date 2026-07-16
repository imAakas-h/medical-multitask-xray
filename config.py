"""Central configuration values for repeatable experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(slots=True)
class ExperimentConfig:
    """Configuration used by the baseline training and smoke-test scripts."""

    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "chest_xrays")
    checkpoint_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "checkpoints")
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")
    image_size: int = 256
    validation_fraction: float = 0.2
    batch_size: int = 1
    num_workers: int = 0
    learning_rate: float = 1e-4
    epochs: int = 1
    pretrained_encoder: bool = False
    seed: int = 42


DEFAULT_CONFIG = ExperimentConfig()
