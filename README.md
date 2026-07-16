# Unified Multi-Task Chest X-ray Framework

This repository implements phase one of a modular PyTorch framework for joint chest X-ray denoising and pathology localization. A grayscale ResNet-34 encoder is shared by an attention U-Net denoising decoder and a dense localization heatmap head.

## Included components

- `datasets/chest_dataset.py`: grayscale loading, 256 x 256 resizing, [0, 1] normalization, on-the-fly random noise, and reproducible train/validation splitting.
- `utils/noise.py`: Gaussian, Poisson, Speckle, and random noise synthesis.
- `models/encoder.py`: grayscale-compatible ResNet-34 shared feature extractor. ImageNet initialization is available with `--pretrained`.
- `models/denoiser.py`: attention-gated U-Net-style reconstruction decoder.
- `models/localization.py`: full-resolution pathology heatmap decoder.
- `losses.py`: L1, SSIM, Dice, and `L = L1 + 0.5 * SSIM + Dice` multi-task objective.
- `train.py`: one-or-more epoch trainer, checkpointing, and required visual output creation.
- `smoke_test.py`: shape-checked forward pass and visual-output test.

## Setup

Use Python 3.11 and install dependencies:

```powershell
cd medical_multitask
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Data layout

Place chest X-rays (PNG, JPG, BMP, or TIFF) anywhere below `data/chest_xrays/`. Images are read as grayscale regardless of source format.

```text
medical_multitask/
  data/
    chest_xrays/
      study_001.png
      study_002.png
```

For an immediately runnable check, both commands automatically generate a small anatomy-inspired synthetic dataset when this directory is empty. It is solely a pipeline fixture, never a substitute for real, licensed clinical data.

## Run the forward-pass smoke test

```powershell
python smoke_test.py
```

Expected output includes:

```text
Input shape: (1, 1, 256, 256)
Feature shapes:
  layer1: (1, 64, 64, 64)
  layer2: (1, 128, 32, 32)
  layer3: (1, 256, 16, 16)
  layer4: (1, 512, 8, 8)
Denoised output shape: (1, 1, 256, 256)
Heatmap output shape: (1, 1, 256, 256)
```

The smoke test writes `outputs/noise_examples.png` (Original, Gaussian, Poisson, Speckle) and `outputs/sample_result.png` (Original, Noisy, Denoised, Heatmap).

## Train the phase-one baseline

```powershell
python train.py --epochs 1 --batch-size 1
```

The trainer prints denoising, localization, and total loss; saves `checkpoints/multitask_epoch_001.pt`; and refreshes both output figures. Add `--pretrained` to request ImageNet ResNet-34 weights. The code falls back to random initialization if pretrained weights cannot be fetched, allowing offline execution.

The current two-image dataset interface deliberately returns `(noisy_image, clean_image)`. Since no masks are part of that interface, `train.py` derives a local-contrast pseudo-mask only to exercise the localization loss. Replace `weak_localization_target` with radiologist-provided masks before research evaluation or any clinical claim.
