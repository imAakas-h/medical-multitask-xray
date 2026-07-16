# 🩺 Unified Multi-Task Chest X-ray Framework

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-success)
![License](https://img.shields.io/badge/License-MIT-green)

A modular **PyTorch** implementation of a **Unified Multi-Task Deep Learning Framework** for simultaneous **Chest X-ray Image Denoising** and **Pathology Localization** using **shared feature representations**.

> **Project Status:** Research Prototype under active development. The current implementation includes the complete pipeline architecture, training framework, and visualization utilities. Large-scale benchmarking and conference evaluation are ongoing.

---

# 📌 Overview

Medical chest X-ray analysis often suffers from image degradation caused by acquisition noise, portable imaging devices, and low-dose imaging conditions. Most existing approaches treat **image denoising** and **pathology localization** as independent tasks, resulting in duplicated feature extraction and reduced robustness.

This project investigates a **multi-task learning framework** that jointly performs:

- 🩻 Chest X-ray Image Denoising
- 🎯 Pathology Localization

using a **shared ResNet34 encoder** to learn common anatomical features.

---

# 🎯 Research Motivation

Current research has several limitations:

- Separate denoising and localization networks increase computational cost.
- Localization accuracy decreases significantly under noisy acquisition conditions.
- Existing denoising methods focus primarily on pixel-based metrics such as PSNR and SSIM rather than diagnostic quality.
- Few joint frameworks have been validated on realistic medical imaging noise such as Gaussian, Poisson, or Speckle noise.

This project explores a unified architecture designed to address these challenges through shared feature learning.

---

# 🏗️ Proposed Architecture

```text
                 Noisy Chest X-ray
                         │
                         ▼
              Shared ResNet34 Encoder
                  /               \
                 /                 \
                ▼                   ▼
   Attention U-Net Decoder   Localization Head
                │                   │
                ▼                   ▼
      Denoised Chest X-ray   Pathology Heatmap
```

The framework performs both tasks in a single forward pass using a shared encoder.

---

# ✨ Features

- ✅ Shared ResNet34 feature encoder
- ✅ Attention U-Net denoising decoder
- ✅ Dense pathology heatmap prediction
- ✅ Gaussian noise simulation
- ✅ Poisson noise simulation
- ✅ Speckle noise simulation
- ✅ Multi-task loss function
- ✅ Smoke testing pipeline
- ✅ Model checkpointing
- ✅ Visualization utilities
- ✅ Modular PyTorch implementation

---

# 📂 Project Structure

```text
medical_multitask/
│
├── datasets/
│   └── chest_dataset.py
│
├── models/
│   ├── encoder.py
│   ├── attention.py
│   ├── denoiser.py
│   ├── localization.py
│   └── multitask_model.py
│
├── utils/
│   ├── noise.py
│   └── visualization.py
│
├── outputs/
├── checkpoints/
│
├── train.py
├── smoke_test.py
├── losses.py
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/medical-multitask-xray.git

cd medical-multitask-xray
```

Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 📁 Dataset

Place chest X-ray images inside

```text
data/
└── chest_xrays/
```

Supported image formats

- PNG
- JPG
- JPEG
- BMP
- TIFF

Images are automatically

- converted to grayscale
- resized to **256 × 256**
- normalized to **[0,1]**

If no dataset is found, the project automatically creates a small synthetic dataset for testing the implementation.

---

# 🔊 Noise Generation

The framework supports realistic noise simulation during data loading.

Implemented noise models:

- Gaussian Noise
- Poisson Noise
- Speckle Noise
- Random Noise Selection

Generated examples are saved as

```text
outputs/noise_examples.png
```

---

# 🚀 Running the Project

## Smoke Test

```bash
python smoke_test.py
```

The smoke test verifies

- dataset loading
- forward pass
- tensor dimensions
- visualization generation

Expected outputs

```text
outputs/noise_examples.png

outputs/sample_result.png
```

---

## Train the Model

```bash
python train.py --epochs 1 --batch-size 1
```

Training includes

- Multi-task loss computation
- Model checkpoint saving
- Output visualization generation

Saved checkpoints

```text
checkpoints/
```

---

# 📊 Multi-Task Loss

The training objective combines image reconstruction and localization losses.

\[
L = L_{L1} + 0.5L_{SSIM} + L_{Dice}
\]

where

- **L1 Loss** encourages accurate reconstruction.
- **SSIM Loss** preserves structural similarity.
- **Dice Loss** optimizes pathology localization.

---

# 📈 Evaluation Metrics

The framework is designed to support the following evaluation metrics.

| Metric | Purpose |
|---------|----------|
| PSNR | Image reconstruction quality |
| SSIM | Structural similarity |
| Dice Score | Localization overlap |
| IoU | Localization accuracy |
| L1 Loss | Reconstruction error |

---

# 🖼️ Sample Results

## Noise Simulation

> `outputs/noise_examples.png`

Displays

- Original Image
- Gaussian Noise
- Poisson Noise
- Speckle Noise

---

## Multi-Task Prediction

> `outputs/sample_result.png`

Displays

- Original Chest X-ray
- Noisy Input
- Denoised Output
- Pathology Heatmap

---

# ✅ Current Progress

| Component | Status |
|-----------|--------|
| Dataset Pipeline | ✅ |
| Noise Generation | ✅ |
| Shared Encoder | ✅ |
| Attention U-Net Decoder | ✅ |
| Localization Head | ✅ |
| Multi-Task Loss | ✅ |
| Smoke Testing | ✅ |
| Training Pipeline | ✅ |
| Visualization | ✅ |
| Full Clinical Evaluation | 🚧 |
| Conference Paper | 🚧 |

---

# 🔮 Future Work

- Train on large-scale clinical datasets.
- Evaluate on ChestX-ray14 and other public datasets.
- Benchmark against state-of-the-art approaches.
- Replace pseudo localization targets with expert annotations.
- Investigate transformer-based backbones.
- Add explainable AI techniques (Grad-CAM, Attention Maps).
- Perform ablation studies.

---

# 🛠️ Technologies Used

- Python 3.11
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Matplotlib
- scikit-image

---

# 📚 References

1. He, K., et al. *Deep Residual Learning for Image Recognition* (ResNet).
2. Ronneberger, O., et al. *U-Net: Convolutional Networks for Biomedical Image Segmentation*.
3. Oktay, O., et al. *Attention U-Net*.
4. Wang, X., et al. *ChestX-ray14: Hospital-scale Chest X-ray Database*.
5. Caruana, R. *Multitask Learning*.

---

# 📄 License

This project is released under the **MIT License**.

---

# 👨‍💻 Author

**Aakash Kumar**

B.Tech Computer Science Engineering  
SRM Institute of Science and Technology

---

## ⚠️ Disclaimer

This repository contains a **research prototype** developed for academic purposes. The current implementation focuses on the architecture and training pipeline. It has **not been validated for clinical use** and should not be used for medical diagnosis.
