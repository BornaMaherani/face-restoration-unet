# Identity-Preserving Face Restoration with U-Net

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular PyTorch implementation of **blind face image restoration** using a 5-stage **U-Net** encoder-decoder trained with an **on-the-fly multi-degradation pipeline** and a **hybrid pixel + biometric identity loss** (`L1 + VGGFace2 Cosine Embedding Loss`).

---

## Overview

Face restoration aims to recover high-frequency facial structure and biometric identity from severely degraded portraits. Pure pixel-wise objectives (e.g., MSE) often yield overly smooth reconstructions or subtly alter facial identity. This project addresses both issues by combining:

1. **MTCNN Eye-Based Alignment** (`src/align_faces.py`): Detects 5 facial landmarks, applies an affine rotation to horizontally align the eyes, and extracts standardized `128×128` RGB face crops from CelebA.
2. **On-the-Fly Multi-Degradation Synthesis** (`src/degradation.py`): Dynamically corrupts training samples per iteration with:
   - **Bilinear Downsampling** (low-resolution simulation)
   - **Additive Gaussian Noise** (variable noise levels)
   - **Directional Linear Motion Blur** (random angle convolution kernel)
3. **Skip-Connected U-Net Architecture** (`src/model.py`): 5-stage encoder-decoder (`64 → 128 → 256 → 512 → 1024` channels) preserving fine spatial details across scales.
4. **Hybrid Reconstruction + Identity Loss** (`src/loss.py`):
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{1}(\hat{y}, y) + \lambda_{\text{id}} \cdot \Big(1 - \cos\big(f_{\text{id}}(\hat{y}), f_{\text{id}}(y)\big)\Big)$$
   where $f_{\text{id}}$ is a frozen `InceptionResnetV1` pretrained on **VGGFace2** (with standardized `160×160` inputs in `[-1, 1]`).
5. **Leak-Free Evaluation Protocol** (`src/dataset.py`, `src/metrics.py`, `evaluate.py`): Deterministic `train / val / test` partitioning (`80% / 10% / 10%`) with fixed-seed evaluation degradations and quantitative reporting across **PSNR**, **SSIM**, and **Face Embedding Cosine Distance**.

---

## Qualitative Results

Sample restorations from a trained U-Net checkpoint (`L1 + VGGFace2 Identity Loss`) across severe Gaussian noise, low-resolution blur, and out-of-distribution portrait inputs:

<p align="center">
  <img src="assets/restoration_grid.png" alt="Qualitative Face Restoration Grid" width="760"/>
</p>

<p align="center">
  <img src="assets/restoration_sample.png" alt="Single Portrait Restoration Example" width="760"/>
</p>

### Quantitative Snapshot

Initial prototype training on 1,000 aligned CelebA faces (`128×128`, 30 epochs total with identity fine-tuning, $\lambda_{\text{id}} = 0.05$) achieved:

| Metric | Prototype Value | Direction |
| :--- | :---: | :--- |
| **PSNR** | `27.77 dB` | Higher is better |
| **SSIM** | `0.812` | Closer to `1.0` is better |
| **VGGFace2 Embedding Distance** | `0.0496` | Closer to `0.0` is better |

> **Reproducibility Note:** The refactored training/evaluation scripts in this repository enforce strict disjoint `train / val / test` splits (`create_data_splits`) and standardize FaceNet inputs to `[-1, 1]`, enabling rigorous held-out evaluation and controlled `L1` vs. `L1 + Identity` ablation studies via `--lambda-id 0.0`.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["Raw Face Images (CelebA)"] --> B["MTCNN Detection & Eye Alignment (128x128)"]
    B --> C["Disjoint Splits (80% Train / 10% Val / 10% Test)"]
    C --> D["On-the-Fly Degradation (Downsample / Noise / Motion Blur)"]
    D --> E["5-Stage U-Net (Skip Connections)"]
    E --> F["Restored Face"]
    F --> G["L1 Pixel Loss"]
    F --> H["Frozen VGGFace2 Identity Loss"]
    G --> I["Hybrid Objective"]
    H --> I
```

---

## Project Structure

```text
face-restoration-unet/
├── assets/
│   ├── restoration_grid.png     # Multi-sample qualitative restoration comparison
│   └── restoration_sample.png   # Single-face restoration comparison
├── src/
│   ├── __init__.py
│   ├── align_faces.py           # MTCNN face detection & eye-level affine alignment
│   ├── dataset.py               # Disjoint split builder & FaceDataset
│   ├── degradation.py           # Downsampling, Gaussian noise, & motion blur
│   ├── loss.py                  # L1, VGGFace2 IdentityLoss, & HybridRestorationLoss
│   ├── metrics.py               # PSNR, SSIM, and FaceNet cosine distance
│   └── model.py                 # 5-stage U-Net architecture
├── tests/
│   └── test_pipeline.py         # Unit tests for model, degradations, splits, & metrics
├── train.py                     # CLI training loop with validation & checkpointing
├── evaluate.py                  # CLI held-out test & external image evaluation
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
git clone https://github.com/BornaMaherani/face-restoration-unet.git
cd face-restoration-unet
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

### 1. Preprocess & Align Faces
Download [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) images into `data/celeba/raw/` and run:

```bash
python -m src.align_faces --raw-dir data/celeba/raw --output-dir data/processed --max-images 1000
```

### 2. Train the Model
Train with the full hybrid loss (`L1 + 0.05 * IdentityLoss`):

```bash
python train.py --data-dir data/processed --epochs 30 --batch-size 16 --lr 2e-4 --lambda-id 0.05
```

Run an **L1-only ablation** baseline:

```bash
python train.py --data-dir data/processed --epochs 30 --lambda-id 0.0 --checkpoint-dir outputs/ablation_l1
```

### 3. Evaluate on the Held-Out Test Split
```bash
python evaluate.py --checkpoint outputs/checkpoints/unet_best.pth --data-dir data/processed --split test --save-grid outputs/test_grid.png
```

Test generalization on an external portrait image:
```bash
python evaluate.py --checkpoint outputs/checkpoints/unet_best.pth --external-image path/to/portrait.jpg --save-grid outputs/external_result.png
```

### 4. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## License

This project is released under the [MIT License](LICENSE).
