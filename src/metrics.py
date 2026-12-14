"""Quantitative image-quality and biometric-identity evaluation metrics."""

from __future__ import annotations

from typing import Optional, Tuple

from facenet_pytorch import InceptionResnetV1
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
import torch
import torch.nn.functional as F

from src.loss import standardize_for_facenet


def compute_psnr(target_np: np.ndarray, pred_np: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) for images in [0, 1]."""
    return float(psnr_metric(target_np, pred_np, data_range=1.0))


def compute_ssim(target_np: np.ndarray, pred_np: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) for HxWxC RGB images in [0, 1]."""
    return float(ssim_metric(target_np, pred_np, data_range=1.0, channel_axis=2))


class IdentityMetric:
    """Computes cosine distance between VGGFace2 face embeddings."""

    def __init__(self, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    @torch.no_grad()
    def cosine_distance(
        self, img_tensor1: torch.Tensor, img_tensor2: torch.Tensor
    ) -> float:
        """Return 1 - cosine_similarity in [0, 2] (0 indicates identical embeddings)."""
        t1 = standardize_for_facenet(img_tensor1.unsqueeze(0).to(self.device))
        t2 = standardize_for_facenet(img_tensor2.unsqueeze(0).to(self.device))
        emb1 = self.model(t1)
        emb2 = self.model(t2)
        dist = 1.0 - F.cosine_similarity(emb1, emb2)
        return float(dist.item())


def compute_all_metrics(
    target_tensor: torch.Tensor,
    pred_tensor: torch.Tensor,
    identity_metric: Optional[IdentityMetric] = None,
) -> Tuple[float, float, Optional[float]]:
    """Compute (PSNR, SSIM, embedding_distance) for (C, H, W) tensors in [0, 1]."""
    target_np = target_tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    pred_np = pred_tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()

    psnr = compute_psnr(target_np, pred_np)
    ssim = compute_ssim(target_np, pred_np)
    emb_dist = (
        identity_metric.cosine_distance(target_tensor, pred_tensor)
        if identity_metric is not None
        else None
    )
    return psnr, ssim, emb_dist
