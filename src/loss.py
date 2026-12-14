"""Loss functions for pixel-level restoration and biometric identity preservation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1


def standardize_for_facenet(img: torch.Tensor) -> torch.Tensor:
    """Resize a [0, 1] RGB batch to 160x160 and standardize to [-1, 1] for FaceNet."""
    resized = F.interpolate(img, size=(160, 160), mode="bilinear", align_corners=False)
    return (resized - 0.5) / 0.5


class RestorationLoss(nn.Module):
    """Pixel-wise L1 reconstruction loss (encourages sharper edges than L2)."""

    def __init__(self) -> None:
        super().__init__()
        self.l1_loss = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.l1_loss(pred, target)


class IdentityLoss(nn.Module):
    """Perceptual identity-preserving loss via frozen InceptionResnetV1 (VGGFace2).

    Computes 1 - cosine_similarity between face embeddings of restored and
    ground-truth faces so biometric identity is preserved during restoration.
    """

    def __init__(self, device: torch.device | str) -> None:
        super().__init__()
        self.face_model = InceptionResnetV1(pretrained="vggface2").eval().to(device)
        self.cosine_loss = nn.CosineEmbeddingLoss()

        for param in self.face_model.parameters():
            param.requires_grad = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_std = standardize_for_facenet(pred)
        target_std = standardize_for_facenet(target)

        pred_emb = self.face_model(pred_std)
        with torch.no_grad():
            target_emb = self.face_model(target_std)

        target_label = torch.ones(pred.shape[0], device=pred.device)
        return self.cosine_loss(pred_emb, target_emb, target_label)


class HybridRestorationLoss(nn.Module):
    """Weighted combination of L1 pixel loss and optional VGGFace2 identity loss.

    L_total = L_L1 + lambda_id * L_identity
    """

    def __init__(
        self,
        device: torch.device | str,
        lambda_id: float = 0.05,
    ) -> None:
        super().__init__()
        self.lambda_id = lambda_id
        self.pixel_loss = RestorationLoss().to(device)
        self.identity_loss = IdentityLoss(device) if lambda_id > 0.0 else None

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_pix = self.pixel_loss(pred, target)
        if self.identity_loss is not None:
            l_id = self.identity_loss(pred, target)
        else:
            l_id = torch.zeros((), device=pred.device, dtype=pred.dtype)

        total = l_pix + self.lambda_id * l_id
        return total, l_pix, l_id
