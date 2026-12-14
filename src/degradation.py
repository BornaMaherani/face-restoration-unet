"""On-the-fly synthetic image degradation pipeline for face restoration."""

from __future__ import annotations

import math
import random
from typing import Optional, Sequence

import torch
import torch.nn.functional as F


def get_motion_blur_kernel(kernel_size: int, angle: float) -> torch.Tensor:
    """Create a normalized linear motion-blur kernel at a given angle in degrees."""
    if kernel_size % 2 == 0 or kernel_size < 3:
        raise ValueError("kernel_size must be an odd integer >= 3.")

    kernel = torch.zeros((kernel_size, kernel_size), dtype=torch.float32)
    center = kernel_size // 2
    angle_rad = math.radians(angle)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    for i in range(kernel_size):
        offset = i - center
        x = int(round(center + offset * cos_a))
        y = int(round(center + offset * sin_a))
        if 0 <= x < kernel_size and 0 <= y < kernel_size:
            kernel[y, x] = 1.0

    total = kernel.sum()
    if total == 0:
        kernel[center, center] = 1.0
        total = 1.0
    return kernel / total


def apply_motion_blur(
    img_tensor: torch.Tensor,
    kernel_size: int = 5,
    angle: Optional[float] = None,
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    """Apply directional linear motion blur to a (C, H, W) tensor in [0, 1]."""
    rand_src = rng if rng is not None else random
    if angle is None:
        angle = rand_src.uniform(0.0, 180.0)

    channels = img_tensor.shape[0]
    kernel = get_motion_blur_kernel(kernel_size, angle).to(
        device=img_tensor.device, dtype=img_tensor.dtype
    )
    kernel = kernel.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)

    blurred = F.conv2d(
        img_tensor.unsqueeze(0), kernel, padding=kernel_size // 2, groups=channels
    )
    return torch.clamp(blurred.squeeze(0), 0.0, 1.0)


def apply_downsampling(
    img_tensor: torch.Tensor,
    scale_factors: Sequence[float] = (1.5, 2.0, 2.5),
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    """Simulate low-resolution degradation via bilinear down- and up-sampling."""
    rand_src = rng if rng is not None else random
    scale = rand_src.choice(list(scale_factors))
    _, h, w = img_tensor.shape
    new_h = max(1, int(round(h / scale)))
    new_w = max(1, int(round(w / scale)))

    downsampled = F.interpolate(
        img_tensor.unsqueeze(0),
        size=(new_h, new_w),
        mode="bilinear",
        align_corners=False,
    )
    upsampled = F.interpolate(
        downsampled, size=(h, w), mode="bilinear", align_corners=False
    )
    return torch.clamp(upsampled.squeeze(0), 0.0, 1.0)


def apply_gaussian_noise(
    img_tensor: torch.Tensor,
    min_std: float = 0.05,
    max_std: float = 0.25,
    rng: Optional[random.Random] = None,
    torch_generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Add zero-mean Gaussian noise to a (C, H, W) tensor in [0, 1]."""
    rand_src = rng if rng is not None else random
    std = rand_src.uniform(min_std, max_std)
    noise = (
        torch.randn(
            img_tensor.shape,
            dtype=img_tensor.dtype,
            device=img_tensor.device,
            generator=torch_generator,
        )
        * std
    )
    return torch.clamp(img_tensor + noise, 0.0, 1.0)


def apply_degradation(
    img_tensor: torch.Tensor,
    mode: str = "random",
    rng: Optional[random.Random] = None,
    torch_generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Apply a degradation operator to a clean face tensor in [0, 1].

    Args:
        img_tensor: Clean RGB tensor of shape (C, H, W).
        mode: One of {'random', 'downsampling', 'gaussian_noise', 'motion_blur'}.
        rng: Optional Python random.Random instance for deterministic evaluation.
        torch_generator: Optional torch.Generator for deterministic noise sampling.
    """
    rand_src = rng if rng is not None else random

    if mode == "random":
        mode = rand_src.choice(["downsampling", "gaussian_noise", "motion_blur"])

    if mode == "downsampling":
        return apply_downsampling(img_tensor, rng=rng)
    if mode == "gaussian_noise":
        return apply_gaussian_noise(
            img_tensor, rng=rng, torch_generator=torch_generator
        )
    if mode == "motion_blur":
        return apply_motion_blur(img_tensor, rng=rng)

    raise ValueError(
        f"Unsupported degradation mode '{mode}'. "
        "Choose from 'random', 'downsampling', 'gaussian_noise', 'motion_blur'."
    )
