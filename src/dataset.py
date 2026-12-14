"""Dataset and leak-free train/validation/test split utilities."""

from __future__ import annotations

import os
import random
from typing import Dict, List, Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from src.degradation import apply_degradation

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")


def create_data_splits(
    root_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Deterministically partition image filenames into disjoint train/val/test splits.

    Args:
        root_dir: Directory containing aligned face images.
        train_ratio: Fraction of images assigned to the training split.
        val_ratio: Fraction of images assigned to the validation split.
        seed: Random seed for reproducible shuffling.

    Returns:
        Dictionary with keys 'train', 'val', and 'test' mapping to lists of filenames.
    """
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Processed dataset directory not found: {root_dir}")
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1.0:
        raise ValueError("Require train_ratio > 0, val_ratio >= 0, and train_ratio + val_ratio < 1.0.")

    files = sorted(
        f for f in os.listdir(root_dir) if f.lower().endswith(VALID_EXTENSIONS)
    )
    if len(files) < 3:
        raise ValueError(f"Need at least 3 images to create splits, found {len(files)}.")

    rng = random.Random(seed)
    shuffled = list(files)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio)) if val_ratio > 0 else 0
    if n_train + n_val >= n_total:
        n_train = n_total - 2
        n_val = 1

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


class FaceDataset(Dataset):
    """PyTorch Dataset yielding (degraded_image, clean_image) pairs in [0, 1].

    Args:
        root_dir: Directory containing aligned face images.
        image_files: Explicit list of filenames for this split (prevents data leakage).
        image_size: Spatial resolution (height = width = image_size).
        is_train: Enables geometric/photometric augmentation and stochastic degradation.
        degradation_mode: 'random', 'downsampling', 'gaussian_noise', or 'motion_blur'.
        eval_seed: Base seed used for deterministic degradation when is_train=False.
    """

    def __init__(
        self,
        root_dir: str,
        image_files: Optional[List[str]] = None,
        image_size: int = 128,
        is_train: bool = True,
        degradation_mode: str = "random",
        eval_seed: int = 42,
    ) -> None:
        self.root_dir = root_dir
        if image_files is None:
            self.image_files = sorted(
                f for f in os.listdir(root_dir) if f.lower().endswith(VALID_EXTENSIONS)
            )
        else:
            self.image_files = list(image_files)

        self.image_size = image_size
        self.is_train = is_train
        self.degradation_mode = degradation_mode
        self.eval_seed = eval_seed

        self.color_jitter = T.ColorJitter(brightness=0.2, contrast=0.2)
        self.to_tensor = T.Compose(
            [
                T.Resize((self.image_size, self.image_size)),
                T.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = os.path.join(self.root_dir, self.image_files[idx])
        image = Image.open(img_path).convert("RGB")

        if self.is_train:
            if random.random() > 0.5:
                image = TF.hflip(image)
            angle = random.uniform(-10.0, 10.0)
            image = TF.rotate(image, angle)
            image = self.color_jitter(image)

        target_img = self.to_tensor(image)

        if self.is_train:
            input_img = apply_degradation(target_img, mode=self.degradation_mode)
        else:
            sample_seed = self.eval_seed + idx
            rng = random.Random(sample_seed)
            torch_gen = torch.Generator().manual_seed(sample_seed)
            input_img = apply_degradation(
                target_img,
                mode=self.degradation_mode,
                rng=rng,
                torch_generator=torch_gen,
            )

        return input_img, target_img
