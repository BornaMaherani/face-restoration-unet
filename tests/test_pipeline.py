"""Unit tests for model architecture, degradations, splits, losses, and metrics."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from src.dataset import FaceDataset, create_data_splits
from src.degradation import apply_degradation, get_motion_blur_kernel
from src.loss import RestorationLoss, standardize_for_facenet
from src.metrics import compute_all_metrics
from src.model import UNet


class TestFaceRestorationPipeline(unittest.TestCase):
    def test_unet_output_shape_and_range(self) -> None:
        model = UNet(in_channels=3, out_channels=3, base_channels=16, use_sigmoid=True)
        x = torch.rand(2, 3, 128, 128)
        y = model(x)
        self.assertEqual(y.shape, x.shape)
        self.assertGreaterEqual(float(y.min()), 0.0)
        self.assertLessEqual(float(y.max()), 1.0)
        self.assertGreater(model.count_parameters(), 0)

    def test_all_degradation_modes(self) -> None:
        img = torch.rand(3, 128, 128)
        for mode in ("downsampling", "gaussian_noise", "motion_blur", "random"):
            out = apply_degradation(img, mode=mode)
            self.assertEqual(out.shape, img.shape)
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)

    def test_motion_blur_kernel_normalized(self) -> None:
        kernel = get_motion_blur_kernel(kernel_size=5, angle=45.0)
        self.assertEqual(kernel.shape, (5, 5))
        self.assertAlmostEqual(float(kernel.sum()), 1.0, places=5)

    def test_disjoint_deterministic_splits_and_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(20):
                arr = np.full((64, 64, 3), i * 10, dtype=np.uint8)
                Image.fromarray(arr).save(os.path.join(tmpdir, f"{i:04d}.png"))

            splits_a = create_data_splits(tmpdir, train_ratio=0.7, val_ratio=0.15, seed=123)
            splits_b = create_data_splits(tmpdir, train_ratio=0.7, val_ratio=0.15, seed=123)
            self.assertEqual(splits_a, splits_b)

            train_set = set(splits_a["train"])
            val_set = set(splits_a["val"])
            test_set = set(splits_a["test"])
            self.assertTrue(train_set.isdisjoint(val_set))
            self.assertTrue(train_set.isdisjoint(test_set))
            self.assertTrue(val_set.isdisjoint(test_set))
            self.assertEqual(len(train_set) + len(val_set) + len(test_set), 20)

            eval_ds = FaceDataset(
                tmpdir, image_files=splits_a["test"], image_size=128, is_train=False, eval_seed=7
            )
            inp1, tgt1 = eval_ds[0]
            inp2, tgt2 = eval_ds[0]
            self.assertEqual(inp1.shape, (3, 128, 128))
            self.assertTrue(torch.allclose(inp1, inp2))
            self.assertTrue(torch.allclose(tgt1, tgt2))

    def test_losses_standardization_and_metrics(self) -> None:
        clean = torch.rand(3, 128, 128)
        noisy = torch.clamp(clean + 0.05 * torch.randn_like(clean), 0.0, 1.0)

        l1 = RestorationLoss()(noisy.unsqueeze(0), clean.unsqueeze(0))
        self.assertGreater(float(l1), 0.0)

        std_batch = standardize_for_facenet(clean.unsqueeze(0))
        self.assertEqual(std_batch.shape, (1, 3, 160, 160))
        self.assertGreaterEqual(float(std_batch.min()), -1.01)
        self.assertLessEqual(float(std_batch.max()), 1.01)

        psnr, ssim, emb_dist = compute_all_metrics(clean, noisy, identity_metric=None)
        self.assertGreater(psnr, 15.0)
        self.assertGreater(ssim, 0.5)
        self.assertIsNone(emb_dist)


if __name__ == "__main__":
    unittest.main()
