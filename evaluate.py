"""Evaluation and inference script on the held-out test split or external images."""

from __future__ import annotations

import argparse
import os
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
from tqdm import tqdm

from src.dataset import FaceDataset, create_data_splits
from src.degradation import apply_degradation
from src.metrics import IdentityMetric, compute_all_metrics
from src.model import UNet


def evaluate_split(
    model: UNet,
    dataset: FaceDataset,
    device: torch.device,
    identity_metric: Optional[IdentityMetric],
    max_samples: Optional[int] = None,
    save_grid: Optional[str] = None,
    grid_rows: int = 3,
) -> dict[str, float]:
    """Evaluate a trained model across the held-out dataset split."""
    model.eval()
    n_samples = len(dataset) if max_samples is None else min(len(dataset), max_samples)

    psnr_scores: List[float] = []
    ssim_scores: List[float] = []
    emb_dists: List[float] = []
    vis_triplets = []

    with torch.no_grad():
        for idx in tqdm(range(n_samples), desc="Evaluating"):
            degraded, clean = dataset[idx]
            restored = (
                model(degraded.unsqueeze(0).to(device))
                .squeeze(0)
                .cpu()
                .clamp(0.0, 1.0)
            )
            psnr, ssim, emb_dist = compute_all_metrics(
                clean, restored, identity_metric=identity_metric
            )
            psnr_scores.append(psnr)
            ssim_scores.append(ssim)
            if emb_dist is not None:
                emb_dists.append(emb_dist)

            if len(vis_triplets) < grid_rows:
                vis_triplets.append((degraded, restored, clean, psnr, ssim, emb_dist))

    results = {
        "num_samples": float(n_samples),
        "psnr_mean": float(np.mean(psnr_scores)),
        "psnr_std": float(np.std(psnr_scores)),
        "ssim_mean": float(np.mean(ssim_scores)),
        "ssim_std": float(np.std(ssim_scores)),
    }
    if emb_dists:
        results["emb_dist_mean"] = float(np.mean(emb_dists))
        results["emb_dist_std"] = float(np.std(emb_dists))

    print("\n" + "=" * 54)
    print(f"Held-out Evaluation Results (N = {n_samples})")
    print(f"  PSNR (dB)        : {results['psnr_mean']:.2f} +/- {results['psnr_std']:.2f}")
    print(f"  SSIM             : {results['ssim_mean']:.4f} +/- {results['ssim_std']:.4f}")
    if emb_dists:
        print(
            f"  Embedding Dist.  : {results['emb_dist_mean']:.4f} "
            f"+/- {results['emb_dist_std']:.4f}"
        )
    print("=" * 54 + "\n")

    if save_grid and vis_triplets:
        os.makedirs(os.path.dirname(save_grid) or ".", exist_ok=True)
        rows = len(vis_triplets)
        fig, axes = plt.subplots(rows, 3, figsize=(11, 3.6 * rows))
        if rows == 1:
            axes = np.expand_dims(axes, axis=0)

        for r, (deg, res, gt, psnr, ssim, dist) in enumerate(vis_triplets):
            axes[r, 0].imshow(deg.permute(1, 2, 0).numpy())
            axes[r, 0].set_title("Degraded Input")
            axes[r, 1].imshow(res.permute(1, 2, 0).numpy())
            subtitle = f"Dist: {dist:.4f}" if dist is not None else ""
            axes[r, 1].set_title(f"Restored ({subtitle})".strip())
            axes[r, 2].imshow(gt.permute(1, 2, 0).numpy())
            axes[r, 2].set_title(f"Ground Truth (PSNR: {psnr:.2f} | SSIM: {ssim:.3f})")
            for c in range(3):
                axes[r, c].axis("off")

        plt.tight_layout()
        plt.savefig(save_grid, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved qualitative comparison grid to {save_grid}")

    return results


def evaluate_external_image(
    model: UNet,
    image_path: str,
    device: torch.device,
    identity_metric: Optional[IdentityMetric],
    image_size: int = 128,
    degradation_mode: str = "random",
    save_path: Optional[str] = None,
) -> None:
    """Run synthetic degradation and restoration on an external face image."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"External image not found: {image_path}")

    model.eval()
    img = Image.open(image_path).convert("RGB")
    clean = T.Compose([T.Resize((image_size, image_size)), T.ToTensor()])(img)
    degraded = apply_degradation(clean, mode=degradation_mode)

    with torch.no_grad():
        restored = (
            model(degraded.unsqueeze(0).to(device)).squeeze(0).cpu().clamp(0.0, 1.0)
        )

    psnr, ssim, emb_dist = compute_all_metrics(
        clean, restored, identity_metric=identity_metric
    )
    print(f"External image '{image_path}' -> PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}", end="")
    if emb_dist is not None:
        print(f" | Emb Dist: {emb_dist:.4f}")
    else:
        print()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
        axes[0].imshow(degraded.permute(1, 2, 0).numpy())
        axes[0].set_title("Degraded Input")
        axes[1].imshow(restored.permute(1, 2, 0).numpy())
        axes[1].set_title("Restored Output")
        axes[2].imshow(clean.permute(1, 2, 0).numpy())
        axes[2].set_title(f"Original (PSNR: {psnr:.2f} dB)")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved external comparison to {save_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate U-Net face restoration model.")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/unet_best.pth")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument(
        "--degradation",
        type=str,
        default="random",
        choices=["random", "downsampling", "gaussian_noise", "motion_blur"],
    )
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-grid", type=str, default="outputs/eval_grid.png")
    parser.add_argument("--external-image", type=str, default=None)
    parser.add_argument("--skip-identity", action="store_true")
    parser.add_argument("--no-sigmoid", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model = UNet(in_channels=3, out_channels=3, use_sigmoid=not args.no_sigmoid).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    id_metric = None if args.skip_identity else IdentityMetric(device)

    if args.external_image:
        evaluate_external_image(
            model=model,
            image_path=args.external_image,
            device=device,
            identity_metric=id_metric,
            image_size=args.image_size,
            degradation_mode=args.degradation,
            save_path=args.save_grid,
        )
    else:
        splits = create_data_splits(
            args.data_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        eval_ds = FaceDataset(
            args.data_dir,
            image_files=splits[args.split],
            image_size=args.image_size,
            is_train=False,
            degradation_mode=args.degradation,
            eval_seed=args.seed,
        )
        evaluate_split(
            model=model,
            dataset=eval_ds,
            device=device,
            identity_metric=id_metric,
            max_samples=args.max_samples,
            save_grid=args.save_grid,
        )
