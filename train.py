"""Training entrypoint for identity-preserving U-Net face restoration."""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import FaceDataset, create_data_splits
from src.loss import HybridRestorationLoss
from src.model import UNet


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_epoch(
    model: UNet,
    loader: DataLoader,
    criterion: HybridRestorationLoss,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_pix = 0.0
    total_id = 0.0

    with torch.no_grad():
        for degraded, clean in loader:
            degraded = degraded.to(device)
            clean = clean.to(device)
            restored = model(degraded)
            loss, l_pix, l_id = criterion(restored, clean)
            total_loss += loss.item()
            total_pix += l_pix.item()
            total_id += l_id.item()

    n_batches = max(1, len(loader))
    return total_loss / n_batches, total_pix / n_batches, total_id / n_batches


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    splits = create_data_splits(
        args.data_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(
        f"Dataset splits -> train: {len(splits['train'])}, "
        f"val: {len(splits['val'])}, test: {len(splits['test'])}"
    )

    train_dataset = FaceDataset(
        args.data_dir,
        image_files=splits["train"],
        image_size=args.image_size,
        is_train=True,
        degradation_mode=args.degradation,
    )
    val_dataset = FaceDataset(
        args.data_dir,
        image_files=splits["val"],
        image_size=args.image_size,
        is_train=False,
        degradation_mode=args.degradation,
        eval_seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = UNet(in_channels=3, out_channels=3, use_sigmoid=not args.no_sigmoid).to(device)
    print(f"U-Net trainable parameters: {model.count_parameters():,}")

    if args.resume and os.path.isfile(args.resume):
        print(f"Loading pretrained weights from {args.resume}...")
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state)

    criterion = HybridRestorationLoss(device=device, lambda_id=args.lambda_id)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_pix = 0.0
        running_id = 0.0

        loop = tqdm(train_loader, desc=f"Epoch [{epoch}/{args.epochs}]", leave=True)
        for degraded, clean in loop:
            degraded = degraded.to(device)
            clean = clean.to(device)

            restored = model(degraded)
            loss, l_pix, l_id = criterion(restored, clean)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_pix += l_pix.item()
            running_id += l_id.item()
            loop.set_postfix(
                total=f"{loss.item():.4f}",
                l1=f"{l_pix.item():.4f}",
                id=f"{l_id.item():.4f}",
            )

        n_batches = max(1, len(train_loader))
        train_loss = running_loss / n_batches
        val_loss, val_pix, val_id = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} (L1: {val_pix:.4f}, ID: {val_id:.4f})"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(args.checkpoint_dir, "unet_best.pth")
            torch.save(model.state_dict(), best_path)

        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(args.checkpoint_dir, f"unet_epoch_{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)

    final_path = os.path.join(args.checkpoint_dir, "unet_last.pth")
    torch.save(model.state_dict(), final_path)
    print(f"Training complete. Best val loss: {best_val_loss:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train U-Net for identity-preserving face restoration."
    )
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--checkpoint-dir", type=str, default="outputs/checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--lambda-id",
        type=float,
        default=0.05,
        help="Weight on VGGFace2 identity loss (set to 0.0 for L1-only ablation).",
    )
    parser.add_argument(
        "--degradation",
        type=str,
        default="random",
        choices=["random", "downsampling", "gaussian_noise", "motion_blur"],
    )
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-sigmoid",
        action="store_true",
        help="Disable final Sigmoid layer (for loading legacy unclamped checkpoints).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
