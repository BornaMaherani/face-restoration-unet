"""Face detection and eye-based affine alignment preprocessing using MTCNN."""

from __future__ import annotations

import argparse
import os
from typing import Optional

import cv2
from facenet_pytorch import MTCNN
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")


def align_face(image: Image.Image, landmarks: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Rotate an image so the left and right eye landmarks are horizontally aligned."""
    if landmarks is None:
        return None

    left_eye = landmarks[0]
    right_eye = landmarks[1]
    dy = float(right_eye[1] - left_eye[1])
    dx = float(right_eye[0] - left_eye[0])
    angle = float(np.degrees(np.arctan2(dy, dx)))
    eye_center = (
        float((left_eye[0] + right_eye[0]) / 2.0),
        float((left_eye[1] + right_eye[1]) / 2.0),
    )

    img_np = np.array(image)
    h, w = img_np.shape[:2]
    rot_mat = cv2.getRotationMatrix2D(eye_center, angle, scale=1.0)
    return cv2.warpAffine(img_np, rot_mat, (w, h), flags=cv2.INTER_CUBIC)


def preprocess_directory(
    raw_dir: str,
    output_dir: str,
    image_size: int = 128,
    max_images: Optional[int] = 1000,
) -> int:
    """Detect, align, crop, and save faces from raw_dir into output_dir."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running face alignment on device: {device}")

    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_dir}. "
            "Place raw face images (e.g., CelebA) inside this folder."
        )

    os.makedirs(output_dir, exist_ok=True)

    mtcnn = MTCNN(
        image_size=image_size,
        margin=20,
        min_face_size=40,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=False,
        device=device,
    )

    all_files = sorted(
        f for f in os.listdir(raw_dir) if f.lower().endswith(VALID_EXTENSIONS)
    )
    if not all_files:
        raise RuntimeError(f"No image files found in {raw_dir}.")

    selected_files = all_files[:max_images] if max_images is not None else all_files
    print(f"Processing {len(selected_files)} images from {raw_dir}...")

    success_count = 0
    for file_name in tqdm(selected_files, desc="Aligning faces"):
        try:
            img_path = os.path.join(raw_dir, file_name)
            img = Image.open(img_path).convert("RGB")
            boxes, _, landmarks = mtcnn.detect(img, landmarks=True)
            if boxes is not None and landmarks is not None:
                aligned_np = align_face(img, landmarks[0])
                if aligned_np is None:
                    continue
                aligned_pil = Image.fromarray(aligned_np)
                face_tensor = mtcnn(aligned_pil)
                if face_tensor is not None:
                    save_path = os.path.join(output_dir, file_name)
                    face_img = (
                        face_tensor.permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
                    )
                    Image.fromarray(face_img).save(save_path)
                    success_count += 1
        except Exception:
            continue

    print(f"Done. Successfully aligned and saved {success_count} faces to {output_dir}.")
    return success_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Align and crop face images using MTCNN.")
    parser.add_argument("--raw-dir", type=str, default="data/celeba/raw")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=1000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_directory(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        max_images=args.max_images,
    )
