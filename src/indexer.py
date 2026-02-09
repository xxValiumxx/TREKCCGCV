#!/usr/bin/env python3
"""Build a CLIP embedding index of all card images for fast matching."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

LACKEY_IMAGE_DIR = Path("cards/images")
SETS_DIR = Path("cards/sets")
INDEX_PATH = Path("cards/clip_index.npz")

MODEL_NAME = "openai/clip-vit-base-patch16"
BATCH_SIZE = 64
ROTATIONS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]
ROTATION_SUFFIXES = ["", "_r90", "_r180", "_r270"]


def _collect_images():
    """Collect all images to index: set images (primary) + Lackey-only (fallback).

    Returns list of (image_path, card_key) where card_key is:
    - "SetName/stem" for set images (e.g. "Premiere/investigateanomaly")
    - "stem" for Lackey-only images (e.g. "investigateanomaly")
    """
    images = []
    indexed_stems = set()

    # Primary: bordered set images with set-aware keys
    if SETS_DIR.exists():
        for set_dir in sorted(d for d in SETS_DIR.iterdir() if d.is_dir()):
            set_name = set_dir.name
            for img_path in sorted(set_dir.glob("*.jpg")):
                card_key = f"{set_name}/{img_path.stem}"
                images.append((img_path, card_key))
                indexed_stems.add(img_path.stem)

    # Fallback: Lackey borderless images not covered by any set
    if LACKEY_IMAGE_DIR.exists():
        lackey_only = 0
        for img_path in sorted(LACKEY_IMAGE_DIR.glob("*.jpg")):
            if img_path.stem not in indexed_stems:
                images.append((img_path, img_path.stem))
                lackey_only += 1
        print(f"  Lackey-only images (no set match): {lackey_only}")

    return images


def build_index():
    """Build CLIP embedding index from set + Lackey images with rotation augmentation."""
    images = _collect_images()
    if not images:
        print(f"No images found. Run download_lackey.py and extract_sets.py first.")
        sys.exit(1)

    total = len(images) * len(ROTATIONS)
    print(f"Indexing {len(images)} images × {len(ROTATIONS)} rotations = {total} embeddings")

    print(f"Loading CLIP model ({MODEL_NAME})...")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = CLIPModel.from_pretrained(MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = model.to(device)
    model.eval()
    print(f"Model loaded on {device}")

    all_embeddings = []
    all_keys = []
    batch_imgs = []
    batch_keys = []
    start = time.time()
    processed = 0

    for img_path, card_key in images:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        for rot_code, rot_suffix in zip(ROTATIONS, ROTATION_SUFFIXES):
            if rot_code is not None:
                rotated = cv2.rotate(img_bgr, rot_code)
            else:
                rotated = img_bgr
            pil_img = Image.fromarray(cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB))

            batch_imgs.append(pil_img)
            batch_keys.append(f"{card_key}{rot_suffix}")

            if len(batch_imgs) >= BATCH_SIZE:
                inputs = processor(images=batch_imgs, return_tensors="pt").to(device)
                with torch.no_grad():
                    embs = model.get_image_features(**inputs)
                embs = embs.cpu().numpy()
                embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
                all_embeddings.append(embs)
                all_keys.extend(batch_keys)
                processed += len(batch_imgs)
                batch_imgs = []
                batch_keys = []

                if processed % 1000 < BATCH_SIZE:
                    elapsed = time.time() - start
                    rate = processed / elapsed
                    print(f"  {processed}/{total} ({rate:.0f} embeddings/sec)")

    # Final batch
    if batch_imgs:
        inputs = processor(images=batch_imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            embs = model.get_image_features(**inputs)
        embs = embs.cpu().numpy()
        embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
        all_embeddings.append(embs)
        all_keys.extend(batch_keys)
        processed += len(batch_imgs)

    all_embeddings = np.vstack(all_embeddings).astype(np.float32)
    elapsed = time.time() - start
    print(f"\nGenerated {processed} embeddings in {elapsed:.1f}s ({processed / elapsed:.0f}/sec)")

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INDEX_PATH, embeddings=all_embeddings, keys=np.array(all_keys))
    size_mb = INDEX_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved index to {INDEX_PATH} ({size_mb:.1f} MB)")


def load_index():
    """Load pre-built CLIP embedding index.

    Returns (embeddings, keys) where embeddings is (N, 512) float32 array.
    """
    data = np.load(INDEX_PATH, allow_pickle=False)
    return data["embeddings"], data["keys"]


if __name__ == "__main__":
    build_index()
