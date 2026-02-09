#!/usr/bin/env python3
"""Build a feature index of all card images for fast matching."""

import pickle
import sys
import time
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

IMAGE_DIR = Path("cards/images")
INDEX_PATH = Path("cards/index.pkl")

# ORB detector settings
ORB_FEATURES = 500


def compute_phash(img_path):
    """Compute perceptual hash for a card image."""
    img = Image.open(img_path)
    return imagehash.phash(img)


def compute_orb(img_path):
    """Compute ORB keypoints and descriptors for a card image."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    keypoints, descriptors = orb.detectAndCompute(img, None)
    # Convert keypoints to serializable format
    kp_data = [(kp.pt, kp.size, kp.angle, kp.response, kp.octave) for kp in keypoints] if keypoints else []
    return kp_data, descriptors


def build_index():
    """Build feature index from all card images."""
    images = sorted(IMAGE_DIR.glob("*.jpg"))
    if not images:
        print(f"No images found in {IMAGE_DIR}. Run download_lackey.py first.")
        sys.exit(1)

    print(f"Indexing {len(images)} card images...")
    start = time.time()

    index = {}
    failed = 0

    for i, img_path in enumerate(images):
        key = img_path.stem  # filename without extension

        try:
            phash = compute_phash(img_path)
            kp_data, descriptors = compute_orb(img_path)

            index[key] = {
                "phash": phash,
                "orb_keypoints": kp_data,
                "orb_descriptors": descriptors,
            }
        except Exception as e:
            print(f"  Failed to index {img_path.name}: {e}", file=sys.stderr)
            failed += 1

        if (i + 1) % 500 == 0 or (i + 1) == len(images):
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            print(f"  {i + 1}/{len(images)} ({rate:.0f} cards/sec)")

    elapsed = time.time() - start
    print(f"\nIndexed {len(index)} cards in {elapsed:.1f}s ({failed} failed)")

    # Save index
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX_PATH, "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = INDEX_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved index to {INDEX_PATH} ({size_mb:.1f} MB)")


def load_index():
    """Load the pre-built feature index."""
    with open(INDEX_PATH, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    build_index()
