#!/usr/bin/env python3
"""Clone the LackeyCCG Star Trek 1E repo and extract card images + metadata."""

import csv
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/lackeyccg-stccg/startrek1e.git"
CLONE_DIR = Path("vendor/startrek1e")
IMAGE_DIR = Path("cards/images")
METADATA_DIR = Path("cards/metadata")

TSV_COLUMNS = [
    "name", "set", "image_file", "release", "info", "property", "uniqueness",
    "type", "mission_dilemma_type", "affiliation", "class_", "int_rng",
    "cun_wpn", "str_shd", "points", "region", "quadrant", "span", "icons",
    "staff", "characteristics", "requires", "persona", "command", "reports",
    "names", "text",
]


def clone_repo():
    """Clone or update the LackeyCCG repo."""
    if (CLONE_DIR / ".git").exists():
        print("Repo already cloned, pulling latest...")
        subprocess.run(["git", "-C", str(CLONE_DIR), "pull"], check=True)
    else:
        print(f"Cloning {REPO_URL}...")
        CLONE_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(CLONE_DIR)], check=True)
    print("Repo ready.")


def copy_images():
    """Copy card images from cloned repo to our images directory."""
    src = CLONE_DIR / "sets" / "setimages" / "general"
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    images = list(src.glob("*.jpg"))
    print(f"Copying {len(images)} card images...")

    for img in images:
        dest = IMAGE_DIR / img.name
        if not dest.exists():
            shutil.copy2(img, dest)

    final_count = len(list(IMAGE_DIR.glob("*.jpg")))
    print(f"{final_count} card images in {IMAGE_DIR}")


def parse_tsv(path):
    """Parse a LackeyCCG TSV file into a list of card dicts."""
    print(f"Parsing {path.name}...")
    text = path.read_text(encoding="utf-8", errors="replace")

    reader = csv.reader(io.StringIO(text), delimiter="\t")
    next(reader)  # skip header

    cards = []
    for row in reader:
        if len(row) < len(TSV_COLUMNS):
            row.extend([""] * (len(TSV_COLUMNS) - len(row)))
        card = {}
        for i, col in enumerate(TSV_COLUMNS):
            card[col] = row[i].strip() if i < len(row) else ""
        cards.append(card)
    return cards


def build_metadata():
    """Parse Physical.txt and Virtual.txt, build unified cards.json."""
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    physical = parse_tsv(CLONE_DIR / "sets" / "Physical.txt")
    virtual = parse_tsv(CLONE_DIR / "sets" / "Virtual.txt")

    all_cards = physical + virtual
    print(f"Total cards: {len(all_cards)} ({len(physical)} physical, {len(virtual)} virtual)")

    # Build lookup by image filename (without extension)
    # Some cards have comma-separated image keys (e.g. mission front/back)
    by_image = {}
    for card in all_cards:
        img_field = card["image_file"].lower()
        if img_field:
            for img_key in img_field.split(","):
                img_key = img_key.strip()
                if img_key:
                    by_image[img_key] = card

    metadata = {
        "cards": all_cards,
        "by_image": by_image,
    }

    out = METADATA_DIR / "cards.json"
    out.write_text(json.dumps(metadata, indent=2))
    print(f"Wrote {out} ({len(by_image)} cards with image refs)")
    return metadata


def main():
    clone_repo()
    copy_images()
    build_metadata()
    print("\nDone! Card images and metadata are ready.")


if __name__ == "__main__":
    main()
