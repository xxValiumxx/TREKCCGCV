#!/usr/bin/env python3
"""Extract bordered card images from set ZIPs and build set-aware metadata."""

import json
import re
import zipfile
from pathlib import Path

from PIL import Image

CARDS_DIR = Path("cards")
SETS_DIR = CARDS_DIR / "sets"
METADATA_DIR = CARDS_DIR / "metadata"
LACKEY_METADATA = METADATA_DIR / "cards.json"

# Map Lackey release codes to ZIP set names
RELEASE_TO_SET = {
    "premiere": "Premiere",
    "au": "Alternate Universe",
    "qc": "Q Continuum",
    "ha": "Holodeck Adventures",
    "fc": "First Contact",
    "dom": "The Dominion",
    "borg": "The Borg",
    "roa": "Rules of Acquisition",
    "ds9": "Deep Space 9",
    "mm": "Mirror Mirror",
    "voy": "Voyager",
    "twt": "The Trouble With Tribbles",
    "bog": "Blaze of Glory",
    "agt": "All Good Things",
    "tmp": "The Motion Pictures",
    "efc": "Enhanced First Contact",
    "ep": "Enhanced Premiere",
    "faj": "Fajo Collection",
    "otsd": "Official Tournament Seald Deck",
    "awayteam": "Away Team Pack",
    "wp2017": "Warp Pack",
    "sdII": "Starter Deck II",
    "2anth": "Second Anthology",
    "2pg": "Intoductory 2-Player Game",
}

SET_TO_RELEASE = {v: k for k, v in RELEASE_TO_SET.items()}


def extract_zips():
    """Extract all ZIP files into cards/sets/<set_name>/ directories."""
    SETS_DIR.mkdir(parents=True, exist_ok=True)

    zips = sorted(CARDS_DIR.glob("*.zip"))
    print(f"Found {len(zips)} ZIP files")

    total_extracted = 0
    for zpath in zips:
        set_name = zpath.stem
        set_dir = SETS_DIR / set_name
        set_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zpath) as zf:
            count = 0
            for entry in zf.namelist():
                # Skip macOS metadata and directories
                if entry.startswith("__MACOSX") or entry.startswith(".") or entry.endswith("/"):
                    continue

                # Get just the filename (some ZIPs have subdirectories)
                fname = entry.split("/")[-1]
                if not fname:
                    continue

                stem = fname.rsplit(".", 1)[0].lower()
                ext = fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
                if ext not in ("jpg", "jpeg", "gif", "png"):
                    continue

                out_path = set_dir / f"{stem}.jpg"
                if out_path.exists():
                    continue

                # Extract and convert to JPG
                data = zf.read(entry)
                try:
                    pil_img = Image.open(Image.io.BytesIO(data))
                    if pil_img.mode != "RGB":
                        pil_img = pil_img.convert("RGB")
                    pil_img.save(str(out_path), "JPEG", quality=95)
                    count += 1
                except Exception as e:
                    print(f"  Warning: could not convert {entry}: {e}")

            total_extracted += count
            existing = len(list(set_dir.glob("*.jpg")))
            print(f"  {set_name}: extracted {count} new, {existing} total")

    print(f"\nExtracted {total_extracted} images into {SETS_DIR}")
    return total_extracted


def _normalize_name(name):
    """Normalize a card name to a matchable key: lowercase, no punctuation/spaces."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _build_name_index(lackey_cards):
    """Build a lookup from normalized card name to Lackey card data.

    For cards with the same name, prefer the one from the matching release.
    Returns {normalized_name: {release_code: card_data, ...}}.
    """
    by_name = {}
    for card in lackey_cards:
        name = card.get("name", "")
        if not name:
            continue
        norm = _normalize_name(name)
        release = card.get("release", "").split(",")[0]
        if norm not in by_name:
            by_name[norm] = {}
        by_name[norm][release] = card
    return by_name


def _find_lackey_match(stem, set_name, lackey_by_image, lackey_by_name):
    """Try multiple strategies to match a set image stem to Lackey metadata.

    Strategy order:
    1. Direct image key match
    2. Strip 94/95 suffix (Premiere Alpha/Beta)
    3. Strip dashes
    4. Name-based match using set's release code
    5. Name-based match (any release)
    """
    # Strategy 1: direct match
    if stem in lackey_by_image:
        return lackey_by_image[stem], "direct"

    # Strategy 2: strip 94/95 suffix (Premiere Alpha WB94 / Beta WB95)
    if stem.endswith(("94", "95")) and len(stem) > 2:
        base = stem[:-2]
        if base in lackey_by_image:
            return lackey_by_image[base], "strip_suffix"

    # Strategy 3: strip dashes
    nodash = stem.replace("-", "")
    if nodash != stem and nodash in lackey_by_image:
        return lackey_by_image[nodash], "strip_dashes"

    # Strategy 4+5: name-based match
    # Normalize the stem as if it were a card name
    norm_stem = _normalize_name(stem)
    if norm_stem in lackey_by_name:
        release_map = lackey_by_name[norm_stem]
        # Prefer matching release code for this set
        release_code = SET_TO_RELEASE.get(set_name, "")
        if release_code and release_code in release_map:
            return release_map[release_code], "name_release"
        # Fall back to any release
        return next(iter(release_map.values())), "name_any"

    return None, None


def build_set_metadata():
    """Build set-aware metadata database.

    Creates cards/metadata/set_cards.json with:
    - set_cards: {set_name: [{stem, name, type, ...}, ...]}
    - by_set_image: {set_name/stem: card_data} - for set-specific lookup
    - reprints: {stem: [set_names]} - cards appearing in multiple sets
    """
    lackey_by_image = {}
    lackey_cards = []
    if LACKEY_METADATA.exists():
        data = json.loads(LACKEY_METADATA.read_text())
        lackey_by_image = data.get("by_image", {})
        lackey_cards = data.get("cards", [])
        print(f"Loaded {len(lackey_by_image)} Lackey image keys, {len(lackey_cards)} cards")

    lackey_by_name = _build_name_index(lackey_cards)
    print(f"Built name index with {len(lackey_by_name)} unique normalized names")

    set_cards = {}
    by_set_image = {}
    all_stems = {}
    match_stats = {"direct": 0, "strip_suffix": 0, "strip_dashes": 0,
                   "name_release": 0, "name_any": 0, "none": 0}

    set_dirs = sorted(d for d in SETS_DIR.iterdir() if d.is_dir())
    print(f"\nProcessing {len(set_dirs)} sets...")

    for set_dir in set_dirs:
        set_name = set_dir.name
        cards = []

        for img_path in sorted(set_dir.glob("*.jpg")):
            stem = img_path.stem

            if stem not in all_stems:
                all_stems[stem] = []
            all_stems[stem].append(set_name)

            lackey, method = _find_lackey_match(
                stem, set_name, lackey_by_image, lackey_by_name)

            if lackey:
                match_stats[method] += 1
            else:
                match_stats["none"] += 1

            card_data = {
                "stem": stem,
                "set": set_name,
                "name": lackey.get("name", "") if lackey else "",
                "type": lackey.get("type", "") if lackey else "",
                "affiliation": lackey.get("affiliation", "") if lackey else "",
                "release": lackey.get("release", "") if lackey else "",
                "property": lackey.get("property", "") if lackey else "",
                "points": lackey.get("points", "") if lackey else "",
                "text": lackey.get("text", "") if lackey else "",
                "characteristics": lackey.get("characteristics", "") if lackey else "",
                "image_path": str(img_path.relative_to(CARDS_DIR)),
            }

            cards.append(card_data)
            by_set_image[f"{set_name}/{stem}"] = card_data

        set_cards[set_name] = cards
        set_matched = sum(1 for c in cards if c["name"])
        print(f"  {set_name}: {len(cards)} cards, {set_matched} matched")

    reprints = {stem: sets for stem, sets in all_stems.items() if len(sets) > 1}

    total = sum(len(c) for c in set_cards.values())
    total_matched = total - match_stats["none"]
    print(f"\nTotal: {total} set-card entries")
    print(f"Matched: {total_matched}/{total} ({total_matched/total:.0%})")
    print(f"Match methods: {dict(match_stats)}")
    print(f"Reprints: {len(reprints)} cards appear in multiple sets")

    unmatched_stems = set()
    for cards in set_cards.values():
        for card in cards:
            if not card["name"]:
                unmatched_stems.add(card["stem"])

    metadata = {
        "set_cards": set_cards,
        "by_set_image": by_set_image,
        "reprints": reprints,
    }

    out_path = METADATA_DIR / "set_cards.json"
    out_path.write_text(json.dumps(metadata, indent=2))
    print(f"\nWrote {out_path}")

    if unmatched_stems:
        unmatched_path = METADATA_DIR / "unmatched_stems.txt"
        unmatched_path.write_text("\n".join(sorted(unmatched_stems)))
        print(f"Wrote {len(unmatched_stems)} unmatched stems to {unmatched_path}")

    return metadata


def main():
    print("=== Extracting bordered card images from ZIPs ===\n")
    extract_zips()
    print("\n=== Building set-aware metadata ===\n")
    build_set_metadata()
    print("\nDone!")


if __name__ == "__main__":
    main()
