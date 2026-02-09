#!/usr/bin/env python3
"""Real-time webcam card scanner for Star Trek CCG 1st Edition."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.detector import detect_cards
from src.indexer import load_index, INDEX_PATH
from src.matcher import CardMatcher

METADATA_PATH = Path("cards/metadata/cards.json")
SETS_DIR = Path("cards/sets")
LACKEY_IMAGE_DIR = Path("cards/images")
MIN_CONFIDENCE = 0.3  # minimum confidence to display

# Tracking / lock settings
LOCK_DISTANCE = 60      # max pixels between centers to consider "same card"
STABLE_THRESHOLD = 3.0  # mean pixel diff below this = frame hasn't changed
REMATCH_SECONDS = 5.0   # force full CLIP re-match periodically

# Sidebar layout
SIDEBAR_WIDTH = 220
THUMB_WIDTH = 100
THUMB_HEIGHT = 144  # maintains card aspect ratio
THUMB_PAD = 8
SIDEBAR_BG = (30, 30, 30)


def load_card_thumbnails():
    """Pre-load and resize card images for sidebar display.

    Loads set images (keyed as "SetName/stem") and Lackey images (keyed as "stem").
    """
    thumbs = {}

    # Set images (bordered, primary)
    if SETS_DIR.exists():
        for set_dir in SETS_DIR.iterdir():
            if not set_dir.is_dir():
                continue
            set_name = set_dir.name
            for img_path in set_dir.glob("*.jpg"):
                img = cv2.imread(str(img_path))
                if img is not None:
                    thumbs[f"{set_name}/{img_path.stem}"] = cv2.resize(
                        img, (THUMB_WIDTH, THUMB_HEIGHT))

    # Lackey images (borderless, fallback)
    if LACKEY_IMAGE_DIR.exists():
        for img_path in LACKEY_IMAGE_DIR.glob("*.jpg"):
            key = img_path.stem
            if key not in thumbs:
                img = cv2.imread(str(img_path))
                if img is not None:
                    thumbs[key] = cv2.resize(img, (THUMB_WIDTH, THUMB_HEIGHT))

    return thumbs


def _contour_center(contour):
    """Get the center point of a contour."""
    pts = contour.reshape(-1, 2)
    return pts.mean(axis=0)


class CardTracker:
    """Track detected cards across frames to avoid redundant CLIP matching.

    On each frame:
    1. If the frame is nearly identical to the previous one, reuse everything.
    2. Run detection (cheap). For each detected card, check if its position
       overlaps a previously locked card. If so, reuse the cached match.
    3. Only call CLIP on genuinely new/moved cards.
    4. Periodically force a full re-match to correct stale locks.
    """

    def __init__(self):
        self.prev_gray = None
        # Each lock: (center, contour, card_key, meta, confidence)
        self.locks = []
        self.last_full_match = 0.0
        self.clip_calls = 0
        self.cache_hits = 0

    def is_stable(self, gray):
        """True if the frame hasn't changed much since last check."""
        if self.prev_gray is None:
            return False
        diff = cv2.absdiff(gray, self.prev_gray)
        return float(diff.mean()) < STABLE_THRESHOLD

    def find_lock(self, contour):
        """Find an existing lock near this contour's center. Returns index or None."""
        center = _contour_center(contour)
        for i, (lc, _, _, _, _) in enumerate(self.locks):
            if np.linalg.norm(center - lc) < LOCK_DISTANCE:
                return i
        return None

    def update(self, frame, gray, detections, matcher):
        """Process detected cards, matching only what's needed.

        detections: list of (warped_image, contour) from detect_cards().
        Returns list of (contour, card_key, meta, confidence) for display.
        """
        now = time.time()
        force_rematch = (now - self.last_full_match) > REMATCH_SECONDS

        results = []
        new_locks = []

        for warped, contour in detections:
            lock_idx = self.find_lock(contour)

            if lock_idx is not None and not force_rematch:
                # Reuse cached match, but update contour position
                _, _, card_key, meta, confidence = self.locks[lock_idx]
                self.cache_hits += 1
            else:
                # New card or forced re-match: run CLIP
                card_key, meta, confidence = matcher.match(warped)
                self.clip_calls += 1

            if confidence >= MIN_CONFIDENCE:
                center = _contour_center(contour)
                new_locks.append((center, contour, card_key, meta, confidence))
                results.append((contour, card_key, meta, confidence))

        self.locks = new_locks
        self.prev_gray = gray.copy()

        if force_rematch and detections:
            self.last_full_match = now

        return results


def draw_card_overlay(frame, contour, card_name, card_type, set_name, confidence):
    """Draw bounding box and card info overlay on the frame."""
    color = (0, 255, 0) if confidence > 0.5 else (0, 255, 255)
    cv2.drawContours(frame, [contour], -1, color, 2)

    pts = contour.reshape(-1, 2)
    x = pts[:, 0].min()
    y = pts[:, 1].min() - 10

    label = card_name or "Unknown"
    if card_type:
        label += f" ({card_type})"
    conf_str = f"{confidence:.0%}"

    # Show set name on the info line
    info_line = set_name if set_name else ""
    if info_line:
        info_line += f"  {conf_str}"
    else:
        info_line = conf_str

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1

    for i, text in enumerate([label, info_line]):
        if not text:
            continue
        text_y = max(20, y - (1 - i) * 22)
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.rectangle(frame, (x, text_y - th - 4), (x + tw + 4, text_y + 4), (0, 0, 0), -1)
        cv2.putText(frame, text, (x + 2, text_y), font, scale, color, thickness, cv2.LINE_AA)


def draw_sidebar(frame_h, detected_cards, thumbnails):
    """Build a sidebar showing reference thumbnails and counts for detected cards.

    detected_cards: list of (key, meta, confidence) for each detected card.
    Returns a sidebar image of shape (frame_h, SIDEBAR_WIDTH, 3).
    """
    sidebar = np.full((frame_h, SIDEBAR_WIDTH, 3), SIDEBAR_BG, dtype=np.uint8)

    # Count unique cards
    card_counts = Counter()
    card_info = {}
    for key, meta, conf in detected_cards:
        card_counts[key] += 1
        if key not in card_info or conf > card_info[key][1]:
            card_info[key] = (meta, conf)

    font = cv2.FONT_HERSHEY_SIMPLEX
    y = THUMB_PAD

    # Header
    cv2.putText(sidebar, f"Detected: {len(detected_cards)}", (THUMB_PAD, y + 16),
                font, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    y += 28

    # Draw a separator line
    cv2.line(sidebar, (THUMB_PAD, y), (SIDEBAR_WIDTH - THUMB_PAD, y), (80, 80, 80), 1)
    y += THUMB_PAD

    for key in card_counts:
        if y + THUMB_HEIGHT + 60 > frame_h:
            remaining = len(card_counts) - sum(1 for _ in card_counts)
            if remaining > 0:
                cv2.putText(sidebar, f"+ {remaining} more...",
                            (THUMB_PAD, y + 16), font, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
            break

        meta, conf = card_info[key]
        count = card_counts[key]
        name = meta.get("name", key) if meta else key
        set_name = meta.get("set", "") if meta else ""

        # Draw thumbnail
        thumb = thumbnails.get(key)
        if thumb is not None:
            tx = (SIDEBAR_WIDTH - THUMB_WIDTH) // 2
            border_color = (0, 255, 0) if conf > 0.5 else (0, 255, 255)
            cv2.rectangle(sidebar, (tx - 2, y - 2),
                          (tx + THUMB_WIDTH + 1, y + THUMB_HEIGHT + 1), border_color, 1)
            sidebar[y:y + THUMB_HEIGHT, tx:tx + THUMB_WIDTH] = thumb
            y += THUMB_HEIGHT + 4
        else:
            y += 4

        # Card name
        name_display = name if len(name) <= 22 else name[:20] + "..."
        cv2.putText(sidebar, name_display, (THUMB_PAD, y + 12),
                    font, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        y += 16

        # Set name
        if set_name:
            set_display = set_name if len(set_name) <= 22 else set_name[:20] + "..."
            cv2.putText(sidebar, set_display, (THUMB_PAD, y + 12),
                        font, 0.33, (180, 180, 255), 1, cv2.LINE_AA)
            y += 14

        # Count badge and confidence
        count_text = f"x{count}" if count > 1 else ""
        conf_text = f"{conf:.0%}"
        info_text = f"{count_text}  {conf_text}".strip()
        cv2.putText(sidebar, info_text, (THUMB_PAD, y + 12),
                    font, 0.38, (0, 255, 0) if conf > 0.5 else (0, 255, 255), 1, cv2.LINE_AA)
        y += 20

        # Separator
        cv2.line(sidebar, (THUMB_PAD, y), (SIDEBAR_WIDTH - THUMB_PAD, y), (60, 60, 60), 1)
        y += THUMB_PAD

    return sidebar


def run_scanner(camera_index=0):
    """Main scanner loop."""
    if not INDEX_PATH.exists():
        print("Feature index not found. Run: python src/indexer.py")
        sys.exit(1)
    if not METADATA_PATH.exists():
        print("Card metadata not found. Run: python src/download_lackey.py")
        sys.exit(1)

    print("Loading CLIP embedding index...")
    index = load_index()
    embeddings, keys = index
    print(f"Loaded {len(embeddings)} embeddings")

    print("Loading metadata...")
    metadata = json.loads(METADATA_PATH.read_text())
    print(f"Loaded metadata for {len(metadata.get('by_image', {}))} cards")

    print("Loading card thumbnails...")
    thumbnails = load_card_thumbnails()
    print(f"Loaded {len(thumbnails)} thumbnails")

    matcher = CardMatcher(index, metadata)

    print(f"Opening camera {camera_index}...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Could not open camera {camera_index}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Scanner running. Press 'q' to quit, 's' to save snapshot.")

    tracker = CardTracker()
    frame_count = 0
    fps_time = time.time()
    fps = 0
    prev_results = []   # cached (contour, key, meta, conf) for stable frames
    prev_detected = []  # cached (key, meta, conf) for sidebar

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # If frame is stable, reuse previous overlays entirely (skip detection)
        if tracker.is_stable(gray) and prev_results:
            results = prev_results
            detected = prev_detected
        else:
            # Run detection (cheap: ~5ms)
            cards = detect_cards(frame)

            # Track + match only new/moved cards
            results = tracker.update(frame, gray, cards, matcher)

            # Build sidebar data
            detected = [(key, meta, conf) for _, key, meta, conf in results]
            prev_results = results
            prev_detected = detected

        tracker.prev_gray = gray

        # Draw overlays from results
        for contour, card_key, meta, confidence in results:
            draw_card_overlay(
                frame,
                contour,
                meta.get("name", card_key),
                meta.get("type", ""),
                meta.get("set", ""),
                confidence,
            )

        # FPS + stats
        frame_count += 1
        if frame_count % 10 == 0:
            now = time.time()
            fps = 10 / (now - fps_time)
            fps_time = now

        total_ops = tracker.clip_calls + tracker.cache_hits
        hit_rate = (tracker.cache_hits / total_ops * 100) if total_ops else 0
        cv2.putText(frame, f"FPS: {fps:.1f} | Cards: {len(detected)} | Cache: {hit_rate:.0f}%",
                     (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # Build sidebar with thumbnails
        sidebar = draw_sidebar(frame.shape[0], detected, thumbnails)

        # Combine webcam frame + sidebar
        display = np.hstack([frame, sidebar])
        cv2.imshow("Star Trek CCG Scanner", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            snap_path = f"snapshot_{int(time.time())}.jpg"
            cv2.imwrite(snap_path, display)
            print(f"Saved snapshot: {snap_path}")

    cap.release()
    cv2.destroyAllWindows()
    print("Scanner stopped.")


if __name__ == "__main__":
    camera = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    run_scanner(camera)
