#!/usr/bin/env python3
"""Detect card-shaped rectangles in a frame and perspective-correct them."""

import cv2
import numpy as np

# Standard card aspect ratio: 63mm x 88mm
CARD_ASPECT = 63.0 / 88.0  # ~0.716
ASPECT_TOLERANCE = 0.15
MIN_CARD_AREA_RATIO = 0.03  # card must be at least 3% of frame area
MAX_CARD_AREA_RATIO = 0.40  # single card can't be more than 40% of frame
TARGET_WIDTH = 321  # match reference image size
TARGET_HEIGHT = 463
NMS_IOU_THRESHOLD = 0.3  # IoU threshold for non-maximum suppression
# Border crop disabled: reference images now have borders matching physical cards.
# Previously cropped 5%/3.5% to match borderless Lackey images.
BORDER_CROP_X = 0.0
BORDER_CROP_Y = 0.0


def order_points(pts):
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left has smallest sum
    rect[2] = pts[np.argmax(s)]  # bottom-right has largest sum
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]  # top-right has smallest difference
    rect[3] = pts[np.argmax(d)]  # bottom-left has largest difference
    return rect


def perspective_warp(frame, pts):
    """Warp a quadrilateral region to a flat rectangle."""
    rect = order_points(pts.astype(np.float32))
    dst = np.array([
        [0, 0],
        [TARGET_WIDTH - 1, 0],
        [TARGET_WIDTH - 1, TARGET_HEIGHT - 1],
        [0, TARGET_HEIGHT - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(frame, M, (TARGET_WIDTH, TARGET_HEIGHT))
    return warped


def center_inside_box(smaller_box, larger_box):
    """Check if the center of smaller_box falls inside larger_box."""
    center = smaller_box.mean(axis=0)
    # Use pointPolygonTest: >0 means inside
    return cv2.pointPolygonTest(larger_box.astype(np.float32), tuple(center), False) >= 0


def detect_cards(frame):
    """
    Detect card-shaped rectangles in a frame.

    Returns list of (warped_card_image, box_contour) tuples.
    """
    h, w = frame.shape[:2]
    frame_area = h * w
    min_area = frame_area * MIN_CARD_AREA_RATIO
    max_area = frame_area * MAX_CARD_AREA_RATIO

    # Preprocess
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blurred, 30, 100)

    # Dilate to close gaps in edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=2)

    # Use RETR_TREE to get nested contours (cards have borders within borders)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # Find all card-shaped candidates
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        if len(approx) < 4 or len(approx) > 6:
            continue

        # Use minAreaRect for robust aspect ratio check
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        if rw == 0 or rh == 0:
            continue

        aspect = min(rw, rh) / max(rw, rh)

        if abs(aspect - CARD_ASPECT) > ASPECT_TOLERANCE:
            continue

        box = cv2.boxPoints(rect)
        candidates.append((area, box, rect))

    # Non-maximum suppression: keep largest detection per overlapping group.
    # Suppress smaller detections whose center falls inside a larger one.
    candidates.sort(key=lambda x: x[0], reverse=True)
    keep = []
    for area, box, rect in candidates:
        suppressed = False
        for _, kept_box, _ in keep:
            if center_inside_box(box, kept_box):
                suppressed = True
                break
        if not suppressed:
            keep.append((area, box, rect))

    # Perspective warp each detected card
    cards = []
    for area, box, rect in keep:
        pts = box.astype(np.float32)

        # Determine if portrait or landscape from minAreaRect
        rw, rh = rect[1]
        try:
            if rw > rh:
                # Landscape - rotate points for portrait warp
                ordered = order_points(pts)
                pts_rotated = np.roll(ordered, -1, axis=0)
                warped = perspective_warp(frame, pts_rotated)
            else:
                warped = perspective_warp(frame, pts)

            # Crop off the physical card border to match borderless reference images
            ch, cw = warped.shape[:2]
            x1 = int(cw * BORDER_CROP_X)
            y1 = int(ch * BORDER_CROP_Y)
            x2 = int(cw * (1 - BORDER_CROP_X))
            y2 = int(ch * (1 - BORDER_CROP_Y))
            cropped = warped[y1:y2, x1:x2]
            # Resize back to target dimensions to match reference image size
            cropped = cv2.resize(cropped, (TARGET_WIDTH, TARGET_HEIGHT))

            box_contour = box.astype(np.int32).reshape(-1, 1, 2)
            cards.append((cropped, box_contour))
        except Exception:
            continue

    return cards
