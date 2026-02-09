#!/usr/bin/env python3
"""Match a detected card image against the feature index."""

import cv2
import imagehash
import numpy as np
from PIL import Image

from src.ocr import CardOCR

# Matching thresholds
PHASH_CANDIDATES = 30  # top-N candidates from pHash pre-filter
LOWE_RATIO = 0.75  # ratio test for ORB matches
MIN_GOOD_MATCHES = 10  # minimum ORB matches to consider a valid identification
OCR_OVERRIDE_SCORE = 85  # OCR score needed to override a low-confidence visual match
OCR_FALLBACK_CONFIDENCE = 0.7  # confidence when OCR is used as fallback


class CardMatcher:
    def __init__(self, index, metadata):
        """
        index: dict from indexer.load_index() - key -> {phash, orb_keypoints, orb_descriptors}
        metadata: dict from cards.json - has 'by_image' lookup
        """
        self.index = index
        self.metadata = metadata.get("by_image", {})

        # Pre-build pHash array for vectorized comparison
        self.keys = list(index.keys())
        self.phashes = [index[k]["phash"] for k in self.keys]

        # ORB matcher
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.orb = cv2.ORB_create(nfeatures=500)

        # OCR fallback
        self.ocr = CardOCR(metadata)

    def _match_single(self, card_image):
        """Match a single orientation. Returns (key, meta, confidence)."""
        pil_img = Image.fromarray(cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB))
        query_phash = imagehash.phash(pil_img)

        distances = [(key, query_phash - phash) for key, phash in zip(self.keys, self.phashes)]
        distances.sort(key=lambda x: x[1])
        candidates = distances[:PHASH_CANDIDATES]

        if candidates[0][1] == 0:
            key = candidates[0][0]
            meta = self.metadata.get(key.lower(), {})
            return key, meta, 1.0

        gray = cv2.cvtColor(card_image, cv2.COLOR_BGR2GRAY)
        query_kp, query_desc = self.orb.detectAndCompute(gray, None)

        if query_desc is None:
            key = candidates[0][0]
            meta = self.metadata.get(key.lower(), {})
            return key, meta, max(0, 1.0 - candidates[0][1] / 64.0)

        best_key = None
        best_score = 0

        for cand_key, phash_dist in candidates:
            cand_desc = self.index[cand_key]["orb_descriptors"]
            if cand_desc is None:
                continue

            try:
                matches = self.bf.knnMatch(query_desc, cand_desc, k=2)
            except cv2.error:
                continue

            good = []
            for m_pair in matches:
                if len(m_pair) == 2:
                    m, n = m_pair
                    if m.distance < LOWE_RATIO * n.distance:
                        good.append(m)

            score = len(good)
            if score > best_score:
                best_score = score
                best_key = cand_key

        if best_key and best_score >= MIN_GOOD_MATCHES:
            confidence = min(1.0, best_score / 50.0)
            meta = self.metadata.get(best_key.lower(), {})
            return best_key, meta, confidence

        key = candidates[0][0]
        meta = self.metadata.get(key.lower(), {})
        confidence = max(0, 1.0 - candidates[0][1] / 32.0)
        return key, meta, confidence

    def match(self, card_image):
        """
        Identify a card from a warped card image (BGR numpy array).
        Uses visual matching (pHash + ORB) with rotation support,
        then OCR as verification/fallback for low-confidence matches.

        Returns (card_key, card_metadata, confidence, ocr_result).
        """
        best = self._match_single(card_image)

        # Try 90/180/270 rotations if the first match isn't confident
        if best[2] < 1.0:
            for rot in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]:
                rotated = cv2.rotate(card_image, rot)
                rotated = cv2.resize(rotated, (card_image.shape[1], card_image.shape[0]))
                result = self._match_single(rotated)
                if result[2] > best[2]:
                    best = result
                    if best[2] >= 1.0:
                        break

        vis_key, vis_meta, vis_conf = best

        # Run OCR for verification/fallback when visual match isn't perfect
        ocr_result = None
        if vis_conf < 1.0:
            ocr_result = self.ocr.read_card(card_image)

            # If visual confidence is low and OCR has a strong match, use OCR
            if ocr_result["score"] >= OCR_OVERRIDE_SCORE and vis_conf < 0.8:
                ocr_key = ocr_result["matched_key"]
                if ocr_key:
                    ocr_meta = self.metadata.get(ocr_key.lower(), {})
                    if ocr_meta:
                        return ocr_key, ocr_meta, max(vis_conf, OCR_FALLBACK_CONFIDENCE), ocr_result

        return vis_key, vis_meta, vis_conf, ocr_result
