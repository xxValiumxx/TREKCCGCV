#!/usr/bin/env python3
"""Match a detected card image against the CLIP embedding index."""

import json
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

warnings.filterwarnings("ignore", message=".*matmul.*", category=RuntimeWarning)

MODEL_NAME = "openai/clip-vit-base-patch16"
SET_METADATA_PATH = Path("cards/metadata/set_cards.json")


def _parse_key(key_str):
    """Parse a key into (set_name, stem) or (None, stem) for Lackey-only keys.

    Keys are either:
    - "SetName/stem" (set image, possibly with rotation suffix)
    - "stem" (Lackey-only, possibly with rotation suffix)
    """
    # Strip rotation suffix first
    base = key_str
    for suffix in ("_r90", "_r180", "_r270"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break

    if "/" in base:
        set_name, stem = base.split("/", 1)
        return set_name, stem
    return None, base


class CardMatcher:
    def __init__(self, index, metadata):
        """
        index: (embeddings, keys) tuple from indexer.load_index()
        metadata: dict from cards.json with 'by_image' lookup
        """
        self.embeddings, self.keys = index
        self.lackey_meta = metadata.get("by_image", {})

        # Load set metadata for set-specific card info
        self.set_meta = {}
        if SET_METADATA_PATH.exists():
            set_data = json.loads(SET_METADATA_PATH.read_text())
            self.set_meta = set_data.get("by_set_image", {})

        # Load CLIP model for query encoding
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(MODEL_NAME)
        self.processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Build reverse map: full key (with rotation) -> (set_name, stem)
        self.key_parsed = {}
        unique_cards = set()
        for key in self.keys:
            key_str = str(key)
            set_name, stem = _parse_key(key_str)
            self.key_parsed[key_str] = (set_name, stem)
            unique_cards.add((set_name, stem))

        print(f"Matcher ready: {len(self.embeddings)} embeddings for {len(unique_cards)} unique cards")

    def _get_meta(self, set_name, stem):
        """Look up metadata for a card, trying set metadata then Lackey fallback."""
        if set_name:
            set_key = f"{set_name}/{stem}"
            meta = self.set_meta.get(set_key, {})
            if meta:
                return meta

        # Lackey fallback
        return self.lackey_meta.get(stem.lower(), {})

    def match(self, card_image):
        """
        Identify a card from a warped card image (BGR numpy array).

        Returns (card_key, card_metadata, confidence).
        card_key is "SetName/stem" for set matches or "stem" for Lackey-only.
        card_metadata includes 'set' field when available.
        """
        pil_img = Image.fromarray(cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)

        with torch.no_grad():
            query_emb = self.model.get_image_features(**inputs)
        query_emb = query_emb.cpu().numpy()[0]
        query_emb = query_emb / np.linalg.norm(query_emb)

        # Cosine similarity via dot product (all embeddings are L2-normalized)
        similarities = self.embeddings @ query_emb

        best_idx = int(np.argmax(similarities))
        best_sim = float(similarities[best_idx])
        best_key = str(self.keys[best_idx])

        set_name, stem = self.key_parsed[best_key]
        confidence = max(0.0, best_sim)

        # Build the canonical card key
        card_key = f"{set_name}/{stem}" if set_name else stem

        meta = self._get_meta(set_name, stem)
        return card_key, meta, confidence
