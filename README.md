# TREKCCGCV

Real-time computer vision scanner for **Star Trek: The Customizable Card Game, 1st Edition** (Decipher, 1994-2007). Point a webcam at physical cards and get instant identification with card name, type, affiliation, and expansion set.

## How It Works

The system uses a three-stage pipeline:

1. **Detection** (`src/detector.py`) - OpenCV finds card-shaped rectangles in the webcam frame using Canny edge detection, contour analysis with `RETR_TREE` (needed for nested card borders), `minAreaRect` aspect ratio filtering, center-containment NMS, and perspective correction to produce a flat card image.

2. **Matching** (`src/matcher.py`) - The warped card image is encoded with CLIP ViT-B/16 into a 512-dimensional embedding, then matched against a pre-built index of all known cards via cosine similarity (dot product on L2-normalized vectors). Returns the best match with confidence score.

3. **Tracking** (`src/scanner.py`) - A `CardTracker` maintains position locks on detected cards across frames. Cards that haven't moved reuse their cached CLIP result. Only new or repositioned cards trigger the ~22ms CLIP encode. Stable frames (no pixel change) skip detection entirely. A forced re-match every 5 seconds corrects stale locks.

## Architecture

```
Webcam frame
    |
    v
[Detection] Canny -> RETR_TREE contours -> minAreaRect -> NMS -> perspective warp
    |
    v  (warped card images)
[Tracking] Frame differencing + position locks -> skip if cached
    |
    v  (only new/moved cards)
[Matching] CLIP ViT-B/16 encode -> dot product vs index -> nearest neighbor
    |
    v
[Display] Bounding boxes + card name/set overlays + sidebar with thumbnails
```

### CLIP Embedding Index

The index (`cards/clip_index.npz`, ~50MB) contains L2-normalized ViT-B/16 embeddings for every known card image at 4 rotations (0/90/180/270 degrees), since CLIP is not rotation-invariant. This eliminates the need for runtime rotation during matching.

**Current index:** 6,804 images x 4 rotations = 27,216 embeddings x 512 dimensions (float32)

Images come from two sources:
- **Bordered set images** (3,463 cards across 30 expansion sets) - These have the colored expansion borders matching physical cards. Indexed with set-aware keys like `Premiere/investigateanomaly`.
- **Lackey borderless images** (3,341 additional cards from the LackeyCCG repository) - Virtual cards and expansions not covered by the bordered set. Indexed with plain keys like `investigateanomaly`.

### Metadata

Two metadata databases:

- `cards/metadata/cards.json` - Parsed from LackeyCCG's Physical.txt and Virtual.txt TSV files. 4,504 cards with name, type, affiliation, game text, etc. Keyed by image filename.
- `cards/metadata/set_cards.json` - Set-aware database mapping each bordered card image to its expansion set, cross-referenced with Lackey metadata via multi-strategy matching (direct key, strip 94/95 suffixes, strip dashes, name-based fuzzy). 92% match rate.

### Key Design Decisions

- **ViT-B/16 over ViT-B/32**: The 32x32 patch model couldn't discriminate similar Star Trek CCG cards (which share identical card frame layouts). ViT-B/16's 16x16 patches give a 0.097 cosine similarity gap between correct and wrong matches, vs -0.024 with ViT-B/32.
- **`transformers` + PyTorch MPS over MLX**: Tested `mlx-embeddings` (broken dependency resolution) and `mlx_clip` (can't handle safetensors format). PyTorch with MPS backend works reliably on Apple Silicon with ~22ms per CLIP encode.
- **Rotation baked into index**: 4 rotations per card in the index means zero extra work at query time. Increases index size 4x but keeps matching fast.
- **Border crop disabled**: With bordered set images as reference, the detector no longer crops the physical card border from webcam captures. Both reference and query images have borders, improving CLIP matching.
- **`RETR_TREE` not `RETR_EXTERNAL`**: Cards have nested borders (outer edge, inner art frame). `RETR_EXTERNAL` merges adjacent cards into single blobs. `RETR_TREE` finds contours at every nesting level, then NMS keeps the best.

## Project Structure

```
src/
  __main__.py          # Entry point: python -m src [camera_id]
  scanner.py           # Webcam loop, CardTracker, overlays, sidebar
  detector.py          # Card detection + perspective correction
  matcher.py           # CLIP encoding + cosine similarity matching
  indexer.py           # Builds CLIP embedding index (set + Lackey images)
  extract_sets.py      # Extracts bordered card ZIPs, builds set metadata
  download_lackey.py   # Clones LackeyCCG repo, copies images, parses TSV
  indexer_orb.py       # [archived] Old ORB+pHash indexer
  matcher_orb.py       # [archived] Old ORB+pHash+OCR matcher

cards/
  images/              # 5,428 borderless Lackey JPGs (321x463px)
  sets/                # Bordered images by expansion (30 dirs, 3,463 JPGs)
    Premiere/
    Deep Space 9/
    First Contact/
    ...
  metadata/
    cards.json         # Lackey card database (4,504 cards)
    set_cards.json     # Set-aware card database (3,463 entries, 92% matched)
  clip_index.npz       # CLIP embedding index (~50MB)
  *.zip                # Source bordered card ZIPs (30 expansions)

vendor/
  startrek1e/          # Cloned LackeyCCG Git repository
```

## Setup

Requires Python 3.9+ and an Apple Silicon Mac (for MPS acceleration; CPU fallback works but is slower).

```bash
pip install -r requirements.txt

# Step 1: Download card images and metadata from LackeyCCG
python src/download_lackey.py

# Step 2: Extract bordered card images from expansion ZIPs
#         (place ZIP files in cards/ directory first)
python src/extract_sets.py

# Step 3: Build CLIP embedding index (~10 min on M4 Mac)
python src/indexer.py

# Step 4: Run the scanner
python -m src          # default camera
python -m src 1        # specific camera index
```

## Scanner Controls

- **q** - Quit
- **s** - Save snapshot to `snapshot_<timestamp>.jpg`

The overlay shows: card name, type, expansion set name, and confidence percentage. The sidebar displays reference thumbnails of detected cards with set names in blue. The status bar shows FPS and cache hit rate.

## Performance

On Apple M4 Mac:
- **Detection**: ~5ms per frame (Canny + contours + NMS)
- **CLIP matching**: ~22ms per card (only on first detection or repositioning)
- **With tracking**: Cache hit rate 90%+ on static scenes, significantly higher FPS
- **Index build**: ~49 embeddings/sec, ~10 minutes for full index

## Card Coverage

| Source | Cards | Notes |
|--------|-------|-------|
| Bordered set images | 3,463 | 30 expansion ZIPs, GIF/JPG converted to unified JPG |
| Lackey borderless | 5,428 | From LackeyCCG GitHub repo |
| Lackey-only (not in sets) | 3,341 | Virtual cards, promos, expansions without bordered images |
| **Total indexed** | **6,804** | Combined unique card images |
| Metadata matched | 3,193/3,463 (92%) | Via direct key, suffix stripping, name-based fuzzy matching |

### Expansion Sets with Bordered Images

All Good Things, Alternate Universe, Away Team Pack, Blaze of Glory, Deep Space 9, Enhanced First Contact, Enhanced Premiere, Enterprise Collection, Fajo Collection, First Anthology, First Contact, Holodeck Adventures, Introductory 2-Player Game, Mirror Mirror, Official Tournament Sealed Deck, Premiere, Premiere Alpha WB94, Premiere Beta WB95, Q Continuum, Reflections, Rules of Acquisition, Second Anthology, Starter Deck II, The Borg, The Dominion, The Motion Pictures, The Trouble With Tribbles, Trouble With Tribbles Starter Decks, Voyager, Warp Pack.

### Reprint Handling

252 cards appear in multiple expansion sets (e.g., Alyssa Ogawa in both Premiere and First Contact). CLIP correctly discriminates between printings when the border art or color differs. Premiere / Premiere Alpha WB94 / Premiere Beta WB95 share identical card art and cannot be distinguished (only border color varies between white-bordered and black-bordered printings).

## Evolution

The system went through several iterations:

1. **ORB + pHash + OCR** - ORB keypoint descriptors with perceptual hash pre-filtering and Tesseract OCR fallback. The 218MB pickle index was slow and OCR actually made accuracy worse.
2. **CLIP ViT-B/32** - Replaced the entire pipeline with neural embeddings. Dramatically better, but ViT-B/32's coarse 32x32 patches couldn't discriminate similar cards (e.g., "Destroy Radioactive Garbage Scow" matched wrong card).
3. **CLIP ViT-B/16** - Upgraded to 16x16 patches. Correct discrimination gap improved from -0.024 to +0.097.
4. **Set-aware bordered images** - Added 30 expansion ZIPs with bordered card images, set-aware index keys and metadata, disabled border crop in detector. Enables identifying which specific expansion a card is from.
5. **Frame tracking** - Added `CardTracker` with stability detection, position-based lock caching, and periodic forced re-match to avoid redundant CLIP calls on static scenes.

## Known Limitations

- **Premiere variants**: Premiere, Premiere Alpha WB94, and Premiere Beta WB95 have identical card art. CLIP can only distinguish cards by visual content, not border color alone at this resolution.
- **Identical reprints**: Some cards reprinted across sets share identical art (e.g., TWTStarter Deck reprints of First Contact cards). These match to whichever set's image is closer in embedding space.
- **Enterprise Collection**: 18 cards from the Enterprise series have no Lackey metadata match (they're from a different game era).
- **The Motion Pictures**: 84 of 134 images have placeholder filenames (tmp1, tmp104, etc.) that don't match metadata.
- **trekcc.org**: Behind Cloudflare - cannot be scraped for additional metadata.

## Dependencies

- `opencv-python` - Frame capture, edge detection, contour analysis, perspective transforms
- `numpy` - Embedding math, array operations
- `torch` - CLIP model inference on Apple Silicon (MPS backend)
- `transformers` - HuggingFace CLIP ViT-B/16 model and processor
- `Pillow` - Image format conversion (GIF->JPG, BGR->RGB)
- `requests` - (available for future use)
