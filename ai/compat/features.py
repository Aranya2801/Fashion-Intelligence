"""
Domain-shared item features for the neural compatibility model.

The model is trained on Polyvore Outfits but must score ARANYA garments, which
have no Polyvore images. Both domains share three signals, so the model uses
only those:

* text   — item title / garment name, as a 1024-bucket hashed bag of word
           unigrams + bigrams (feature hashing, Weinberger et al. 2009);
* colour — dominant CIELAB colour (ARANYA measures it; for Polyvore it is
           precomputed from the product image with the same pipeline);
* type   — coarse slot (top / bottom / footwear / outerwear / accessory).

An optional image-embedding branch (e.g. CLIP features) can be enabled when
both domains have photos.
"""
from __future__ import annotations

import re
import zlib

import numpy as np

TEXT_DIM = 1024
TYPES = ["top", "bottom", "footwear", "outerwear", "accessory"]
TYPE_INDEX = {t: i for i, t in enumerate(TYPES)}

# Polyvore Outfits `semantic_category` → ARANYA slot (None = not modelled)
POLYVORE_TYPE = {
    "tops": "top", "bottoms": "bottom", "shoes": "footwear", "outerwear": "outerwear",
    "bags": "accessory", "jewellery": "accessory", "accessories": "accessory", "hats": "accessory",
    "sunglasses": "accessory", "scarves": "accessory", "all-body": None,
}
_TOKEN = re.compile(r"[a-z]+")
_STOP = {"the", "and", "with", "for", "of", "in", "a", "an", "by", "on", "to", "men", "mens", "women", "womens"}


def _h(s: str) -> int:
    return zlib.crc32(s.encode()) % TEXT_DIM


def text_vector(text: str) -> np.ndarray:
    toks = [t for t in _TOKEN.findall((text or "").lower()) if t not in _STOP and len(t) > 1]
    v = np.zeros(TEXT_DIM, np.float32)
    for t in toks:
        v[_h(t)] += 1.0
    for a, b in zip(toks, toks[1:]):
        v[_h(a + "_" + b)] += 0.5
    n = np.linalg.norm(v)
    return v / n if n else v


def color_vector(lab) -> np.ndarray:
    if lab is None:
        return np.zeros(4, np.float32)
    L, a, b = [float(x) for x in lab]
    return np.array([L / 100.0, a / 80.0, b / 80.0, 1.0], np.float32)  # last = "colour known"


def item_features(text: str, lab, slot: str) -> tuple[np.ndarray, np.ndarray, int]:
    return text_vector(text), color_vector(lab), TYPE_INDEX[slot]


def garment_features(g) -> tuple[np.ndarray, np.ndarray, int]:
    """ARANYA Garment → model inputs."""
    text = f"{g.label()} {g.subcategory.replace('_', ' ')} {g.material or ''} {g.pattern.value}"
    return item_features(text, g.dominant_color.lab, g.slot.value)
