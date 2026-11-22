"""
Garment & outfit embeddings for similarity search (pgvector).

Two encoders behind one interface:

* `AttributeEncoder` (default, 64-d) — an interpretable, deterministic
  embedding of structured garment attributes: slot, CIELAB colour, chroma,
  formality, visual weight, insulation, structure, fit, pattern, aesthetic
  multi-hot and a hashed subcategory block. Cosine similarity in this space
  means "styled similarly", which is what wardrobe search and outfit
  de-duplication need.
* `ClipEncoder` (optional, 512-d) — OpenCLIP ViT-B/32 image embeddings for
  visual similarity / text-to-garment retrieval. Requires `open_clip_torch`
  and downloadable weights; reports `available=False` otherwise.

Both are L2-normalised so pgvector's `<=>` (cosine distance) applies.
"""
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from ai.core.types import Fit, Garment, Outfit, Pattern, Slot
from ai.knowledge.aesthetics import AESTHETICS
from ai.knowledge.taxonomy import spec
from ai.ranking.features import area_weights
from ai.vision.color_science import lab_to_lch

ATTR_DIM = 64
_SLOTS = list(Slot)
_FITS = list(Fit)
_PATTERNS = list(Pattern)
_AES = sorted(AESTHETICS)


class Encoder(Protocol):
    name: str
    dim: int

    @property
    def available(self) -> bool: ...


class AttributeEncoder:
    name = "attr-v1"
    dim = ATTR_DIM
    available = True

    def encode(self, g: Garment) -> np.ndarray:
        v = np.zeros(ATTR_DIM, dtype=np.float32)
        i = 0
        v[i + _SLOTS.index(g.slot)] = 1.5; i += len(_SLOTS)                       # 5
        L, a, b = g.dominant_color.lab
        v[i:i + 3] = [L / 100, a / 80, b / 80]; i += 3                              # 8
        v[i] = lab_to_lch(g.dominant_color.lab)[1] / 80; i += 1                      # 9
        v[i] = (g.formality - 1) / 4; i += 1
        v[i] = g.visual_weight; i += 1
        v[i] = min(1.0, g.clo / 0.9); i += 1
        v[i] = spec(g.subcategory).structure; i += 1                                 # 13
        v[i + _FITS.index(g.fit)] = 1.0; i += len(_FITS)                            # 17
        v[i + _PATTERNS.index(g.pattern)] = 1.0; i += len(_PATTERNS)                # 25
        for aname in g.aesthetics:
            if aname in _AES:
                v[i + _AES.index(aname)] = 0.5
        i += len(_AES)                                                               # 41
        h = int(hashlib.md5(g.subcategory.encode()).hexdigest(), 16) % (ATTR_DIM - i)
        v[i + h] = 1.2
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_outfit(self, o: Outfit) -> np.ndarray:
        w = area_weights(o)
        v = sum(w[g.id] * self.encode(g) for g in o.items)
        v = np.asarray(v, dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n else v


class ClipEncoder:
    """Optional OpenCLIP image/text encoder (integration point; weights not bundled)."""

    name = "openclip-vit-b32"
    dim = 512

    def __init__(self, pretrained: str = "laion2b_s34b_b79k"):
        self.pretrained = pretrained
        self._model = None

    @property
    def available(self) -> bool:
        try:
            import open_clip  # noqa: F401
            import torch  # noqa: F401
            return True
        except ImportError:
            return False

    def _load(self):
        if self._model is None:
            import open_clip

            self._model, _, self._preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained=self.pretrained)
            self._tok = open_clip.get_tokenizer("ViT-B-32")
            self._model.eval()
        return self._model

    def encode_image(self, pil_image) -> np.ndarray:
        import torch

        m = self._load()
        with torch.no_grad():
            f = m.encode_image(self._preprocess(pil_image).unsqueeze(0))
        f = f / f.norm(dim=-1, keepdim=True)
        return f[0].cpu().numpy().astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        import torch

        m = self._load()
        with torch.no_grad():
            f = m.encode_text(self._tok([text]))
        f = f / f.norm(dim=-1, keepdim=True)
        return f[0].cpu().numpy().astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))
