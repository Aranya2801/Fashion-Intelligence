"""
Human parsing → garments from a photo of the user *wearing* an outfit.

Provider: SegFormer-B2 fine-tuned on ATR clothes parsing
(`mattmosaku/segformer_b2_clothes`, 18 labels) via Hugging Face transformers.
Weights are downloaded on first use on the user's machine; if transformers or
the weights are unavailable the provider reports `available = False`.

Pipeline
    label map ─► per-garment masks (upper clothes, pants, skirt, dress, shoes,
                 bag, scarf, hat) ─► morphological clean-up ─► largest component
             ─► garment_color.analyse_garment_colors(mask=…) per region
             ─► per-region crop sent to the perception provider for semantics
Also exposes skin masks (face, arms, legs) used to improve colour analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

ATR_LABELS = ["background", "hat", "hair", "sunglasses", "upper_clothes", "skirt", "pants", "dress", "belt",
              "left_shoe", "right_shoe", "face", "left_leg", "right_leg", "left_arm", "right_arm", "bag", "scarf"]
GARMENT_REGIONS = {
    "upper_clothes": ({4}, "top"), "pants": ({6}, "bottom"), "skirt": ({5}, "bottom"), "dress": ({7}, "top"),
    "shoes": ({9, 10}, "footwear"), "bag": ({16}, "accessory"), "scarf": ({17}, "accessory"), "hat": ({1}, "accessory"),
}
SKIN_LABELS = {11, 12, 13, 14, 15}


class HumanParser(Protocol):
    name: str

    @property
    def available(self) -> bool: ...

    def parse(self, rgb: np.ndarray) -> np.ndarray: ...   # HxW int label map (ATR indices)


class SegformerParser:
    name = "segformer_b2_clothes"

    def __init__(self, model_id: str = "mattmosaku/segformer_b2_clothes"):
        self.model_id = model_id
        self._m = None

    @property
    def available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        try:
            self._load()
            return True
        except Exception:
            return False

    def _load(self):
        if self._m is None:
            from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

            self._proc = SegformerImageProcessor.from_pretrained(self.model_id)
            self._m = AutoModelForSemanticSegmentation.from_pretrained(self.model_id).eval()
        return self._m

    def parse(self, rgb: np.ndarray) -> np.ndarray:
        import torch

        m = self._load()
        inputs = self._proc(images=rgb, return_tensors="pt")
        with torch.no_grad():
            logits = m(**inputs).logits
        up = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        return up.argmax(dim=1)[0].cpu().numpy().astype(np.int32)


@dataclass
class GarmentRegion:
    name: str
    slot: str
    mask: np.ndarray
    area_fraction: float
    bbox: tuple[int, int, int, int]       # x, y, w, h
    confidence: float


def _clean(mask: np.ndarray) -> np.ndarray:
    k = np.ones((5, 5), np.uint8)
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m.astype(bool)
    # keep components ≥ 15 % of the largest (shoes are two components)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= 0.15 * areas.max()]
    return np.isin(lab, keep)


def regions_from_labels(labels: np.ndarray, min_fraction: float = 0.004) -> list[GarmentRegion]:
    H, W = labels.shape
    out = []
    for name, (ids, slot) in GARMENT_REGIONS.items():
        raw = np.isin(labels, list(ids))
        if raw.mean() < min_fraction:
            continue
        m = _clean(raw)
        frac = float(m.mean())
        if frac < min_fraction:
            continue
        ys, xs = np.where(m)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        # confidence: how much of the raw prediction survived clean-up (fragmented masks are less reliable)
        conf = float(min(0.95, 0.5 + 0.5 * (m & raw).sum() / max(1, raw.sum())))
        out.append(GarmentRegion(name, slot, m, frac, bbox, round(conf, 3)))
    return out


def skin_mask(labels: np.ndarray) -> np.ndarray:
    return np.isin(labels, list(SKIN_LABELS))


def crop(rgb: np.ndarray, region: GarmentRegion, pad: float = 0.08, background=(245, 245, 245)) -> np.ndarray:
    """Garment crop on a neutral background — what the perception model sees for this region."""
    x, y, w, h = region.bbox
    px, py = int(w * pad), int(h * pad)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(rgb.shape[1], x + w + px), min(rgb.shape[0], y + h + py)
    out = np.full((y1 - y0, x1 - x0, 3), background, np.uint8)
    m = region.mask[y0:y1, x0:x1]
    out[m] = rgb[y0:y1, x0:x1][m]
    return out


def decompose_outfit_photo(rgb: np.ndarray, parser: HumanParser):
    """Return [(region, GarmentColorResult)] for each garment visible on the person."""
    from ai.vision.garment_color import analyse_garment_colors

    labels = parser.parse(rgb)
    results = []
    for r in regions_from_labels(labels):
        try:
            results.append((r, analyse_garment_colors(rgb, mask=r.mask, mask_confidence=r.confidence)))
        except ValueError:
            continue
    return labels, results
