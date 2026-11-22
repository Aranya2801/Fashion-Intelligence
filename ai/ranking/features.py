"""
Outfit-level feature extraction shared by scorers, embeddings and the
preference model. Every feature has a stylist meaning; see
docs/methodology/scoring.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ai.core.types import Garment, Outfit, Pattern, Slot
from ai.knowledge.colors import BY_NAME
from ai.knowledge.taxonomy import spec
from ai.vision.color_science import delta_e_2000, lab_to_lch

# Approximate share of the visual field each slot occupies in a full-length view.
AREA = {Slot.OUTERWEAR: 0.36, Slot.TOP: 0.24, Slot.BOTTOM: 0.30, Slot.FOOTWEAR: 0.07, Slot.ACCESSORY: 0.03}


def area_weights(outfit: Outfit) -> dict[str, float]:
    has_outer = outfit.first(Slot.OUTERWEAR) is not None
    w = {}
    for g in outfit.items:
        a = AREA[g.slot]
        if g.slot == Slot.TOP and not has_outer:
            a = AREA[Slot.TOP] + AREA[Slot.OUTERWEAR] * 0.8
        if g.slot == Slot.TOP and has_outer:
            a = 0.14  # mostly covered; still visible at the chest
        w[g.id] = a
    tot = sum(w.values()) or 1.0
    return {k: v / tot for k, v in w.items()}


def is_neutral_item(g: Garment) -> bool:
    named = BY_NAME.get(g.dominant_color.name)
    if named is not None:
        return named.neutral
    return lab_to_lch(g.dominant_color.lab)[1] < 12


def chroma(g: Garment) -> float:
    return lab_to_lch(g.dominant_color.lab)[1]


def lightness(g: Garment) -> float:
    return float(g.dominant_color.lab[0])


def hue(g: Garment) -> float:
    return lab_to_lch(g.dominant_color.lab)[2]


def de(a: Garment, b: Garment) -> float:
    return float(delta_e_2000(np.array(a.dominant_color.lab), np.array(b.dominant_color.lab)))


def hue_gap(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360
    return min(d, 360 - d)


@dataclass
class OutfitFeatures:
    mean_formality: float
    formality_spread: float
    neutral_share: float
    accent_count: int
    mean_chroma: float
    lightness_spread: float
    pattern_count: int
    structure: float
    upper_weight: float
    lower_weight: float
    clo_sum: float


def extract(outfit: Outfit) -> OutfitFeatures:
    w = area_weights(outfit)
    main = [g for g in outfit.items if g.slot != Slot.ACCESSORY]
    forms = [g.formality for g in main] or [2.0]
    neutral_share = sum(w[g.id] for g in outfit.items if is_neutral_item(g))
    accents = {g.dominant_color.name for g in outfit.items if not is_neutral_item(g) and g.slot != Slot.ACCESSORY}
    mc = sum(w[g.id] * chroma(g) for g in outfit.items)
    Ls = [lightness(g) for g in main] or [50]
    pats = sum(1 for g in main if g.pattern not in (Pattern.SOLID, Pattern.TEXTURED))
    struct = float(np.mean([spec(g.subcategory).structure for g in main])) if main else 0.5
    upper = sum(g.visual_weight * w[g.id] for g in outfit.items if g.slot in (Slot.OUTERWEAR, Slot.TOP))
    lower = sum(g.visual_weight * w[g.id] for g in outfit.items if g.slot in (Slot.BOTTOM, Slot.FOOTWEAR))
    return OutfitFeatures(
        mean_formality=float(np.average(forms, weights=[w[g.id] for g in main]) if main else 2.0),
        formality_spread=float(max(forms) - min(forms)),
        neutral_share=float(neutral_share),
        accent_count=len(accents),
        mean_chroma=float(mc),
        lightness_spread=float((max(Ls) - min(Ls)) / 100.0),
        pattern_count=pats,
        structure=struct,
        upper_weight=float(upper),
        lower_weight=float(lower),
        clo_sum=float(sum(g.clo for g in outfit.items)),
    )
