"""
Aesthetic prototypes.

An aesthetic is modelled as a *prototype in an interpretable attribute space*
rather than as a label: target formality band, fit affinities, colour strategy
(neutral share, accent budget, chroma level, internal contrast), pattern
tolerance, structure and visual weight, plus preferred colour families.

Style compatibility (ranking/scorers.py) measures the distance between an
outfit's realised attributes and the prototype. Subcategory affinity comes from
the taxonomy, so adding a garment there automatically teaches every aesthetic.
"""
from __future__ import annotations

from dataclasses import dataclass

from ai.core.types import Fit


@dataclass(frozen=True)
class AestheticPrototype:
    key: str
    label: str
    formality: tuple[float, float]
    fit_affinity: dict[Fit, float]
    neutral_share: float              # target share of neutral colour area 0..1
    max_accents: int                  # chromatic (non-neutral) colours allowed
    chroma_target: float              # mean CIELAB chroma target
    contrast_target: float            # internal ΔL* spread target, normalised 0..1
    pattern_tolerance: float          # 0 = solids only … 1 = pattern-forward
    structure_target: float           # 0 soft … 1 tailored
    visual_weight_target: float
    families: tuple[str, ...] = ()
    description: str = ""


F = Fit
AESTHETICS: dict[str, AestheticPrototype] = {a.key: a for a in [
    AestheticPrototype(
        "modern_minimal", "Modern Minimal", (2.0, 3.6),
        {F.SLIM: 0.6, F.REGULAR: 1.0, F.RELAXED: 0.3, F.OVERSIZED: -0.6},
        0.85, 1, 8, 0.55, 0.1, 0.5, 0.45, ("neutral",),
        "Clean lines, neutral palette, few elements, controlled contrast."),
    AestheticPrototype(
        "quiet_luxury", "Quiet Luxury", (3.0, 4.3),
        {F.SLIM: 0.4, F.REGULAR: 1.0, F.RELAXED: 0.6, F.OVERSIZED: -0.5},
        0.9, 1, 10, 0.35, 0.15, 0.6, 0.5, ("neutral", "earth"),
        "Tonal, low-contrast, texture-led neutrals; nothing logo-driven."),
    AestheticPrototype(
        "old_money", "Old Money", (3.0, 4.5),
        {F.SLIM: 0.3, F.REGULAR: 1.0, F.RELAXED: 0.5, F.OVERSIZED: -0.8},
        0.75, 2, 16, 0.45, 0.35, 0.65, 0.5, ("neutral", "earth", "blue", "green"),
        "Heritage classics: navy, cream, camel, oxford cloth, loafers."),
    AestheticPrototype(
        "smart_casual", "Smart Casual", (2.6, 3.8),
        {F.SLIM: 0.6, F.REGULAR: 1.0, F.RELAXED: 0.4, F.OVERSIZED: -0.4},
        0.7, 2, 14, 0.5, 0.3, 0.55, 0.5, ("neutral", "earth", "blue"),
        "Elevated casual: collared or knit tops, chinos or dark denim, clean shoes."),
    AestheticPrototype(
        "modern_classic", "Modern Classic", (3.2, 4.6),
        {F.SLIM: 0.7, F.REGULAR: 1.0, F.RELAXED: 0.2, F.OVERSIZED: -0.8},
        0.75, 2, 14, 0.6, 0.3, 0.8, 0.55, ("neutral", "blue", "earth"),
        "Tailoring-led wardrobe updated with contemporary fits."),
    AestheticPrototype(
        "streetwear", "Streetwear", (1.2, 2.6),
        {F.SLIM: -0.3, F.REGULAR: 0.5, F.RELAXED: 1.0, F.OVERSIZED: 0.9},
        0.55, 2, 22, 0.65, 0.7, 0.3, 0.7, ("neutral", "green", "earth", "red", "orange"),
        "Relaxed volumes, sneakers, graphic or utility elements."),
    AestheticPrototype(
        "dark_academia", "Dark Academia", (2.8, 4.2),
        {F.SLIM: 0.3, F.REGULAR: 1.0, F.RELAXED: 0.6, F.OVERSIZED: -0.2},
        0.6, 2, 14, 0.4, 0.5, 0.55, 0.65, ("earth", "green", "red", "neutral"),
        "Deep earth tones, knits, tweed and check, boots and loafers."),
    AestheticPrototype(
        "korean_minimal", "Korean-inspired Minimal", (2.0, 3.4),
        {F.SLIM: -0.1, F.REGULAR: 0.7, F.RELAXED: 1.0, F.OVERSIZED: 0.4},
        0.85, 1, 9, 0.45, 0.15, 0.35, 0.5, ("neutral", "blue", "green"),
        "Soft, relaxed silhouettes in muted neutrals; wide trousers, layered knits."),
    AestheticPrototype(
        "athleisure", "Athleisure", (1.0, 2.2),
        {F.SLIM: 0.5, F.REGULAR: 1.0, F.RELAXED: 0.7, F.OVERSIZED: 0.3},
        0.7, 2, 16, 0.5, 0.3, 0.15, 0.45, ("neutral", "blue", "green"),
        "Performance materials and sport references worn as everyday clothes."),
    AestheticPrototype(
        "edgy", "Edgy", (1.8, 3.4),
        {F.SLIM: 1.0, F.REGULAR: 0.7, F.RELAXED: 0.4, F.OVERSIZED: 0.2},
        0.85, 1, 6, 0.75, 0.3, 0.6, 0.75, ("neutral",),
        "Black-dominant, leather and hardware, high contrast, boots."),
    AestheticPrototype(
        "casual", "Casual", (1.6, 2.8),
        {F.SLIM: 0.5, F.REGULAR: 1.0, F.RELAXED: 0.7, F.OVERSIZED: 0.1},
        0.6, 2, 18, 0.5, 0.5, 0.3, 0.5, (),
        "Comfortable everyday dressing without a strong point of view."),
    AestheticPrototype(
        "date_night", "Date Night", (2.8, 4.0),
        {F.SLIM: 0.9, F.REGULAR: 1.0, F.RELAXED: 0.2, F.OVERSIZED: -0.6},
        0.8, 1, 10, 0.55, 0.2, 0.65, 0.6, ("neutral", "red", "earth"),
        "Dark, considered and tactile; one point of interest; sharp footwear."),
    AestheticPrototype(
        "business_casual", "Business Casual", (3.6, 4.6),
        {F.SLIM: 0.7, F.REGULAR: 1.0, F.RELAXED: 0.1, F.OVERSIZED: -1.0},
        0.75, 2, 12, 0.5, 0.25, 0.8, 0.5, ("neutral", "blue"),
        "Office-ready without a suit: shirts, trousers, knitwear, leather shoes."),
    AestheticPrototype(
        "european_minimal", "European Minimal", (2.6, 4.0),
        {F.SLIM: 0.4, F.REGULAR: 1.0, F.RELAXED: 0.7, F.OVERSIZED: -0.2},
        0.85, 1, 10, 0.45, 0.15, 0.55, 0.5, ("neutral", "earth", "blue"),
        "Relaxed tailoring, linen, suede, tonal neutrals."),
    AestheticPrototype(
        "travel", "Travel", (1.6, 3.0),
        {F.SLIM: 0.2, F.REGULAR: 1.0, F.RELAXED: 0.8, F.OVERSIZED: 0.2},
        0.7, 2, 14, 0.4, 0.3, 0.35, 0.45, ("neutral", "earth", "blue"),
        "Comfortable, packable, layer-friendly and forgiving of creases."),
    AestheticPrototype(
        "party", "Party", (2.2, 3.8),
        {F.SLIM: 0.8, F.REGULAR: 1.0, F.RELAXED: 0.6, F.OVERSIZED: 0.3},
        0.5, 3, 24, 0.7, 0.7, 0.5, 0.65, (),
        "Permission for one statement: colour, sheen or print."),
]}


def get(key: str) -> AestheticPrototype:
    return AESTHETICS[key]


# Roles requested by the product spec (section 13) → how to pick the aesthetic.
LOOK_ROLES = {
    "best_overall": "Highest overall compatibility across all aesthetics",
    "minimal": "Best-scoring minimal aesthetic (Modern / Korean / European Minimal, Quiet Luxury)",
    "smart_casual": "Smart Casual / Modern Classic",
    "street": "Streetwear / Edgy / Athleisure",
    "experimental": "High novelty vs. learned preferences while staying above a quality floor",
}
ROLE_AESTHETICS = {
    "minimal": ["modern_minimal", "quiet_luxury", "korean_minimal", "european_minimal"],
    "smart_casual": ["smart_casual", "modern_classic", "old_money", "business_casual"],
    "street": ["streetwear", "edgy", "athleisure", "casual"],
}
