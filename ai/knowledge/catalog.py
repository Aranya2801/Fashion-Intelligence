"""
Canonical-piece catalogue.

When the wardrobe lacks a piece needed for a strong look, the generator may
propose a *canonical* item ("cream crewneck sweater") marked `owned=False`.
The catalogue is the cross product of each subcategory with the colours in
which menswear staples are conventionally made. It is knowledge, not a list of
outfits: which pieces combine is decided entirely by the ranking engine.
"""
from __future__ import annotations

from functools import lru_cache

from ai.core.types import ColorObservation, Fit, Garment, Pattern
from ai.knowledge.colors import BY_NAME
from ai.knowledge.taxonomy import SUBCATEGORIES, spec
from ai.vision.color_science import lab_to_lch

STAPLE_COLORS: dict[str, list[str]] = {
    "t_shirt": ["optic white", "off-white", "black", "heather grey", "navy", "cream", "olive", "charcoal"],
    "heavyweight_tee": ["off-white", "black", "charcoal", "cream", "olive"],
    "polo": ["navy", "optic white", "cream", "forest green"],
    "knit_polo": ["cream", "navy", "black", "camel", "chocolate"],
    "oxford_shirt": ["optic white", "powder blue", "cream"],
    "dress_shirt": ["optic white", "powder blue"],
    "linen_shirt": ["optic white", "ecru", "sky blue", "sage"],
    "cuban_shirt": ["black", "cream", "rust"],
    "mock_neck": ["black", "cream", "charcoal", "navy", "chocolate"],
    "turtleneck": ["black", "cream", "charcoal", "camel"],
    "crewneck_sweater": ["cream", "navy", "heather grey", "camel", "bottle green", "charcoal"],
    "cardigan": ["chocolate", "navy", "ecru"],
    "hoodie": ["heather grey", "black", "off-white", "olive"],
    "sweatshirt": ["heather grey", "navy", "off-white", "sage"],
    "leather_jacket": ["black", "dark brown"],
    "suede_jacket": ["tan", "chocolate"],
    "denim_jacket": ["mid denim", "dark denim", "black"],
    "bomber_jacket": ["black", "olive", "navy"],
    "overshirt": ["olive", "stone", "navy", "black", "chocolate"],
    "chore_jacket": ["navy", "ecru", "olive"],
    "harrington_jacket": ["stone", "navy", "bottle green"],
    "blazer": ["navy", "charcoal", "black"],
    "unstructured_blazer": ["navy", "taupe", "olive", "stone"],
    "overcoat": ["camel", "charcoal", "navy", "black"],
    "trench_coat": ["khaki", "stone", "navy"],
    "puffer_jacket": ["black", "olive"],
    "windbreaker": ["black", "navy"],
    "jeans": ["dark denim", "mid denim", "black", "light wash denim", "off-white"],
    "chinos": ["stone", "navy", "olive", "khaki"],
    "tailored_trousers": ["charcoal", "black", "navy", "taupe", "cream"],
    "pleated_trousers": ["charcoal", "cream", "chocolate", "stone"],
    "linen_trousers": ["ecru", "sand", "navy"],
    "wide_trousers": ["black", "charcoal", "stone", "off-white"],
    "cargo_pants": ["olive", "black", "khaki"],
    "joggers": ["heather grey", "black", "navy"],
    "shorts": ["navy", "stone", "olive"],
    "tailored_shorts": ["stone", "navy", "ecru"],
    "white_sneakers": ["optic white", "off-white"],
    "chunky_sneakers": ["off-white", "black", "light grey"],
    "running_shoes": ["black", "light grey"],
    "canvas_sneakers": ["off-white", "black"],
    "loafers": ["black", "dark brown", "cognac"],
    "suede_loafers": ["chocolate", "tan"],
    "chelsea_boots": ["black", "dark brown", "chocolate"],
    "derby_shoes": ["black", "dark brown"],
    "oxford_shoes": ["black"],
    "combat_boots": ["black"],
    "sandals": ["dark brown", "black"],
    "watch_metal": ["light grey"],
    "watch_leather": ["dark brown", "black"],
    "belt_leather": ["dark brown", "black"],
    "crossbody_bag": ["black"],
    "tote_bag": ["ecru", "black"],
    "sunglasses": ["black", "dark brown"],
    "silver_chain": ["light grey"],
    "beanie": ["black", "charcoal"],
    "scarf": ["camel", "charcoal"],
}

DEFAULT_FIT = {
    "hoodie": Fit.RELAXED, "sweatshirt": Fit.RELAXED, "wide_trousers": Fit.RELAXED, "cargo_pants": Fit.RELAXED,
    "chunky_sneakers": Fit.REGULAR, "puffer_jacket": Fit.RELAXED, "cardigan": Fit.RELAXED,
}
DEFAULT_MATERIAL = {
    "leather_jacket": "leather", "suede_jacket": "suede", "denim_jacket": "denim", "jeans": "denim",
    "crewneck_sweater": "wool", "turtleneck": "wool", "cardigan": "wool", "knit_polo": "cotton knit",
    "linen_shirt": "linen", "linen_trousers": "linen", "overcoat": "wool", "suede_loafers": "suede",
    "loafers": "leather", "chelsea_boots": "leather", "derby_shoes": "leather", "oxford_shoes": "leather",
    "t_shirt": "cotton", "heavyweight_tee": "cotton", "oxford_shirt": "cotton", "chinos": "cotton",
    "puffer_jacket": "nylon", "windbreaker": "nylon", "tailored_trousers": "wool", "canvas_sneakers": "canvas",
}


def make_garment(subcategory: str, color_name: str, *, owned: bool = False, fit: Fit | None = None,
                 pattern: Pattern = Pattern.SOLID, material: str | None = None, gid: str | None = None,
                 name: str | None = None) -> Garment:
    s = spec(subcategory)
    c = BY_NAME[color_name]
    L, C, _ = lab_to_lch(c.lab)
    cvw = 0.65 * (1 - L / 100) + 0.35 * min(1.0, C / 60)
    mat = material or DEFAULT_MATERIAL.get(subcategory)
    kw = {"id": gid} if gid else {}
    return Garment(
        **kw,
        name=name or f"{color_name} {s.label}",
        slot=s.slot, subcategory=subcategory,
        dominant_color=ColorObservation(hex=c.hex, lab=c.lab, name=c.name, family=c.family),
        pattern=pattern, material=mat, fit=fit or DEFAULT_FIT.get(subcategory, Fit.REGULAR),
        formality=s.formality, seasons=list(s.seasons),
        visual_weight=round(0.6 * s.visual_weight + 0.4 * cvw, 3),
        aesthetics=list(s.aesthetics), clo=s.clo, water_sensitive=s.water_sensitive, owned=owned,
        confidence={"subcategory": 1.0, "color": 1.0}, provenance={},
    )


@lru_cache(maxsize=1)
def catalog() -> tuple[Garment, ...]:
    out = []
    for sub, colors in STAPLE_COLORS.items():
        if sub not in SUBCATEGORIES:
            continue
        for col in colors:
            out.append(make_garment(sub, col, owned=False, gid=f"cat:{sub}:{col.replace(' ', '_')}"))
    return tuple(out)
