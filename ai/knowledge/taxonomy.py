"""
Menswear garment taxonomy with stylist-grade priors.

For every subcategory we record:
* slot               – which outfit slot it fills
* formality          – 1 athletic/lounge · 2 casual · 3 smart casual ·
                       4 business casual · 5 formal
* clo                – thermal insulation in clo units, approximated from the
                       ISO 9920 garment tables (ensemble ≈ 0.835·Σclo + 0.161)
* visual_weight      – perceived heaviness of the garment form (0..1),
                       independent of colour (colour weight is added later)
* structure          – 0 soft/unstructured … 1 tailored/structured
* aesthetics         – aesthetics it natively belongs to (affinity, not a rule)
* seasons            – natural seasons
* water_sensitive    – suede, canvas sneakers etc.

These are *priors*: a vision observation or user correction always overrides
them. They are deliberately coarse; see docs/methodology/knowledge-layer.md.
"""
from __future__ import annotations

from dataclasses import dataclass

from ai.core.types import Slot


@dataclass(frozen=True)
class SubcategorySpec:
    key: str
    slot: Slot
    formality: float
    clo: float
    visual_weight: float
    structure: float
    aesthetics: tuple[str, ...] = ()
    seasons: tuple[str, ...] = ("spring", "summer", "autumn", "winter")
    water_sensitive: bool = False
    layerable_under_outer: bool = True
    display: str = ""

    @property
    def label(self) -> str:
        return self.display or self.key.replace("_", " ")


ALL = ("spring", "summer", "autumn", "winter")
WARM = ("spring", "summer")
COOL = ("autumn", "winter")
TRANS = ("spring", "autumn", "winter")

_S = SubcategorySpec
SUBCATEGORIES: dict[str, SubcategorySpec] = {s.key: s for s in [
    # ---------------- tops -------------------------------------------------
    _S("t_shirt", Slot.TOP, 2.0, 0.08, 0.25, 0.1,
       ("modern_minimal", "casual", "streetwear", "korean_minimal", "athleisure", "european_minimal", "travel"), ALL, display="T-shirt"),
    _S("heavyweight_tee", Slot.TOP, 2.0, 0.10, 0.35, 0.25,
       ("modern_minimal", "streetwear", "korean_minimal", "quiet_luxury"), ALL),
    _S("polo", Slot.TOP, 2.8, 0.12, 0.3, 0.3,
       ("smart_casual", "old_money", "quiet_luxury", "modern_classic"), ALL),
    _S("knit_polo", Slot.TOP, 3.2, 0.15, 0.35, 0.35,
       ("quiet_luxury", "old_money", "date_night", "european_minimal", "smart_casual"), ALL),
    _S("oxford_shirt", Slot.TOP, 3.2, 0.25, 0.35, 0.5,
       ("smart_casual", "old_money", "modern_classic", "business_casual", "dark_academia"), ALL),
    _S("dress_shirt", Slot.TOP, 4.3, 0.22, 0.35, 0.7,
       ("business_casual", "modern_classic"), ALL),
    _S("linen_shirt", Slot.TOP, 2.8, 0.15, 0.3, 0.3,
       ("old_money", "quiet_luxury", "european_minimal", "travel"), WARM),
    _S("cuban_shirt", Slot.TOP, 2.4, 0.15, 0.35, 0.3,
       ("party", "streetwear", "date_night", "travel"), WARM),
    _S("mock_neck", Slot.TOP, 3.2, 0.25, 0.4, 0.4,
       ("modern_minimal", "date_night", "quiet_luxury", "korean_minimal", "edgy"), TRANS),
    _S("turtleneck", Slot.TOP, 3.4, 0.33, 0.5, 0.4,
       ("dark_academia", "quiet_luxury", "modern_minimal", "european_minimal"), COOL),
    _S("crewneck_sweater", Slot.TOP, 2.9, 0.28, 0.5, 0.3,
       ("old_money", "quiet_luxury", "modern_classic", "dark_academia", "smart_casual"), TRANS),
    _S("cardigan", Slot.TOP, 3.0, 0.3, 0.5, 0.25,
       ("dark_academia", "korean_minimal", "old_money"), TRANS),
    _S("hoodie", Slot.TOP, 1.5, 0.35, 0.6, 0.1,
       ("streetwear", "athleisure", "casual", "travel"), TRANS),
    _S("sweatshirt", Slot.TOP, 1.8, 0.3, 0.55, 0.15,
       ("streetwear", "casual", "athleisure", "korean_minimal"), TRANS),
    _S("tank_top", Slot.TOP, 1.0, 0.05, 0.15, 0.05, ("athleisure",), ("summer",)),
    # ---------------- outerwear -------------------------------------------
    _S("leather_jacket", Slot.OUTERWEAR, 2.8, 0.40, 0.85, 0.7,
       ("edgy", "date_night", "modern_minimal", "streetwear", "party"), TRANS, water_sensitive=False),
    _S("suede_jacket", Slot.OUTERWEAR, 3.0, 0.40, 0.7, 0.6,
       ("old_money", "quiet_luxury", "modern_classic"), ("spring", "autumn"), water_sensitive=True),
    _S("denim_jacket", Slot.OUTERWEAR, 2.2, 0.30, 0.6, 0.5,
       ("casual", "streetwear", "travel"), ("spring", "autumn")),
    _S("bomber_jacket", Slot.OUTERWEAR, 2.3, 0.35, 0.65, 0.4,
       ("streetwear", "modern_minimal", "korean_minimal", "edgy"), TRANS),
    _S("overshirt", Slot.OUTERWEAR, 2.7, 0.25, 0.45, 0.4,
       ("smart_casual", "modern_minimal", "european_minimal", "korean_minimal", "travel"), ("spring", "autumn", "summer")),
    _S("chore_jacket", Slot.OUTERWEAR, 2.6, 0.3, 0.5, 0.45,
       ("smart_casual", "european_minimal", "dark_academia"), ("spring", "autumn")),
    _S("harrington_jacket", Slot.OUTERWEAR, 2.8, 0.3, 0.5, 0.45,
       ("modern_classic", "smart_casual", "old_money"), ("spring", "autumn")),
    _S("blazer", Slot.OUTERWEAR, 4.0, 0.36, 0.7, 0.9,
       ("modern_classic", "business_casual", "old_money", "quiet_luxury", "smart_casual", "date_night"), TRANS),
    _S("unstructured_blazer", Slot.OUTERWEAR, 3.6, 0.3, 0.6, 0.6,
       ("smart_casual", "quiet_luxury", "european_minimal", "date_night"), ALL),
    _S("overcoat", Slot.OUTERWEAR, 4.0, 0.60, 0.9, 0.8,
       ("modern_classic", "quiet_luxury", "old_money", "dark_academia", "european_minimal"), ("autumn", "winter")),
    _S("trench_coat", Slot.OUTERWEAR, 3.8, 0.45, 0.85, 0.7,
       ("modern_classic", "european_minimal", "dark_academia"), ("spring", "autumn")),
    _S("puffer_jacket", Slot.OUTERWEAR, 1.8, 0.90, 0.95, 0.3,
       ("streetwear", "athleisure", "travel"), ("winter",)),
    _S("windbreaker", Slot.OUTERWEAR, 1.6, 0.2, 0.5, 0.2,
       ("athleisure", "streetwear", "travel"), ("spring", "autumn")),
    # ---------------- bottoms ----------------------------------------------
    _S("jeans", Slot.BOTTOM, 2.2, 0.24, 0.55, 0.4,
       ("casual", "modern_minimal", "streetwear", "smart_casual", "edgy", "travel", "korean_minimal"), ALL),
    _S("chinos", Slot.BOTTOM, 3.0, 0.22, 0.45, 0.45,
       ("smart_casual", "old_money", "modern_classic", "business_casual"), ALL),
    _S("tailored_trousers", Slot.BOTTOM, 4.0, 0.22, 0.45, 0.75,
       ("quiet_luxury", "modern_classic", "business_casual", "european_minimal", "date_night", "modern_minimal"), ALL),
    _S("pleated_trousers", Slot.BOTTOM, 3.8, 0.24, 0.5, 0.65,
       ("old_money", "quiet_luxury", "dark_academia", "korean_minimal"), ALL),
    _S("linen_trousers", Slot.BOTTOM, 3.0, 0.15, 0.4, 0.35,
       ("old_money", "quiet_luxury", "european_minimal", "travel"), WARM),
    _S("wide_trousers", Slot.BOTTOM, 2.8, 0.24, 0.6, 0.4,
       ("korean_minimal", "streetwear", "modern_minimal"), ALL),
    _S("cargo_pants", Slot.BOTTOM, 1.8, 0.25, 0.65, 0.3,
       ("streetwear", "edgy", "travel"), ALL),
    _S("joggers", Slot.BOTTOM, 1.3, 0.25, 0.5, 0.1,
       ("athleisure", "streetwear", "travel"), ALL),
    _S("shorts", Slot.BOTTOM, 1.8, 0.06, 0.3, 0.3, ("casual", "travel"), WARM),
    _S("tailored_shorts", Slot.BOTTOM, 2.5, 0.06, 0.3, 0.5,
       ("old_money", "european_minimal", "quiet_luxury"), WARM),
    # ---------------- footwear ---------------------------------------------
    _S("white_sneakers", Slot.FOOTWEAR, 2.3, 0.04, 0.35, 0.4,
       ("modern_minimal", "smart_casual", "casual", "korean_minimal", "european_minimal", "travel"), ALL,
       display="minimal sneakers"),
    _S("chunky_sneakers", Slot.FOOTWEAR, 1.8, 0.05, 0.7, 0.3,
       ("streetwear", "athleisure", "edgy"), ALL),
    _S("running_shoes", Slot.FOOTWEAR, 1.2, 0.04, 0.45, 0.2, ("athleisure",), ALL),
    _S("canvas_sneakers", Slot.FOOTWEAR, 1.9, 0.03, 0.3, 0.2,
       ("casual", "streetwear", "korean_minimal"), WARM + ("autumn",), water_sensitive=True),
    _S("loafers", Slot.FOOTWEAR, 3.8, 0.04, 0.45, 0.7,
       ("quiet_luxury", "old_money", "modern_classic", "european_minimal", "date_night", "dark_academia"), ALL),
    _S("suede_loafers", Slot.FOOTWEAR, 3.4, 0.04, 0.4, 0.6,
       ("quiet_luxury", "old_money", "european_minimal"), ("spring", "summer", "autumn"), water_sensitive=True),
    _S("chelsea_boots", Slot.FOOTWEAR, 3.5, 0.08, 0.6, 0.7,
       ("edgy", "date_night", "modern_classic", "modern_minimal", "dark_academia"), TRANS),
    _S("derby_shoes", Slot.FOOTWEAR, 4.0, 0.05, 0.55, 0.8,
       ("modern_classic", "business_casual", "dark_academia"), ALL),
    _S("oxford_shoes", Slot.FOOTWEAR, 4.8, 0.05, 0.55, 0.9, ("modern_classic", "business_casual"), ALL),
    _S("combat_boots", Slot.FOOTWEAR, 2.2, 0.1, 0.85, 0.6, ("edgy", "streetwear"), COOL),
    _S("sandals", Slot.FOOTWEAR, 1.3, 0.01, 0.2, 0.2, ("travel", "casual"), ("summer",)),
    # ---------------- accessories ------------------------------------------
    _S("watch_metal", Slot.ACCESSORY, 3.2, 0.0, 0.15, 0.8,
       ("modern_minimal", "quiet_luxury", "old_money", "modern_classic", "business_casual"), ALL, display="metal watch"),
    _S("watch_leather", Slot.ACCESSORY, 3.4, 0.0, 0.15, 0.7,
       ("old_money", "modern_classic", "dark_academia", "smart_casual"), ALL, display="leather-strap watch"),
    _S("belt_leather", Slot.ACCESSORY, 3.0, 0.0, 0.1, 0.7,
       ("smart_casual", "modern_classic", "old_money", "business_casual"), ALL, display="leather belt"),
    _S("crossbody_bag", Slot.ACCESSORY, 1.8, 0.0, 0.3, 0.4, ("streetwear", "korean_minimal", "travel"), ALL),
    _S("tote_bag", Slot.ACCESSORY, 2.5, 0.0, 0.3, 0.4, ("european_minimal", "korean_minimal"), ALL),
    _S("sunglasses", Slot.ACCESSORY, 2.5, 0.0, 0.1, 0.5,
       ("old_money", "edgy", "travel", "european_minimal"), WARM),
    _S("silver_chain", Slot.ACCESSORY, 2.0, 0.0, 0.1, 0.5, ("streetwear", "edgy", "party", "date_night"), ALL),
    _S("beanie", Slot.ACCESSORY, 1.8, 0.05, 0.2, 0.1, ("streetwear", "korean_minimal"), ("winter",)),
    _S("scarf", Slot.ACCESSORY, 3.0, 0.1, 0.3, 0.2, ("dark_academia", "old_money", "european_minimal"), ("winter",)),
]}


def spec(key: str) -> SubcategorySpec:
    try:
        return SUBCATEGORIES[key]
    except KeyError as exc:  # pragma: no cover - guarded by API validation
        raise KeyError(f"Unknown subcategory '{key}'. Known: {sorted(SUBCATEGORIES)}") from exc


def subcategories_for(slot: Slot) -> list[SubcategorySpec]:
    return [s for s in SUBCATEGORIES.values() if s.slot == slot]


WARDROBE_CATEGORIES: dict[str, list[str]] = {
    "T-shirts": ["t_shirt", "heavyweight_tee", "tank_top"],
    "Shirts": ["oxford_shirt", "dress_shirt", "linen_shirt", "cuban_shirt", "polo", "knit_polo"],
    "Jackets": ["leather_jacket", "suede_jacket", "denim_jacket", "bomber_jacket", "overshirt",
                "chore_jacket", "harrington_jacket", "blazer", "unstructured_blazer", "windbreaker"],
    "Coats": ["overcoat", "trench_coat", "puffer_jacket"],
    "Hoodies": ["hoodie", "sweatshirt"],
    "Sweaters": ["crewneck_sweater", "cardigan", "turtleneck", "mock_neck"],
    "Jeans": ["jeans"],
    "Trousers": ["chinos", "tailored_trousers", "pleated_trousers", "linen_trousers",
                 "wide_trousers", "cargo_pants", "joggers"],
    "Shorts": ["shorts", "tailored_shorts"],
    "Shoes": ["white_sneakers", "chunky_sneakers", "running_shoes", "canvas_sneakers", "loafers",
              "suede_loafers", "chelsea_boots", "derby_shoes", "oxford_shoes", "combat_boots", "sandals"],
    "Watches": ["watch_metal", "watch_leather"],
    "Bags": ["crossbody_bag", "tote_bag"],
    "Accessories": ["belt_leather", "sunglasses", "silver_chain", "beanie", "scarf"],
}


def wardrobe_category(subcategory: str) -> str:
    for cat, keys in WARDROBE_CATEGORIES.items():
        if subcategory in keys:
            return cat
    return "Accessories"
