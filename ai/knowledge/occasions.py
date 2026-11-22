"""
Occasion model: acceptable formality band, preferred aesthetics, and hard
practical rules (e.g. no shorts at an interview).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Occasion:
    key: str
    label: str
    formality: tuple[float, float]      # acceptable band for the ensemble mean
    preferred_aesthetics: tuple[str, ...] = ()
    disallowed_subcategories: tuple[str, ...] = ()
    max_formality_spread: float = 1.6   # max - min item formality before penalty
    indoor: bool = False


OCCASIONS: dict[str, Occasion] = {o.key: o for o in [
    Occasion("college", "College", (1.6, 3.2), ("casual", "korean_minimal", "smart_casual", "streetwear", "modern_minimal")),
    Occasion("office", "Office", (3.2, 4.5), ("business_casual", "smart_casual", "modern_classic", "quiet_luxury"),
             ("shorts", "tank_top", "joggers", "sandals", "running_shoes", "hoodie", "cargo_pants"), 1.4, True),
    Occasion("interview", "Interview", (3.8, 5.0), ("business_casual", "modern_classic"),
             ("shorts", "tank_top", "joggers", "sandals", "hoodie", "sweatshirt", "chunky_sneakers",
              "cargo_pants", "running_shoes", "canvas_sneakers", "puffer_jacket", "leather_jacket"), 1.2, True),
    Occasion("date", "Date", (2.6, 4.0), ("date_night", "modern_minimal", "quiet_luxury", "smart_casual", "edgy"),
             ("tank_top", "joggers", "running_shoes"), 1.6),
    Occasion("dinner", "Dinner", (2.8, 4.2), ("smart_casual", "quiet_luxury", "date_night", "old_money"),
             ("tank_top", "joggers", "running_shoes"), 1.5, True),
    Occasion("party", "Party", (2.0, 3.8), ("party", "edgy", "streetwear", "date_night"), ("running_shoes",), 1.8, True),
    Occasion("club", "Club", (2.0, 3.6), ("edgy", "party", "streetwear", "date_night"), ("sandals", "running_shoes"), 1.8, True),
    Occasion("wedding", "Wedding (guest)", (3.8, 5.0), ("modern_classic", "old_money", "quiet_luxury"),
             ("shorts", "tank_top", "joggers", "hoodie", "sweatshirt", "chunky_sneakers", "running_shoes",
              "canvas_sneakers", "cargo_pants", "t_shirt", "sandals"), 1.2),
    Occasion("travel", "Travel", (1.4, 3.0), ("travel", "athleisure", "casual", "korean_minimal"), (), 1.8),
    Occasion("airport", "Airport", (1.4, 3.0), ("travel", "athleisure", "modern_minimal", "korean_minimal"), (), 1.8),
    Occasion("casual_outing", "Casual outing", (1.6, 3.2), ("casual", "modern_minimal", "streetwear", "smart_casual"), (), 1.8),
    Occasion("vacation", "Vacation", (1.4, 3.2), ("european_minimal", "old_money", "travel", "casual"), (), 1.8),
    Occasion("beach", "Beach", (1.0, 2.4), ("travel", "casual"),
             ("blazer", "overcoat", "tailored_trousers", "derby_shoes", "oxford_shoes", "chelsea_boots",
              "leather_jacket", "turtleneck", "puffer_jacket"), 1.8),
    Occasion("gym", "Gym", (1.0, 1.6), ("athleisure",),
             ("jeans", "chinos", "tailored_trousers", "loafers", "chelsea_boots", "derby_shoes", "blazer",
              "leather_jacket", "oxford_shirt", "dress_shirt", "overcoat"), 1.0, True),
]}


def get(key: str) -> Occasion:
    return OCCASIONS[key]
