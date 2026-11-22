"""
Named menswear colour library and colour-family logic.

Each colour is defined by a representative sRGB hex (converted to CIELAB at
import time). Observed garment colours are mapped to the nearest named colour
with CIEDE2000; the raw Lab measurement is always kept alongside the name.

`temperature` is the conventional warm/cool reading used by stylists
(-1 cool … +1 warm, 0 = neither). It is *derived* from the hue angle in LCh
for chromatic colours and set explicitly for neutrals, whose temperature is
weak and mostly perceived through their undertone (e.g. cream vs. optic white).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ai.vision.color_science import delta_e_2000, hex_to_lab, lab_to_lch


@dataclass(frozen=True)
class NamedColor:
    name: str
    hex: str
    family: str
    neutral: bool
    temperature_override: float | None = None

    @property
    def lab(self) -> tuple[float, float, float]:
        return _lab(self.hex)

    @property
    def lch(self) -> tuple[float, float, float]:
        return lab_to_lch(self.lab)

    @property
    def temperature(self) -> float:
        if self.temperature_override is not None:
            return self.temperature_override
        return hue_temperature(self.lch[2], self.lch[1])


@lru_cache(maxsize=512)
def _lab(hex_: str) -> tuple[float, float, float]:
    return hex_to_lab(hex_)


def hue_temperature(hue_deg: float, chroma: float) -> float:
    """
    Map an LCh hue angle to a warm/cool reading in [-1, 1].
    Warm pole ≈ 60° (orange), cool pole ≈ 240° (blue). Scaled by chroma so
    near-greys read as ~0.
    """
    t = math.cos(math.radians(hue_deg - 60.0))
    return float(t * min(1.0, chroma / 30.0))


_C = NamedColor
COLOR_LIBRARY: list[NamedColor] = [
    # --- neutrals -----------------------------------------------------------
    _C("black", "#111111", "neutral", True, 0.0),
    _C("charcoal", "#36393d", "neutral", True, -0.1),
    _C("graphite", "#4a4d52", "neutral", True, -0.1),
    _C("mid grey", "#80848a", "neutral", True, -0.1),
    _C("heather grey", "#a7a9ac", "neutral", True, -0.05),
    _C("light grey", "#c9cbcd", "neutral", True, -0.05),
    _C("optic white", "#f7f8fa", "neutral", True, -0.2),
    _C("off-white", "#f1ede4", "neutral", True, 0.2),
    _C("cream", "#ece3cf", "neutral", True, 0.4),
    _C("ecru", "#d9ccb0", "neutral", True, 0.45),
    _C("stone", "#bdb29e", "neutral", True, 0.3),
    _C("taupe", "#8b7d6b", "neutral", True, 0.3),
    _C("navy", "#1c2541", "neutral", True, -0.5),
    _C("midnight", "#141b2d", "neutral", True, -0.5),
    # --- earth --------------------------------------------------------------
    _C("camel", "#b08350", "earth", False),
    _C("tan", "#c39a6b", "earth", False),
    _C("khaki", "#b8a77a", "earth", False),
    _C("sand", "#d3c09a", "earth", False),
    _C("chocolate", "#4a3125", "earth", False),
    _C("dark brown", "#3b2a20", "earth", False),
    _C("cognac", "#8a4b2a", "earth", False),
    _C("rust", "#a0482a", "earth", False),
    _C("terracotta", "#c06a4a", "earth", False),
    _C("olive", "#5d6236", "earth", False),
    _C("military green", "#4b5320", "earth", False),
    _C("sage", "#9caf88", "green", False),
    # --- greens -------------------------------------------------------------
    _C("forest green", "#22412f", "green", False),
    _C("bottle green", "#0f3b2e", "green", False),
    _C("emerald", "#1f7a4d", "green", False),
    _C("mint", "#b7e4c7", "green", False),
    # --- blues --------------------------------------------------------------
    _C("indigo", "#26344f", "blue", False),
    _C("dark denim", "#2d3c55", "blue", False),
    _C("mid denim", "#5374a0", "blue", False),
    _C("light wash denim", "#9db4d1", "blue", False),
    _C("cobalt", "#1f4fb4", "blue", False),
    _C("royal blue", "#2a52be", "blue", False),
    _C("powder blue", "#b8cfe6", "blue", False),
    _C("sky blue", "#87b6e0", "blue", False),
    _C("slate blue", "#5a6f8c", "blue", False),
    _C("teal", "#1d6a6e", "blue", False),
    # --- reds / pinks / purples ---------------------------------------------
    _C("burgundy", "#5c1f2b", "red", False),
    _C("oxblood", "#4a1c1f", "red", False),
    _C("brick red", "#8e3b2f", "red", False),
    _C("red", "#c1272d", "red", False),
    _C("dusty pink", "#d4a5a5", "red", False),
    _C("plum", "#5a2a4b", "purple", False),
    _C("lavender", "#b9a7d1", "purple", False),
    # --- yellows / oranges ---------------------------------------------------
    _C("mustard", "#c99a2e", "yellow", False),
    _C("butter yellow", "#efdc9a", "yellow", False),
    _C("orange", "#e0682b", "orange", False),
    _C("burnt orange", "#b5541f", "orange", False),
    _C("neon green", "#7cf03c", "green", False),
]
BY_NAME = {c.name: c for c in COLOR_LIBRARY}
_LAB_MATRIX = np.array([c.lab for c in COLOR_LIBRARY])


def nearest_named(lab) -> tuple[NamedColor, float]:
    d = delta_e_2000(np.asarray(lab)[None, :], _LAB_MATRIX)
    i = int(np.argmin(d))
    return COLOR_LIBRARY[i], float(d[i])


def is_neutral(lab, chroma_threshold: float = 12.0) -> bool:
    _, C, _ = lab_to_lch(lab)
    return C < chroma_threshold


def color_by_name(name: str) -> NamedColor:
    return BY_NAME[name]
