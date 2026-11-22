"""
Deterministic garment colour & pattern measurement (OpenCV).

1. Foreground extraction
   * Uniform background (product / flat-lay shots): CIEDE2000 distance to the
     border colour, morphological clean-up, largest connected component.
   * Otherwise: GrabCut initialised with a 4 % inset rectangle.
2. Colour constancy: if the background is a light neutral it is used as a
   white reference (white-patch on the background); otherwise no correction
   is applied and confidence is reduced.
3. Colour clustering: k-means (k=5) in CIELAB on foreground pixels, clusters
   merged when ΔE00 < 7, clusters < 4 % dropped. Each cluster is mapped to
   the nearest named colour.
4. Pattern evidence: number of significant clusters, edge density and the
   gradient-orientation histogram (stripes → one dominant orientation, checks
   → two orthogonal peaks).

The outputs are *measurements*; semantic attributes (material, collar...)
come from the multimodal perception provider (llm/claude_vision.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ai.core.types import ColorObservation, Pattern
from ai.knowledge.colors import nearest_named
from ai.vision.color_science import (
    delta_e_2000,
    image_quality,
    lab_to_hex,
    lab_to_lch,
    linear_to_srgb,
    rgb_to_lab,
    srgb_to_linear,
)


@dataclass
class GarmentColorResult:
    mask: np.ndarray
    mask_method: str
    mask_confidence: float
    colors: list[ColorObservation]
    color_confidence: float
    pattern: Pattern
    pattern_confidence: float
    pattern_evidence: dict[str, float] = field(default_factory=dict)
    color_visual_weight: float = 0.5
    quality: dict[str, float] = field(default_factory=dict)
    white_balance: str = "none"


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask.astype(bool)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == i


def extract_foreground(rgb: np.ndarray) -> tuple[np.ndarray, str, float, np.ndarray]:
    h, w = rgb.shape[:2]
    b = max(4, min(h, w) // 40)
    border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                             rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
    border_lab = rgb_to_lab(border)
    bmed = np.median(border_lab, axis=0)
    bspread = float(np.median(delta_e_2000(border_lab, bmed)))
    if bspread < 6:
        de = delta_e_2000(rgb_to_lab(rgb), bmed)
        mask = (de > 12).astype(np.uint8)
        k = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        mask = _largest_component(mask)
        share = mask.mean()
        conf = 0.9 if 0.08 < share < 0.92 else 0.5
        return mask, "uniform_background", conf, bmed
    # GrabCut
    gc = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.04), int(h * 0.04), int(w * 0.92), int(h * 0.92))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    small = 1.0
    img = rgb
    if max(h, w) > 900:  # speed: run on a downscaled copy
        small = 900 / max(h, w)
        img = cv2.resize(rgb, (int(w * small), int(h * small)), interpolation=cv2.INTER_AREA)
        gc = np.zeros(img.shape[:2], np.uint8)
        rect = tuple(int(v * small) for v in rect)
    cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), gc, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    mask = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD))
    if small != 1.0:
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    mask = _largest_component(mask)
    share = mask.mean()
    conf = 0.7 if 0.1 < share < 0.9 else 0.4
    return mask, "grabcut", conf, bmed


def _white_reference(rgb: np.ndarray, bg_lab: np.ndarray, method: str) -> tuple[np.ndarray, str]:
    L, C, _ = lab_to_lch(bg_lab)
    if method != "uniform_background" or L < 60 or C > 22:  # beige backdrops >22 are left untouched
        return rgb, "none"
    # background assumed achromatic: von Kries scaling in linear RGB
    from ai.vision.color_science import lab_to_rgb
    bg_rgb = np.clip(lab_to_rgb(bg_lab).astype(np.float64) / 255.0, 1e-4, 1)
    bg_lin = srgb_to_linear(bg_rgb)
    gains = bg_lin.mean() / bg_lin
    lin = srgb_to_linear(rgb.astype(np.float64) / 255.0)
    out = (linear_to_srgb(np.clip(lin * gains, 0, 1)) * 255).round().astype(np.uint8)
    return out, "background_white_reference"


def _orientation_peaks(gray: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)[mask]
    ang = (np.degrees(np.arctan2(gy, gx))[mask]) % 180
    if mag.size < 100 or mag.sum() == 0:
        return 0.0, 0.0, 0.0
    hist, _ = np.histogram(ang, bins=12, range=(0, 180), weights=mag)
    hist = hist / hist.sum()
    order = np.argsort(hist)[::-1]
    p1, p2 = hist[order[0]], hist[order[1]]
    sep = abs(int(order[0]) - int(order[1])) * 15
    sep = min(sep, 180 - sep)
    return float(p1), float(p2), float(sep)


def analyse_garment_colors(rgb: np.ndarray, k: int = 5, mask: np.ndarray | None = None,
                           mask_confidence: float = 0.85) -> GarmentColorResult:
    """`mask` (optional): a garment mask from human parsing; skips foreground extraction."""
    q = image_quality(rgb)
    if mask is None:
        mask, method, mconf, bg_lab = extract_foreground(rgb)
        img, wb = _white_reference(rgb, bg_lab, method)
    else:
        mask, method, mconf = mask.astype(bool), "human_parsing", mask_confidence
        from ai.vision.color_science import shades_of_gray
        wbr = shades_of_gray(rgb, p=6, mask=~mask)   # illuminant from everything that is not the garment
        img, wb = wbr.image, "shades_of_gray_scene"

    px = img[mask]
    if px.shape[0] < 200:
        raise ValueError("Garment region too small; crop closer to the item.")
    rng = np.random.default_rng(0)  # deterministic subsample
    if px.shape[0] > 20000:
        px = px[rng.choice(px.shape[0], 20000, replace=False)]
    lab = rgb_to_lab(px).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.3)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(lab, k, None, crit, 4, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    clusters = [(centers[i].astype(np.float64), float(np.mean(labels == i))) for i in range(k)]
    clusters.sort(key=lambda c: -c[1])
    merged: list[list] = []
    for c, s in clusters:
        for m in merged:
            if delta_e_2000(c, m[0]) < 7:
                m[0] = (m[0] * m[1] + c * s) / (m[1] + s)
                m[1] += s
                break
        else:
            merged.append([c, s])
    merged = [m for m in merged if m[1] >= 0.04]
    merged.sort(key=lambda m: -m[1])

    colors = []
    for c, s in merged:
        named, de = nearest_named(c)
        colors.append(ColorObservation(
            hex=lab_to_hex(c), lab=tuple(round(float(v), 2) for v in c), name=named.name,
            family=named.family, proportion=round(s, 3), delta_e_to_name=round(de, 1),
        ))

    color_conf = mconf * q["overall"] * (1.0 if wb != "none" else 0.85)
    color_conf *= 1.0 if colors[0].delta_e_to_name < 10 else 0.85

    # pattern evidence
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 150) > 0
    inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    edge_density = float(edges[inner].mean()) if inner.any() else 0.0
    significant = sum(1 for c in colors if c.proportion >= 0.12)
    p1, p2, sep = _orientation_peaks(gray, inner if inner.any() else mask)
    ev = {"edge_density": round(edge_density, 4), "significant_colors": significant,
          "orient_peak1": round(p1, 3), "orient_peak2": round(p2, 3), "orient_sep_deg": sep}
    if significant <= 1 and edge_density < 0.04:
        pattern, pconf = Pattern.SOLID, 0.85
    elif significant <= 1:
        pattern, pconf = Pattern.TEXTURED, 0.55
    elif p1 > 0.28 and p2 < 0.6 * p1:
        pattern, pconf = Pattern.STRIPE, 0.6
    elif p1 > 0.18 and p2 > 0.7 * p1 and 75 <= sep <= 105:
        pattern, pconf = Pattern.CHECK, 0.6
    elif edge_density > 0.08:
        pattern, pconf = Pattern.GRAPHIC, 0.45
    else:
        # two colour blocks with low edge density: colour-blocked / trims — treat as solid+accent
        pattern, pconf = Pattern.SOLID, 0.5

    # colour visual weight: darker and more saturated colours read heavier
    vw = 0.0
    for c in colors:
        L, C, _ = lab_to_lch(c.lab)
        vw += c.proportion * (0.65 * (1 - L / 100) + 0.35 * min(1.0, C / 60))
    return GarmentColorResult(
        mask=mask, mask_method=method, mask_confidence=mconf, colors=colors,
        color_confidence=round(float(color_conf), 3), pattern=pattern, pattern_confidence=pconf,
        pattern_evidence=ev, color_visual_weight=round(float(vw), 3), quality=q, white_balance=wb,
    )
