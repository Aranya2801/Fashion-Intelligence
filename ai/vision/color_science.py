"""
Colour science primitives (no external colour library required).

Implements:
* sRGB <-> linear RGB <-> CIE XYZ (D65) <-> CIELAB <-> LCh(ab)
* CIEDE2000 colour difference (Sharma, Wu & Dalal, 2005), vectorised
* Individual Typology Angle (ITA°) for skin colour (Chardon et al., 1991)
* Shades-of-Grey illuminant estimation / white balance (Finlayson & Trezzi, 2004)
* Image quality measures that feed confidence estimates

All arrays are float64 unless stated. Images are expected as RGB uint8 HxWx3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# D65 reference white (2° observer)
_WHITE_D65 = np.array([0.95047, 1.00000, 1.08883])
_M_RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_M_XYZ2RGB = np.linalg.inv(_M_RGB2XYZ)
_EPS = 216 / 24389
_KAPPA = 24389 / 27


# --------------------------------------------------------------------------- #
# Conversions
# --------------------------------------------------------------------------- #
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb: (..., 3) in 0..255 (uint8 or float). Returns (..., 3) Lab."""
    rgb = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = srgb_to_linear(rgb)
    xyz = lin @ _M_RGB2XYZ.T
    xyz_n = xyz / _WHITE_D65
    f = np.where(xyz_n > _EPS, np.cbrt(xyz_n), (_KAPPA * xyz_n + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float64)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200
    f = np.stack([fx, fy, fz], axis=-1)
    f3 = f ** 3
    xyz_n = np.where(f3 > _EPS, f3, (116 * f - 16) / _KAPPA)
    xyz = xyz_n * _WHITE_D65
    lin = xyz @ _M_XYZ2RGB.T
    return np.round(linear_to_srgb(lin) * 255).astype(np.int64)


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_to_hex(rgb) -> str:
    r, g, b = [int(max(0, min(255, round(float(x))))) for x in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_lab(h: str) -> tuple[float, float, float]:
    L, a, b = rgb_to_lab(np.array(hex_to_rgb(h)))
    return float(L), float(a), float(b)


def lab_to_hex(lab) -> str:
    return rgb_to_hex(lab_to_rgb(np.array(lab)))


def lab_to_lch(lab) -> tuple[float, float, float]:
    L, a, b = [float(x) for x in lab]
    C = math.hypot(a, b)
    h = math.degrees(math.atan2(b, a)) % 360
    return L, C, h


# --------------------------------------------------------------------------- #
# CIEDE2000
# --------------------------------------------------------------------------- #
def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray, kL=1.0, kC=1.0, kH=1.0) -> np.ndarray:
    """Vectorised CIEDE2000. lab1, lab2 broadcastable (..., 3)."""
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cbar**7 / (Cbar**7 + 25.0**7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360

    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, dhp)
    dhp = np.where(dhp < -180, dhp + 360, dhp)
    dhp = np.where(C1p * C2p == 0, 0.0, dhp)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2)

    Lbarp = (L1 + L2) / 2
    Cbarp = (C1p + C2p) / 2
    hsum = h1p + h2p
    hbarp = np.where(
        C1p * C2p == 0,
        hsum,
        np.where(np.abs(h1p - h2p) <= 180, hsum / 2,
                 np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)),
    )
    Tt = (
        1
        - 0.17 * np.cos(np.radians(hbarp - 30))
        + 0.24 * np.cos(np.radians(2 * hbarp))
        + 0.32 * np.cos(np.radians(3 * hbarp + 6))
        - 0.20 * np.cos(np.radians(4 * hbarp - 63))
    )
    dtheta = 30 * np.exp(-(((hbarp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbarp**7 / (Cbarp**7 + 25.0**7))
    Sl = 1 + (0.015 * (Lbarp - 50) ** 2) / np.sqrt(20 + (Lbarp - 50) ** 2)
    Sc = 1 + 0.045 * Cbarp
    Sh = 1 + 0.015 * Cbarp * Tt
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt(
        (dLp / (kL * Sl)) ** 2
        + (dCp / (kC * Sc)) ** 2
        + (dHp / (kH * Sh)) ** 2
        + Rt * (dCp / (kC * Sc)) * (dHp / (kH * Sh))
    )


# --------------------------------------------------------------------------- #
# Skin colour descriptors
# --------------------------------------------------------------------------- #
def ita_degrees(L: float, b: float) -> float:
    """Individual Typology Angle: ITA = atan((L* - 50) / b*) in degrees."""
    return math.degrees(math.atan2(L - 50.0, b))


def ita_category(ita: float) -> str:
    """Del Bino et al. (2006) ITA° classes, renamed to neutral depth labels."""
    if ita > 55:
        return "very_light"
    if ita > 41:
        return "light"
    if ita > 28:
        return "intermediate"
    if ita > 10:
        return "tan"
    if ita > -30:
        return "brown"
    return "deep"


# --------------------------------------------------------------------------- #
# Illuminant estimation & quality
# --------------------------------------------------------------------------- #
@dataclass
class WhiteBalanceResult:
    image: np.ndarray          # corrected RGB uint8
    gains: tuple[float, float, float]
    cast_strength: float       # 0 = neutral illuminant, ~>0.15 = strong cast


def shades_of_gray(img: np.ndarray, p: int = 6, mask: np.ndarray | None = None) -> WhiteBalanceResult:
    """
    Shades-of-Grey colour constancy (Minkowski p-norm). p=1 is Grey-World,
    p=inf is White-Patch; p=6 is the value recommended by Finlayson & Trezzi.
    Correction is a von Kries diagonal transform in linear RGB.
    """
    rgb = img.astype(np.float64) / 255.0
    lin = srgb_to_linear(rgb)
    px = lin.reshape(-1, 3) if mask is None else lin[mask.astype(bool)]
    if px.size == 0:
        px = lin.reshape(-1, 3)
    # exclude clipped pixels which carry no illuminant information
    ok = np.all(px < 0.98, axis=1) & np.all(px > 0.002, axis=1)
    if ok.sum() > 100:
        px = px[ok]
    illum = np.power(np.mean(np.power(px, p), axis=0), 1.0 / p)
    illum = illum / (np.linalg.norm(illum) + 1e-12)
    neutral = np.ones(3) / math.sqrt(3)
    gains = neutral / (illum + 1e-12)
    gains = gains / gains[1]  # keep green channel fixed to preserve exposure
    corrected = linear_to_srgb(np.clip(lin * gains, 0, 1))
    cast = float(np.linalg.norm(illum - neutral))
    return WhiteBalanceResult(
        image=(corrected * 255).round().astype(np.uint8),
        gains=tuple(float(g) for g in gains),
        cast_strength=cast,
    )


def image_quality(img: np.ndarray) -> dict[str, float]:
    """Sharpness, exposure and resolution indicators in 0..1 (1 = good)."""
    import cv2

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness = float(1 - math.exp(-lap_var / 150.0))
    clipped = float(np.mean((gray <= 3) | (gray >= 252)))
    exposure_mean = float(gray.mean() / 255.0)
    exposure = float(max(0.0, 1 - 2.5 * clipped) * (1 - min(1.0, abs(exposure_mean - 0.5) * 1.4)))
    h, w = gray.shape
    resolution = float(min(1.0, (h * w) / (800 * 800)))
    return {
        "sharpness": round(sharpness, 3),
        "exposure": round(max(0.0, exposure), 3),
        "resolution": round(resolution, 3),
        "clipped_fraction": round(clipped, 4),
        "overall": round((sharpness * 0.4 + max(0.0, exposure) * 0.4 + resolution * 0.2), 3),
    }
