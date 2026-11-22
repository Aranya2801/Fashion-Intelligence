"""
Personal Colour Intelligence Engine.

Pipeline
--------
1. Image quality assessment (sharpness / exposure / resolution).
2. Face localisation (OpenCV Haar cascade – bundled, no download required).
3. Illuminant estimation with Shades-of-Grey (p=6) on *non-face* pixels and a
   von Kries correction, so that the skin itself does not bias the estimate.
4. Skin sampling on cheek + forehead patches, YCrCb skin gating, then a
   trimmed (10–90 % L*) median in CIELAB.
5. Hair sampling in a band above the face; background clusters are rejected
   by CIEDE2000 distance to the image-border colour.
6. Optional iris sampling – only reported if the eye region is large enough.
7. Descriptors: ITA° depth class, hue-angle undertone, hair–skin contrast.
8. Palette scoring of the named colour library (see `score_palette`).

The undertone/palette layer operationalises stylist colour theory
(temperature · value · chroma), which is a *heuristic*, not established
colour science. Each output carries a confidence and can be overridden.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import cv2
import numpy as np

from ai.core.types import ColorProfile, PaletteColor, Source, flag
from ai.knowledge.colors import COLOR_LIBRARY, NamedColor
from ai.vision.color_science import (
    delta_e_2000,
    image_quality,
    ita_category,
    ita_degrees,
    lab_to_hex,
    lab_to_lch,
    rgb_to_lab,
    shades_of_gray,
)

_FACE_CASCADE = None
_EYE_CASCADE = None


def _cascades():
    global _FACE_CASCADE, _EYE_CASCADE
    if _FACE_CASCADE is None:
        base = cv2.data.haarcascades
        _FACE_CASCADE = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        _EYE_CASCADE = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
    return _FACE_CASCADE, _EYE_CASCADE


class FaceNotFound(RuntimeError):
    pass


@dataclass
class ColorObservations:
    skin_lab: np.ndarray
    skin_conf: float
    hair_lab: np.ndarray | None
    hair_conf: float
    eye_lab: np.ndarray | None
    eye_conf: float
    quality: dict[str, float]
    cast_strength: float


def detect_face(rgb: np.ndarray) -> tuple[int, int, int, int]:
    face_c, _ = _cascades()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    min_side = max(40, min(gray.shape) // 10)
    faces = face_c.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_side, min_side))
    if len(faces) == 0:
        raise FaceNotFound("No face detected; upload a well-lit, front-facing photo.")
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return int(x), int(y), int(w), int(h)


def skin_gate(rgb: np.ndarray) -> np.ndarray:
    """Chai & Ngan (1999) YCrCb skin rule, widened for deeper skin tones."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    return (cr >= 130) & (cr <= 180) & (cb >= 75) & (cb <= 130)


def _trimmed_median_lab(px_rgb: np.ndarray) -> np.ndarray | None:
    if px_rgb.shape[0] < 30:
        return None
    lab = rgb_to_lab(px_rgb)
    lo, hi = np.percentile(lab[:, 0], [10, 90])
    keep = lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]
    return np.median(keep, axis=0) if keep.shape[0] >= 20 else np.median(lab, axis=0)


def observe(rgb: np.ndarray) -> ColorObservations:
    q = image_quality(rgb)
    x, y, w, h = detect_face(rgb)
    H, W = rgb.shape[:2]

    # 1) white balance from non-face pixels
    nonface = np.ones((H, W), bool)
    nonface[max(0, y - h // 2): min(H, y + h + h // 3), max(0, x - w // 4): min(W, x + w + w // 4)] = False
    wb = shades_of_gray(rgb, p=6, mask=nonface)
    img = wb.image

    # 2) skin patches (cheeks + forehead) in face-relative coordinates
    def patch(r0, r1, c0, c1):
        return img[y + int(r0 * h): y + int(r1 * h), x + int(c0 * w): x + int(c1 * w)]

    patches = [patch(0.50, 0.72, 0.15, 0.35), patch(0.50, 0.72, 0.65, 0.85), patch(0.12, 0.28, 0.35, 0.65)]
    px = []
    for p in patches:
        if p.size == 0:
            continue
        g = skin_gate(p)
        px.append(p[g])
    px_all = np.concatenate(px) if px else np.empty((0, 3))
    skin = _trimmed_median_lab(px_all)
    gated_share = px_all.shape[0] / max(1, sum(p.shape[0] * p.shape[1] for p in patches))
    if skin is None:
        raise FaceNotFound("Could not isolate skin pixels; try diffuse daylight without strong colour casts.")
    skin_conf = q["overall"] * min(1.0, 0.4 + gated_share) * max(0.35, 1 - 2.2 * wb.cast_strength)

    # 3) hair band above the face
    hair_lab, hair_conf = None, 0.0
    band = img[max(0, y - int(0.28 * h)): max(0, y + int(0.06 * h)), x + int(0.2 * w): x + int(0.8 * w)]
    if band.size > 300:
        border = np.concatenate([img[:8].reshape(-1, 3), img[:, :8].reshape(-1, 3), img[:, -8:].reshape(-1, 3)])
        border_lab = np.median(rgb_to_lab(border), axis=0)
        lab = rgb_to_lab(band.reshape(-1, 3))
        k = 3
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        _, labels, centers = cv2.kmeans(lab.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()
        best, best_share = None, 0.0
        for i in range(k):
            share = float(np.mean(labels == i))
            c = centers[i].astype(np.float64)
            if delta_e_2000(c, border_lab) < 10 or delta_e_2000(c, skin) < 9:
                continue
            if share > best_share:
                best, best_share = c, share
        if best is not None:
            hair_lab = best
            hair_conf = q["overall"] * min(1.0, best_share * 1.8) * 0.85

    # 4) eyes (only when the eye region is big enough to be meaningful)
    eye_lab, eye_conf = None, 0.0
    _, eye_c = _cascades()
    face_gray = cv2.cvtColor(img[y: y + h // 2 + h // 6, x: x + w], cv2.COLOR_RGB2GRAY)
    eyes = eye_c.detectMultiScale(face_gray, 1.1, 8, minSize=(max(12, w // 10), max(12, w // 10)))
    if len(eyes) and min(e[2] for e in eyes) >= 40:
        samples = []
        for ex, ey, ew, eh in eyes[:2]:
            cx, cy = x + ex + ew // 2, y + ey + eh // 2
            r = max(2, ew // 10)
            samples.append(img[cy - r: cy + r, cx - r: cx + r].reshape(-1, 3))
        eye_lab = np.median(rgb_to_lab(np.concatenate(samples)), axis=0)
        eye_conf = q["overall"] * 0.45  # never high: reflections, lashes, low resolution
    return ColorObservations(skin, float(skin_conf), hair_lab, float(hair_conf), eye_lab, float(eye_conf), q, wb.cast_strength)


# --------------------------------------------------------------------------- #
# Descriptors
# --------------------------------------------------------------------------- #
def classify_undertone(skin_lab) -> tuple[str, float]:
    """
    Hue-angle based undertone heuristic on CIELAB skin colour.
    h_ab = atan2(b*, a*). Pink/red-leaning skin → lower h; golden → higher h;
    olive → high h with comparatively low a* (greenish-yellow cast).
    Confidence decreases near class boundaries.
    """
    L, a, b = [float(v) for v in skin_lab]
    _, C, h = lab_to_lch((L, a, b))
    if h >= 62 and a < 11:
        label, margin = "olive", min(h - 62, 11 - a) / 6
    elif h >= 56:
        label, margin = "warm", (h - 56) / 6
    elif h >= 49:
        label, margin = "neutral", min(h - 49, 56 - h) / 3.5
    else:
        label, margin = "cool", (49 - h) / 6
    conf = 0.45 + 0.4 * min(1.0, max(0.0, margin))
    if C < 10:  # very low chroma skin readings are unstable
        conf *= 0.75
    return label, conf


def hair_name(lab) -> str:
    L, a, b = [float(v) for v in lab]
    _, C, h = lab_to_lch((L, a, b))
    if L < 22:
        return "black"
    if L < 32:
        return "dark brown"
    if L < 48:
        return "auburn" if (C > 18 and h < 55) else "brown"
    if L < 62:
        return "light brown" if C > 10 else "ash brown"
    if C < 8:
        return "grey"
    return "blonde"


def eye_name(lab) -> str:
    L, a, b = [float(v) for v in lab]
    _, C, h = lab_to_lch((L, a, b))
    if L < 30:
        return "dark brown"
    if 150 < h < 250 and C > 6:
        return "blue/grey" if h > 200 else "green"
    if h < 75 and C > 12:
        return "hazel" if L > 42 else "brown"
    return "brown"


def contrast_from(skin_lab, hair_lab, eye_lab=None) -> float:
    if hair_lab is None:
        return 0.5
    dl = abs(float(hair_lab[0]) - float(skin_lab[0]))
    if eye_lab is not None:
        dl = max(dl, abs(float(eye_lab[0]) - float(skin_lab[0])) * 0.8)
    return float(min(1.0, dl / 60.0))


def contrast_label(c: float) -> str:
    return "low" if c < 0.35 else ("medium" if c < 0.6 else "high")


# --------------------------------------------------------------------------- #
# Palette scoring
# --------------------------------------------------------------------------- #
def score_color(color: NamedColor, skin_lab, undertone: str, contrast: float, chroma_target: float) -> tuple[float, list[str]]:
    reasons: list[str] = []
    L, C, _ = color.lch
    t = color.temperature
    # Temperature alignment
    if undertone in ("warm", "olive"):
        align = t
    elif undertone == "cool":
        align = -t
    else:
        align = 0.6 - abs(t)  # neutral undertone tolerates both, prefers softer temperatures
    T = 50 + 45 * max(-1.0, min(1.0, align))
    if align > 0.35:
        reasons.append(f"{'warm' if t > 0 else 'cool'} temperature aligns with {undertone} undertone")
    elif align < -0.25:
        reasons.append(f"temperature opposes {undertone} undertone")

    # Value contrast vs skin matches personal contrast level
    dL = abs(L - float(skin_lab[0])) / 60.0
    V = 100 - 80 * abs(min(1.0, dL) - (0.25 + 0.6 * contrast))
    if V > 80:
        reasons.append("light–dark contrast against skin suits your contrast level")
    elif V < 45:
        reasons.append("value contrast is far from your natural contrast level")

    # Chroma (clear vs muted)
    # Neutrals do not compete on chroma; chromatic colours are compared to the
    # personal chroma level (clear vs muted colouring).
    Cc = 70.0 if color.neutral else 100 - 2.2 * abs(C - chroma_target)
    if not color.neutral and C > chroma_target + 25:
        reasons.append("very saturated relative to your colouring")

    # Wash-out: colours too close to the skin colour near the face
    de = float(delta_e_2000(np.array(color.lab), np.asarray(skin_lab)))
    wash = 20.0 if de < 7 else (6.0 if de < 12 else 0.0)
    if wash:
        reasons.append("close to your skin colour — can wash out near the face")

    score = 0.50 * T + 0.30 * max(0, V) + 0.20 * max(0, Cc) - wash
    return float(max(0.0, min(100.0, score))), reasons


def score_palette(skin_lab, undertone: str, contrast: float, hair_lab=None) -> list[PaletteColor]:
    skin_C = lab_to_lch(skin_lab)[1]
    hair_C = lab_to_lch(hair_lab)[1] if hair_lab is not None else 10.0
    # personal chroma: clearer colouring tolerates more saturated colours
    chroma_target = float(min(45.0, 10 + 0.7 * skin_C + 0.5 * hair_C + 20 * contrast))
    out = []
    for c in COLOR_LIBRARY:
        s, reasons = score_color(c, skin_lab, undertone, contrast, chroma_target)
        tier = "high" if s >= 70 else ("medium" if s >= 55 else "low")
        out.append(PaletteColor(name=c.name, hex=c.hex, family=c.family, score=round(s, 1), tier=tier, reasons=reasons))
    return sorted(out, key=lambda p: -p.score)


def build_color_profile(images: list[np.ndarray], existing: ColorProfile | None = None) -> ColorProfile:
    """Analyse one or more face / upper-body photos and build a ColorProfile."""
    obs: list[ColorObservations] = []
    errors = []
    for im in images:
        try:
            obs.append(observe(im))
        except FaceNotFound as e:
            errors.append(str(e))
    if not obs:
        raise FaceNotFound(errors[0] if errors else "No usable images.")

    prof = existing.model_copy(deep=True) if existing else ColorProfile()
    w = np.array([o.skin_conf for o in obs]) + 1e-6
    skin = np.sum(np.stack([o.skin_lab for o in obs]) * w[:, None], axis=0) / w.sum()
    spread = float(np.mean([delta_e_2000(o.skin_lab, skin) for o in obs])) if len(obs) > 1 else 0.0
    skin_conf = float(min(0.95, w.max() * (1.1 if len(obs) > 1 and spread < 4 else (0.8 if spread > 8 else 1.0))))
    note = (f"{len(obs)} photo(s); white-balance cast strength {np.mean([o.cast_strength for o in obs]):.2f}; "
            f"cross-photo ΔE00 {spread:.1f}. Lighting and camera processing shift skin readings.")

    def keep(f):
        return getattr(prof, f).source == Source.USER

    if not keep("skin_lab"):
        prof.skin_lab = flag(tuple(round(float(v), 2) for v in skin), skin_conf, Source.VISION, note)
    skin_used = np.array(prof.skin_lab.value)
    prof.skin_hex = lab_to_hex(skin_used)
    ita = ita_degrees(float(skin_used[0]), float(skin_used[2]))
    prof.ita_degrees = flag(round(ita, 1), prof.skin_lab.confidence, Source.DERIVED, "ITA° = atan((L*−50)/b*).")
    if not keep("depth"):
        prof.depth = flag(ita_category(ita), prof.skin_lab.confidence * 0.95, Source.DERIVED,
                          "ITA° class (Del Bino et al. 2006), labels renamed to neutral depth terms.")
    if not keep("undertone"):
        u, uc = classify_undertone(skin_used)
        prof.undertone = flag(u, uc * prof.skin_lab.confidence, Source.DERIVED,
                              "Hue-angle heuristic; undertone is a stylist concept and is often ambiguous.")

    hair_obs = [o for o in obs if o.hair_lab is not None]
    if hair_obs and not keep("hair_lab"):
        hw = np.array([o.hair_conf for o in hair_obs]) + 1e-6
        hair = np.sum(np.stack([o.hair_lab for o in hair_obs]) * hw[:, None], axis=0) / hw.sum()
        prof.hair_lab = flag(tuple(round(float(v), 2) for v in hair), float(hw.max()), Source.VISION,
                             "Sampled above the face; hats, highlights or busy backgrounds reduce reliability.")
    if prof.hair_lab.is_known and not keep("hair_color"):
        prof.hair_color = flag(hair_name(prof.hair_lab.value), prof.hair_lab.confidence, Source.DERIVED)

    eye_obs = [o for o in obs if o.eye_lab is not None]
    if eye_obs and not keep("eye_color"):
        best = max(eye_obs, key=lambda o: o.eye_conf)
        prof.eye_color = flag(eye_name(best.eye_lab), best.eye_conf, Source.VISION,
                              "Iris colour from a small region; treat as indicative only.")

    hair_lab = np.array(prof.hair_lab.value) if prof.hair_lab.is_known else None
    if not keep("contrast_level"):
        c = contrast_from(skin_used, hair_lab)
        prof.contrast_level = flag(round(c, 3), min(prof.skin_lab.confidence, prof.hair_lab.confidence or 0.3),
                                   Source.DERIVED, "Normalised |ΔL*| between hair and skin.")
    prof.contrast_label = flag(contrast_label(prof.contrast_level.value), prof.contrast_level.confidence, Source.DERIVED)

    overrides = {p.name: p for p in prof.palette if p.user_override}
    palette = score_palette(skin_used, prof.undertone.value, prof.contrast_level.value, hair_lab)
    prof.palette = [overrides.get(p.name, p) for p in palette]
    prof.capture_quality = {k: float(np.mean([o.quality[k] for o in obs])) for k in obs[0].quality}
    prof.analysed_at = datetime.now(UTC)
    return prof


def rescore_palette(prof: ColorProfile) -> ColorProfile:
    """Recompute the palette after the user corrects undertone / contrast / skin."""
    if not prof.skin_lab.is_known:
        return prof
    overrides = {p.name: p for p in prof.palette if p.user_override}
    hair = np.array(prof.hair_lab.value) if prof.hair_lab.is_known else None
    contrast = prof.contrast_level.value if prof.contrast_level.is_known else 0.5
    undertone = prof.undertone.value or "neutral"
    pal = score_palette(np.array(prof.skin_lab.value), undertone, contrast, hair)
    prof.palette = [overrides.get(p.name, p) for p in pal]
    return prof
