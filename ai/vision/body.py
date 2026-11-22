"""
Body proportion analysis from pose landmarks + person segmentation.

What we estimate (and why it is styling-relevant)
-------------------------------------------------
* shoulder_hip_ratio    – silhouette breadth at the deltoids ÷ at the hips.
                          Drives jacket structure / lower-half visual weight.
* shoulder_waist_ratio  – breadth at deltoids ÷ at the natural waist.
                          Drives taper choices, tuck vs. untucked, hem length.
* leg_torso_ratio       – (hip→ankle joint length) ÷ (shoulder→hip joint length).
                          Drives rise, jacket length, tonal continuity.
* frame / shoulder_structure / torso_length – categorical summaries.

What we explicitly do NOT estimate: weight, BMI, body fat, posture
pathologies or anything health-related. See MODEL_CARD.md.

Measurement method
------------------
Silhouette breadth is the length of the contiguous foreground run that contains
the body midline on a given image row (so a separated arm is excluded).
When the mask is unavailable we fall back to joint distances scaled by
anthropometric factors (lower confidence).

Confidence for each measurement = landmark visibility × frontality ×
image quality × mask factor × arm-overlap factor, then multi-view agreement
(inverse-variance fusion across front / back / side photographs).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC

import numpy as np

from ai.core.types import Inferred, PhysicalProfile, Source, flag
from ai.vision import pose as P

# Population reference bands for *joint-based* ratios in adult men.
# Approximate, from BlazePose joint geometry on standard anthropometric
# proportions (Drillis & Contini segment lengths). They are used only to turn a
# number into a relative description, never as a norm the user should meet.
LEG_TORSO_BAND = (1.48, 1.68)
SHOULDER_WAIST_BANDS = (1.18, 1.36)   # < balanced/straight … > v-taper
SHOULDER_HIP_LOWER = 1.02             # below → lower-dominant tendency
BIDELTOID_TO_HEIGHT = (0.235, 0.27)   # narrow < avg < broad
JOINT_TO_SILHOUETTE_SHOULDER = 1.22   # biacromial joints → bideltoid breadth
JOINT_TO_SILHOUETTE_HIP = 1.55        # hip joint centres → hip breadth


@dataclass
class ViewMeasurement:
    view: str
    values: dict[str, float] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def run_width(mask: np.ndarray, y: float, center_x: float, thr: float = 0.5) -> float | None:
    """Width of the foreground run on row y that contains center_x."""
    h, w = mask.shape
    yi = int(round(min(h - 1, max(0, y))))
    row = mask[yi] >= thr
    cx = int(round(min(w - 1, max(0, center_x))))
    if not row[cx]:
        # search a small neighbourhood for the body
        span = max(3, w // 50)
        idx = np.where(row[max(0, cx - span): cx + span])[0]
        if idx.size == 0:
            return None
        cx = max(0, cx - span) + int(idx[len(idx) // 2])
    left = cx
    while left > 0 and row[left - 1]:
        left -= 1
    right = cx
    while right < w - 1 and row[right + 1]:
        right += 1
    return float(right - left + 1)


def _robust_width(mask, y, cx, band_px: float) -> float | None:
    """Median of widths across a small vertical band (reduces edge noise)."""
    ys = np.linspace(y - band_px, y + band_px, 5)
    ws = [run_width(mask, yy, cx) for yy in ys]
    ws = [v for v in ws if v]
    return float(np.median(ws)) if ws else None


def analyse_view(pose: P.PoseResult, view: str, quality: float) -> ViewMeasurement:
    m = ViewMeasurement(view=view)
    L = pose.landmarks
    sh_l, sh_r = pose.pt(P.L_SHOULDER), pose.pt(P.R_SHOULDER)
    hp_l, hp_r = pose.pt(P.L_HIP), pose.pt(P.R_HIP)
    an_l, an_r = pose.pt(P.L_ANKLE), pose.pt(P.R_ANKLE)
    sh_mid, hp_mid = (sh_l + sh_r) / 2, (hp_l + hp_r) / 2
    torso_len = float(np.linalg.norm(hp_mid - sh_mid))
    if torso_len < 10:
        m.notes.append("Torso too small in frame for reliable measurement.")
        return m

    vis_upper = pose.vis(P.L_SHOULDER, P.R_SHOULDER, P.L_HIP, P.R_HIP)
    vis_legs = pose.vis(P.L_HIP, P.R_HIP, P.L_ANKLE, P.R_ANKLE, P.L_KNEE, P.R_KNEE)

    # Frontality: shoulder depth difference & shoulder line tilt.
    z_diff = abs(L[P.L_SHOULDER, 2] - L[P.R_SHOULDER, 2])
    tilt = abs(math.degrees(math.atan2(sh_l[1] - sh_r[1], abs(sh_l[0] - sh_r[0]) + 1e-6)))
    frontality = float(max(0.0, 1 - z_diff * 2.0) * max(0.0, 1 - tilt / 25.0))

    # Vertical ratio (valid from front, back and side).
    leg_len = float((np.linalg.norm(an_l - hp_l) + np.linalg.norm(an_r - hp_r)) / 2)
    if vis_legs > 0.3:
        m.values["leg_torso_ratio"] = leg_len / torso_len
        m.confidence["leg_torso_ratio"] = round(vis_legs * quality * (0.9 if view != "side" else 0.8), 3)

    if view == "side":
        m.notes.append("Side view used for vertical proportions only.")
        return m

    # Horizontal breadths: need a frontal (or back) view.
    mask_factor = 1.0
    y_sh = sh_mid[1] + 0.08 * torso_len        # just below acromion → deltoid
    y_waist = sh_mid[1] + 0.62 * torso_len     # natural waist
    y_hip = hp_mid[1] + 0.05 * torso_len       # widest hip region
    cx = float(sh_mid[0] * 0.5 + hp_mid[0] * 0.5)
    band = 0.02 * torso_len

    sh_w = waist_w = hip_w = None
    if pose.mask is not None:
        sh_w = _robust_width(pose.mask, y_sh, cx, band)
        waist_w = _robust_width(pose.mask, y_waist, cx, band)
        hip_w = _robust_width(pose.mask, y_hip, cx, band)
    if sh_w is None:
        mask_factor = 0.6
        sh_w = float(np.linalg.norm(sh_l - sh_r)) * JOINT_TO_SILHOUETTE_SHOULDER
        hip_w = float(np.linalg.norm(hp_l - hp_r)) * JOINT_TO_SILHOUETTE_HIP
        m.notes.append("Segmentation unavailable: breadths estimated from joint spacing (less reliable).")

    # Arm overlap: wrists/elbows inside the torso span at waist/hip height inflate breadth.
    torso_half = 0.5 * float(np.linalg.norm(hp_l - hp_r)) * JOINT_TO_SILHOUETTE_HIP
    overlap = 0
    for idx in (P.L_WRIST, P.R_WRIST, P.L_ELBOW, P.R_ELBOW):
        if abs(L[idx, 0] - cx) < torso_half * 1.15 and sh_mid[1] < L[idx, 1] < hp_mid[1] + 0.3 * torso_len:
            overlap += 1
    arm_factor = 1.0 if overlap == 0 else max(0.35, 1 - 0.2 * overlap)
    if overlap:
        m.notes.append("Arms appear close to the torso; waist/hip breadth may be over-estimated. "
                       "Retake with arms slightly away from the body for higher confidence.")

    base_conf = vis_upper * frontality * quality * mask_factor
    if sh_w and hip_w:
        m.values["shoulder_hip_ratio"] = sh_w / hip_w
        m.confidence["shoulder_hip_ratio"] = round(base_conf * arm_factor, 3)
    if sh_w and waist_w:
        m.values["shoulder_waist_ratio"] = sh_w / waist_w
        m.confidence["shoulder_waist_ratio"] = round(base_conf * arm_factor, 3)

    # Shoulder breadth relative to body height in pixels (head-top from mask if possible).
    top_y = None
    if pose.mask is not None:
        cols = pose.mask[:, max(0, int(cx) - 5): int(cx) + 5] >= 0.5
        ys = np.where(cols.any(axis=1))[0]
        top_y = float(ys.min()) if ys.size else None
    heel_y = float(max(L[P.L_HEEL, 1], L[P.R_HEEL, 1]))
    if top_y is None:
        top_y = float(L[P.NOSE, 1] - 0.55 * float(np.linalg.norm(sh_mid - L[P.NOSE, :2])))
    height_px = heel_y - top_y
    if height_px > 0 and sh_w:
        m.values["bideltoid_to_height"] = sh_w / height_px
        m.values["height_px"] = height_px
        m.values["shoulder_px"] = sh_w
        m.confidence["bideltoid_to_height"] = round(base_conf * vis_legs, 3)
    return m


def fuse(views: list[ViewMeasurement], key: str) -> tuple[float | None, float, float]:
    """Inverse-variance fusion. Returns (value, confidence, cross-view spread)."""
    xs, ws = [], []
    for v in views:
        if key in v.values and v.confidence.get(key, 0) > 0.05:
            xs.append(v.values[key])
            ws.append(v.confidence[key] ** 2)
    if not xs:
        return None, 0.0, 0.0
    xs_a, ws_a = np.array(xs), np.array(ws)
    mean = float(np.sum(xs_a * ws_a) / np.sum(ws_a))
    spread = float(np.std(xs_a)) if len(xs) > 1 else 0.0
    conf = float(np.max(np.sqrt(ws_a)))
    if len(xs) > 1:
        rel = spread / (abs(mean) + 1e-6)
        conf = min(0.97, conf * (1.15 if rel < 0.04 else (1.0 if rel < 0.08 else 0.7)))
    return mean, conf, spread


def build_physical_profile(
    views: list[ViewMeasurement],
    height_cm: float | None = None,
    measurements_cm: dict[str, float] | None = None,
    existing: PhysicalProfile | None = None,
) -> PhysicalProfile:
    prof = existing.model_copy(deep=True) if existing else PhysicalProfile()
    measurements_cm = measurements_cm or {}

    def keep_user(field: str) -> bool:
        return getattr(prof, field).source == Source.USER

    note_views = "; ".join(n for v in views for n in v.notes)

    # Manual measurements override visual estimates (and get confidence 1).
    if height_cm and not keep_user("height_cm"):
        prof.height_cm = Inferred.user(float(height_cm))
    if {"shoulder", "waist"} <= measurements_cm.keys() and not keep_user("shoulder_waist_ratio"):
        prof.shoulder_waist_ratio = Inferred.user(measurements_cm["shoulder"] / measurements_cm["waist"])
    if {"shoulder", "hip"} <= measurements_cm.keys() and not keep_user("shoulder_hip_ratio"):
        prof.shoulder_hip_ratio = Inferred.user(measurements_cm["shoulder"] / measurements_cm["hip"])
    prof.measurements_cm = {**prof.measurements_cm, **measurements_cm}

    for key in ("shoulder_hip_ratio", "shoulder_waist_ratio", "leg_torso_ratio"):
        if keep_user(key):
            continue
        val, conf, spread = fuse(views, key)
        if val is None:
            continue
        note = f"Visual estimate from {sum(key in v.values for v in views)} view(s); cross-view spread ±{spread:.2f}."
        if note_views:
            note += " " + note_views
        setattr(prof, key, flag(round(val, 3), conf, Source.VISION, note))

    # ---- categorical summaries (DERIVED) ----------------------------------
    swr, shr = prof.shoulder_waist_ratio, prof.shoulder_hip_ratio
    if swr.is_known:
        lo, hi = SHOULDER_WAIST_BANDS
        if shr.is_known and shr.value < SHOULDER_HIP_LOWER:
            frame = "lower_dominant"
        elif swr.value >= hi:
            frame = "v_taper"
        elif swr.value >= lo:
            frame = "balanced"
        else:
            frame = "straight"
        c = min(swr.confidence, shr.confidence if shr.is_known else swr.confidence)
        if not keep_user("frame"):
            prof.frame = flag(frame, c * 0.95, Source.DERIVED,
                              f"Derived from shoulder:waist {swr.value:.2f}"
                              + (f" and shoulder:hip {shr.value:.2f}." if shr.is_known else "."))

    bh, bh_c, _ = fuse(views, "bideltoid_to_height")
    if bh is not None and not keep_user("shoulder_structure"):
        lo, hi = BIDELTOID_TO_HEIGHT
        label = "broad" if bh > hi else ("narrow" if bh < lo else "average")
        prof.shoulder_structure = flag(label, bh_c * 0.9, Source.DERIVED,
                                       f"Shoulder breadth ≈ {bh:.3f} × body height (silhouette).")
        if prof.height_cm.is_known:
            prof.measurements_cm.setdefault("est_shoulder_breadth", round(bh * prof.height_cm.value, 1))

    ltr = prof.leg_torso_ratio
    if ltr.is_known and not keep_user("torso_length"):
        lo, hi = LEG_TORSO_BAND
        label = "long" if ltr.value < lo else ("short" if ltr.value > hi else "average")
        prof.torso_length = flag(label, ltr.confidence * 0.95, Source.DERIVED,
                                 f"Leg:torso joint ratio {ltr.value:.2f} vs typical band {lo}–{hi}.")
    from datetime import datetime
    prof.analysed_at = datetime.now(UTC)
    return prof
