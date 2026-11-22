import io

import cv2
import numpy as np
import pytest
from PIL import Image

from ai.core.types import Pattern, Source
from ai.vision import pose as P
from ai.vision.body import analyse_view, build_physical_profile, run_width
from ai.vision.color_science import hex_to_rgb
from ai.vision.garment_color import analyse_garment_colors
from ai.vision.garment_vision import GarmentVisionEngine, NoPerception, UnknownGarment
from ai.vision.personal_color import classify_undertone, score_palette


def _shirt(color_hex: str, bg=(245, 245, 245), size=400, stripes=None):
    img = np.full((size, size, 3), bg, np.uint8)
    pts = np.array([[120, 60], [280, 60], [360, 140], [310, 180], [300, 360], [100, 360], [90, 180], [40, 140]])
    cv2.fillPoly(img, [pts], hex_to_rgb(color_hex))
    if stripes:
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        for y in range(60, 360, 24):
            band = np.zeros_like(mask)
            band[y:y + 10] = 1
            img[(band & mask).astype(bool)] = hex_to_rgb(stripes)
    return img


def test_garment_color_solid_navy():
    r = analyse_garment_colors(_shirt("#1c2541"))
    assert r.mask_method == "uniform_background"
    assert r.colors[0].name in {"navy", "midnight", "indigo"}
    assert r.pattern == Pattern.SOLID
    assert 0.0 < r.color_confidence <= 1.0


def test_garment_color_stripes_detected():
    r = analyse_garment_colors(_shirt("#f7f8fa", bg=(60, 60, 60), stripes="#1c2541"))
    assert r.pattern in (Pattern.STRIPE, Pattern.GRAPHIC)
    assert len([c for c in r.colors if c.proportion > 0.12]) >= 2


def test_garment_color_under_cast_background_reference():
    img = _shirt("#c39a6b").astype(np.float64) * np.array([1.0, 0.95, 0.82])
    r = analyse_garment_colors(img.clip(0, 255).astype(np.uint8))
    assert r.white_balance == "background_white_reference"
    assert r.colors[0].family in {"earth", "neutral"}


def test_engine_without_perception_requires_user():
    buf = io.BytesIO()
    Image.fromarray(_shirt("#111111")).save(buf, "PNG")
    eng = GarmentVisionEngine(perception=NoPerception())
    with pytest.raises(UnknownGarment):
        eng.analyse(buf.getvalue(), "image/png")
    g, diag = eng.analyse(buf.getvalue(), "image/png", hints={"subcategory": "t_shirt"})
    assert g.subcategory == "t_shirt" and g.provenance["subcategory"] == Source.USER
    assert g.dominant_color.name == "black"
    assert "material" not in g.confidence or g.material is None  # never invented
    assert diag["perception_error"]


def _synthetic_pose(shoulder=100, hip=80, torso=200, leg=300, h=900, w=600):
    lm = np.zeros((33, 4))
    lm[:, 3] = 0.95
    cx, sy = w / 2, 200
    hy = sy + torso
    ay = hy + leg
    lm[P.NOSE] = [cx, sy - 70, 0, 0.99]
    lm[P.L_SHOULDER] = [cx + shoulder / 2.44, sy, 0, 0.99]
    lm[P.R_SHOULDER] = [cx - shoulder / 2.44, sy, 0, 0.99]
    lm[P.L_HIP] = [cx + hip / 3.1, hy, 0, 0.99]
    lm[P.R_HIP] = [cx - hip / 3.1, hy, 0, 0.99]
    for k, x in ((P.L_KNEE, cx + 20), (P.R_KNEE, cx - 20)):
        lm[k] = [x, hy + leg / 2, 0, 0.95]
    lm[P.L_ANKLE] = [cx + 20, ay, 0, 0.95]
    lm[P.R_ANKLE] = [cx - 20, ay, 0, 0.95]
    lm[P.L_HEEL] = [cx + 20, ay + 10, 0, 0.9]
    lm[P.R_HEEL] = [cx - 20, ay + 10, 0, 0.9]
    # arms away from the torso (A-pose)
    for k, x in ((P.L_ELBOW, cx + 160), (P.R_ELBOW, cx - 160), (P.L_WRIST, cx + 200), (P.R_WRIST, cx - 200)):
        lm[k] = [x, hy, 0, 0.9]
    mask = np.zeros((h, w), np.float32)
    mask[sy - 130: sy - 10, int(cx - 40): int(cx + 40)] = 1        # head
    mask[sy - 10: int(sy + 0.3 * torso), int(cx - shoulder / 2): int(cx + shoulder / 2)] = 1
    mask[int(sy + 0.3 * torso): int(sy + 0.8 * torso), int(cx - 0.36 * shoulder): int(cx + 0.36 * shoulder)] = 1
    mask[int(sy + 0.8 * torso): hy + 60, int(cx - hip / 2): int(cx + hip / 2)] = 1
    mask[hy + 60: ay + 12, int(cx - 35): int(cx + 35)] = 1
    return P.PoseResult(landmarks=lm, mask=mask, width=w, height=h)


def test_run_width():
    m = np.zeros((10, 20), np.float32)
    m[5, 4:12] = 1
    m[5, 14:18] = 1   # a separate arm must not be counted
    assert run_width(m, 5, 7) == 8


def test_body_analysis_from_landmarks():
    pr = _synthetic_pose(shoulder=130, hip=100, torso=200, leg=300)
    v = analyse_view(pr, "front", quality=0.9)
    assert v.values["shoulder_hip_ratio"] == pytest.approx(1.3, abs=0.06)
    assert v.values["leg_torso_ratio"] == pytest.approx(1.5, abs=0.03)
    prof = build_physical_profile([v], height_cm=180)
    assert prof.frame.value in {"v_taper", "balanced"}
    assert prof.height_cm.source == Source.USER
    assert 0 < prof.shoulder_hip_ratio.confidence <= 1
    assert prof.shoulder_hip_ratio.uncertainty_note


def test_user_override_never_overwritten():
    from ai.core.types import Inferred
    pr = _synthetic_pose()
    v = analyse_view(pr, "front", quality=0.9)
    prof = build_physical_profile([v])
    prof.frame = Inferred.user("v_taper")
    prof2 = build_physical_profile([v], existing=prof)
    assert prof2.frame.value == "v_taper" and prof2.frame.source == Source.USER


def test_undertone_and_palette():
    assert classify_undertone((60, 16, 12))[0] == "cool"
    assert classify_undertone((60, 10, 26))[0] in {"warm", "olive"}
    pal = score_palette(np.array([58, 13, 21]), "warm", 0.6)
    tiers = {p.tier for p in pal}
    assert tiers == {"high", "medium", "low"}
    names = [p.name for p in pal]
    assert names.index("camel") < names.index("lavender")
