"""
Garment Vision Engine = deterministic CV measurements ⊕ multimodal perception.

                 ┌──────────────── image ────────────────┐
                 ▼                                       ▼
   garment_color.analyse_garment_colors       PerceptionProvider (Claude vision)
   (mask, Lab clusters, pattern evidence)     (category, material, collar, fit…
                 │                              each with a self-reported confidence)
                 └──────────────► merge() ◄──────────────┘
                                   │  taxonomy priors fill formality / clo / weight
                                   ▼
                       Garment (+ per-attribute confidence,
                                provenance, needs_confirmation)

Rules of the merge
* Colour always comes from the CV measurement (it is measured, not guessed).
* Pattern: the higher-confidence source wins; disagreement lowers confidence.
* LLM confidences are *self-reported* and are shrunk by 0.85 because they are
  not calibrated (see RESEARCH.md §Calibration). The experiment harness tracks
  user corrections to fit a calibration map over time.
* Anything the image cannot show (e.g. fabric composition) stays None or
  "uncertain" — never invented.
"""
from __future__ import annotations

import io
import logging
from typing import Protocol

import numpy as np
from PIL import Image, ImageOps

from ai.core.types import CONFIRMATION_THRESHOLD, Fit, Garment, Pattern, Source
from ai.knowledge.aesthetics import AESTHETICS
from ai.knowledge.taxonomy import SUBCATEGORIES, spec
from ai.llm.claude import ClaudeClient, LLMUnavailable, image_block
from ai.vision.garment_color import GarmentColorResult, analyse_garment_colors

log = logging.getLogger("aranya.vision")
LLM_CONFIDENCE_SHRINK = 0.85

MATERIAL_CLO_FACTOR = {
    "wool": 1.25, "cashmere": 1.2, "fleece": 1.3, "down": 1.6, "leather": 1.1, "suede": 1.05,
    "linen": 0.7, "seersucker": 0.7, "cotton": 1.0, "denim": 1.05, "polyester": 1.0, "nylon": 0.9,
    "corduroy": 1.15, "tweed": 1.3, "knit": 1.1, "synthetic leather": 1.05,
}
WATER_SENSITIVE = {"suede", "canvas", "nubuck", "linen"}


def load_rgb(data: bytes, max_side: int = 1600) -> np.ndarray:
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    return np.asarray(im)


# --------------------------------------------------------------------------- #
# Perception providers
# --------------------------------------------------------------------------- #
def _attr(kind: dict) -> dict:
    return {"type": "object", "properties": {"value": kind, "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
            "required": ["value", "confidence"]}


GARMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "is_single_garment": {"type": "boolean"},
        "subcategory": _attr({"type": "string", "enum": sorted(SUBCATEGORIES)}),
        "name": {"type": "string", "description": "Short descriptive name, e.g. 'black leather biker jacket'"},
        "pattern": _attr({"type": "string", "enum": [p.value for p in Pattern]}),
        "material": _attr({"type": "string", "description": "Visible material family or 'uncertain'"}),
        "texture": _attr({"type": "string", "enum": ["smooth", "matte", "glossy", "knit", "ribbed", "rugged", "brushed", "crinkled", "uncertain"]}),
        "fit": _attr({"type": "string", "enum": [f.value for f in Fit] + ["uncertain"]}),
        "silhouette": _attr({"type": "string", "enum": ["structured", "soft", "boxy", "tapered", "straight", "wide", "uncertain"]}),
        "length": _attr({"type": "string", "enum": ["cropped", "hip", "mid_thigh", "knee", "full", "ankle", "na", "uncertain"]}),
        "collar": _attr({"type": "string"}),
        "sleeve": _attr({"type": "string", "enum": ["sleeveless", "short", "three_quarter", "long", "na", "uncertain"]}),
        "aesthetics": {"type": "array", "items": {"type": "string", "enum": sorted(AESTHETICS)}, "maxItems": 4},
        "observations": {"type": "string", "description": "What is and is not visible; reasons for low confidence."},
    },
    "required": ["is_single_garment", "subcategory", "pattern", "material", "fit", "observations"],
}

PERCEPTION_SYSTEM = (
    "You are the perception module of a menswear styling system. Describe ONLY what is visible "
    "in the photo of a single garment. For each attribute give a calibrated confidence: 0.9+ only "
    "when unambiguous; use 'uncertain' with low confidence when the image cannot show it (e.g. exact "
    "fibre content, fit when not worn). Never guess brand or price. Colour is measured separately; "
    "do not report colour."
)


class PerceptionProvider(Protocol):
    name: str

    @property
    def available(self) -> bool: ...

    def describe(self, image_bytes: bytes, media_type: str) -> dict: ...


class ClaudePerception:
    name = "claude_vision"

    def __init__(self, client: ClaudeClient | None = None):
        self.client = client or ClaudeClient()

    @property
    def available(self) -> bool:
        return self.client.available

    def describe(self, image_bytes: bytes, media_type: str) -> dict:
        return self.client.structured(
            system=PERCEPTION_SYSTEM,
            content=[image_block(image_bytes, media_type), {"type": "text", "text": "Describe this garment."}],
            tool_name="garment_attributes", schema=GARMENT_SCHEMA, model=self.client.vision_model, max_tokens=1200,
        )


class NoPerception:
    """Used when no multimodal model is configured. Produces nothing — the UI asks the user."""

    name = "none"
    available = False

    def describe(self, image_bytes: bytes, media_type: str) -> dict:
        raise LLMUnavailable("No perception provider configured.")


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class GarmentVisionEngine:
    def __init__(self, perception: PerceptionProvider | None = None, verifier=None, calibration=None):
        self.perception = perception or ClaudePerception()
        self.verifier = verifier          # ai.vision.verification.ClipVerifier (optional)
        self.calibration = calibration    # ai.vision.verification.AttributeCalibration (optional)

    def analyse(self, image_bytes: bytes, media_type: str = "image/jpeg", hints: dict | None = None) -> tuple[Garment, dict]:
        """Return (garment draft, diagnostics). `hints` are user-supplied values (confidence 1)."""
        hints = hints or {}
        rgb = load_rgb(image_bytes)
        cv = analyse_garment_colors(rgb)
        sem: dict = {}
        sem_error = None
        if self.perception.available:
            try:
                sem = self.perception.describe(image_bytes, media_type)
            except Exception as exc:  # network / API errors are surfaced, not hidden
                sem_error = f"{type(exc).__name__}: {exc}"
                log.warning("perception failed: %s", sem_error)
        else:
            sem_error = "No multimodal perception provider configured (set ANTHROPIC_API_KEY)."
        g = merge(cv, sem, hints)
        verification = self.refine(g, rgb)
        diagnostics = {
            "verification": verification,
            "mask_method": cv.mask_method,
            "white_balance": cv.white_balance,
            "image_quality": cv.quality,
            "pattern_evidence": cv.pattern_evidence,
            "perception_provider": self.perception.name if sem else None,
            "perception_error": sem_error,
            "perception_observations": sem.get("observations") if sem else None,
            "is_single_garment": sem.get("is_single_garment") if sem else None,
        }
        return g, diagnostics


    def refine(self, g: Garment, rgb: np.ndarray) -> dict:
        """Empirical calibration of LLM confidences, then CLIP cross-checking. Returns a report."""
        from ai.vision.verification import VERIFIABLE, fuse

        report: dict = {}
        if self.calibration is not None:
            for k, c in list(g.confidence.items()):
                if g.provenance.get(k) == Source.LLM_VISION:
                    g.confidence[k] = round(self.calibration.apply(k, c / LLM_CONFIDENCE_SHRINK), 3)
                    report.setdefault("calibrated", {})[k] = {"raw": round(c, 3), "calibrated": g.confidence[k]}
        if self.verifier is not None and self.verifier.available:
            pil = Image.fromarray(rgb)
            label = spec(g.subcategory).label
            for attr in VERIFIABLE:
                cur = getattr(g, attr, None)
                cur = getattr(cur, "value", cur)
                if cur is None or g.provenance.get(attr) == Source.USER:
                    continue
                q = self.verifier.distribution(pil, attr, label)
                value, conf, agree = fuse(str(cur), g.confidence.get(attr, 0.5), q)
                g.confidence[attr] = conf
                report.setdefault("clip", {})[attr] = {"llm": cur, "clip_top": max(q, key=q.get), "agree": agree,
                                                       "fused_confidence": conf}
                if not agree and attr not in g.needs_confirmation:
                    g.needs_confirmation.append(attr)
        g.needs_confirmation = sorted(set(g.needs_confirmation) | {
            k for k in ("subcategory", "color", "pattern", "material", "fit")
            if g.confidence.get(k, 1.0) < CONFIRMATION_THRESHOLD and g.provenance.get(k) != Source.USER})
        return report


def _get(sem: dict, key: str) -> tuple[str | None, float]:
    v = sem.get(key)
    if not isinstance(v, dict):
        return None, 0.0
    val = v.get("value")
    if val in (None, "", "uncertain", "na"):
        return None, float(v.get("confidence", 0.0)) * LLM_CONFIDENCE_SHRINK
    return str(val), float(v.get("confidence", 0.0)) * LLM_CONFIDENCE_SHRINK


def merge(cv: GarmentColorResult, sem: dict, hints: dict) -> Garment:
    conf: dict[str, float] = {}
    prov: dict[str, Source] = {}

    # ---- subcategory (required for everything else) ----------------------
    sub, sub_c = _get(sem, "subcategory")
    if hints.get("subcategory"):
        sub, sub_c, prov["subcategory"] = hints["subcategory"], 1.0, Source.USER
    elif sub:
        prov["subcategory"] = Source.LLM_VISION
    if not sub or sub not in SUBCATEGORIES:
        raise UnknownGarment(cv)
    s = spec(sub)
    conf["subcategory"] = sub_c

    # ---- colour (measured) -----------------------------------------------
    conf["color"] = cv.color_confidence
    prov["color"] = Source.VISION

    # ---- pattern -----------------------------------------------------------
    pat_llm, pat_llm_c = _get(sem, "pattern")
    pattern, pattern_c, prov["pattern"] = cv.pattern, cv.pattern_confidence, Source.VISION
    if pat_llm:
        if pat_llm == cv.pattern.value:
            pattern_c = min(0.97, max(pattern_c, pat_llm_c) + 0.1)
        elif pat_llm_c > cv.pattern_confidence:
            pattern, pattern_c, prov["pattern"] = Pattern(pat_llm), pat_llm_c * 0.85, Source.LLM_VISION
        else:
            pattern_c *= 0.8
    if hints.get("pattern"):
        pattern, pattern_c, prov["pattern"] = Pattern(hints["pattern"]), 1.0, Source.USER
    conf["pattern"] = pattern_c

    def pick(key: str, default=None):
        if hints.get(key) is not None:
            conf[key], prov[key] = 1.0, Source.USER
            return hints[key]
        v, c = _get(sem, key)
        if v is None:
            conf[key], prov[key] = (0.0 if default is None else 0.3), Source.PRIOR
            return default
        conf[key], prov[key] = c, Source.LLM_VISION
        return v

    material = pick("material")
    fit_raw = pick("fit", "regular")
    fit = Fit(fit_raw) if fit_raw in {f.value for f in Fit} else Fit.REGULAR
    texture = pick("texture")
    silhouette = pick("silhouette")
    length = pick("length")
    collar = pick("collar")
    sleeve = pick("sleeve")

    # ---- derived attributes (taxonomy priors adjusted by observations) ----
    mat_l = (material or "").lower()
    clo = s.clo * next((f for m, f in MATERIAL_CLO_FACTOR.items() if m in mat_l), 1.0)
    visual_weight = float(np.clip(0.6 * s.visual_weight + 0.4 * cv.color_visual_weight
                                  + (0.05 if pattern not in (Pattern.SOLID, Pattern.TEXTURED) else 0.0), 0, 1))
    formality = s.formality
    if pattern in (Pattern.GRAPHIC, Pattern.CAMO, Pattern.FLORAL):
        formality = max(1.0, formality - 0.6)
    if fit == Fit.OVERSIZED:
        formality = max(1.0, formality - 0.3)
    aesthetics = list(dict.fromkeys((sem.get("aesthetics") or []) + list(s.aesthetics)))[:6]
    for k in ("formality", "clo", "visual_weight", "seasons"):
        conf[k], prov[k] = round(0.55 + 0.4 * conf["subcategory"], 3), Source.DERIVED

    needs = sorted(k for k, c in conf.items() if c < CONFIRMATION_THRESHOLD and prov.get(k) != Source.USER
                   and k in {"subcategory", "color", "pattern", "material", "fit"})
    name = hints.get("name") or sem.get("name") or f"{cv.colors[0].name} {s.label}"
    return Garment(
        name=name, slot=s.slot, subcategory=sub,
        dominant_color=cv.colors[0], secondary_colors=cv.colors[1:4],
        pattern=pattern, material=material, texture=texture, fit=fit, silhouette=silhouette,
        length=length, collar=collar, sleeve=sleeve, formality=round(formality, 2),
        seasons=list(s.seasons), visual_weight=round(visual_weight, 3), aesthetics=aesthetics,
        clo=round(clo, 3), water_sensitive=s.water_sensitive or any(w in mat_l for w in WATER_SENSITIVE),
        confidence={k: round(v, 3) for k, v in conf.items()}, needs_confirmation=needs, provenance=prov,
    )


class UnknownGarment(Exception):
    """Raised when the garment type cannot be determined; carries the CV measurement."""

    def __init__(self, cv: GarmentColorResult):
        super().__init__("Garment type could not be determined; please select it.")
        self.cv = cv
