"""
Core domain model for ARANYA.

Everything the AI layer reasons about is expressed with these types. They are
framework-agnostic (pure Pydantic) so they can be used by the FastAPI backend,
the experiment harness and notebooks alike.

Design principles
-----------------
1. Every inferred value carries provenance and confidence (`Inferred[T]`).
2. Physical, colour, style, wardrobe, context and learned-preference data are
   kept in *separate* sub-profiles (Personal Fashion DNA). Feedback can only
   ever write to the learned-preference model, never to the physical profile.
3. A user override always wins over a model estimate, and is never silently
   overwritten by a later re-analysis.
"""
from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Generic, Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

T = TypeVar("T")


def _now() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------- #
# Provenance & uncertainty
# --------------------------------------------------------------------------- #
class Source(str, Enum):
    VISION = "vision"          # deterministic CV measurement (OpenCV / MediaPipe)
    LLM_VISION = "llm_vision"  # multimodal LLM perception (Claude)
    USER = "user"              # entered or corrected by the user
    DERIVED = "derived"        # computed from other attributes
    PRIOR = "prior"            # taxonomy default (weak prior, low confidence)


class Inferred(BaseModel, Generic[T]):
    """A value with confidence, provenance and an uncertainty explanation."""

    value: T | None = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    source: Source = Source.PRIOR
    uncertainty_note: str = ""
    needs_confirmation: bool = False

    @classmethod
    def user(cls, value: T) -> Inferred[T]:
        return cls(value=value, confidence=1.0, source=Source.USER)

    @property
    def is_known(self) -> bool:
        return self.value is not None


CONFIRMATION_THRESHOLD = 0.60  # below this the UI asks the user to confirm


def flag(value: Any, confidence: float, source: Source, note: str = "") -> Inferred:
    return Inferred(
        value=value,
        confidence=round(float(confidence), 3),
        source=source,
        uncertainty_note=note,
        needs_confirmation=(source != Source.USER and confidence < CONFIRMATION_THRESHOLD),
    )


# --------------------------------------------------------------------------- #
# Garments
# --------------------------------------------------------------------------- #
class Slot(str, Enum):
    OUTERWEAR = "outerwear"
    TOP = "top"
    BOTTOM = "bottom"
    FOOTWEAR = "footwear"
    ACCESSORY = "accessory"


class Fit(str, Enum):
    SLIM = "slim"
    REGULAR = "regular"
    RELAXED = "relaxed"
    OVERSIZED = "oversized"


class Pattern(str, Enum):
    SOLID = "solid"
    STRIPE = "stripe"
    CHECK = "check"
    GRAPHIC = "graphic"
    TEXTURED = "textured"   # visible weave / knit / melange without a print
    FLORAL = "floral"
    CAMO = "camo"
    OTHER = "other"


class ColorObservation(BaseModel):
    """A colour measured on an image, in CIELAB (D65) plus nearest named colour."""

    hex: str
    lab: tuple[float, float, float]
    name: str
    family: str                        # e.g. "neutral", "earth", "blue"...
    proportion: float = 1.0            # share of garment pixels
    delta_e_to_name: float = 0.0       # CIEDE2000 distance to the named colour


class Garment(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    name: str = ""
    slot: Slot
    subcategory: str                   # key into knowledge.taxonomy.SUBCATEGORIES
    dominant_color: ColorObservation
    secondary_colors: list[ColorObservation] = []
    pattern: Pattern = Pattern.SOLID
    material: str | None = None
    texture: str | None = None      # smooth | matte | glossy | knit | rugged ...
    fit: Fit = Fit.REGULAR
    silhouette: str | None = None   # structured | soft | boxy | tapered | straight | wide
    length: str | None = None       # cropped | hip | mid-thigh | knee | full | ankle
    collar: str | None = None
    sleeve: str | None = None
    formality: float = Field(2.0, ge=1.0, le=5.0)    # 1 athletic … 5 formal
    seasons: list[str] = []                           # spring summer autumn winter
    visual_weight: float = Field(0.5, ge=0.0, le=1.0)
    aesthetics: list[str] = []
    clo: float = 0.2                   # thermal insulation (ISO 9920 style)
    water_sensitive: bool = False
    owned: bool = True                 # False = suggested piece, not in wardrobe
    image_path: str | None = None
    confidence: dict[str, float] = {}  # per attribute
    needs_confirmation: list[str] = []
    provenance: dict[str, Source] = {}

    @property
    def colors(self) -> list[ColorObservation]:
        return [self.dominant_color, *self.secondary_colors]

    def label(self) -> str:
        return self.name or f"{self.dominant_color.name} {self.subcategory.replace('_', ' ')}"


class Outfit(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    items: list[Garment]
    anchor_id: str | None = None
    target_aesthetic: str | None = None
    role: str | None = None         # best_overall | minimal | smart_casual | street | experimental

    def by_slot(self, slot: Slot) -> list[Garment]:
        return [g for g in self.items if g.slot == slot]

    def first(self, slot: Slot) -> Garment | None:
        xs = self.by_slot(slot)
        return xs[0] if xs else None

    def signature(self) -> tuple[str, ...]:
        return tuple(sorted(g.id for g in self.items))


# --------------------------------------------------------------------------- #
# Personal Fashion DNA
# --------------------------------------------------------------------------- #
class PhysicalProfile(BaseModel):
    """Relatively stable physical characteristics. NEVER modified by feedback."""

    height_cm: Inferred[float] = Inferred()
    shoulder_hip_ratio: Inferred[float] = Inferred()
    shoulder_waist_ratio: Inferred[float] = Inferred()
    leg_torso_ratio: Inferred[float] = Inferred()
    frame: Inferred[str] = Inferred()            # v_taper | balanced | lower_dominant
    shoulder_structure: Inferred[str] = Inferred()  # broad | average | narrow / sloped | square
    torso_length: Inferred[str] = Inferred()     # short | average | long (relative to legs)
    face_shape_hint: Inferred[str] = Inferred()  # deliberately low-confidence
    hair: Inferred[str] = Inferred()
    beard: Inferred[str] = Inferred()
    measurements_cm: dict[str, float] = {}       # optional manual measurements
    analysed_at: datetime | None = None


class PaletteColor(BaseModel):
    name: str
    hex: str
    family: str
    score: float                       # 0..100
    tier: Literal["high", "medium", "low"]
    reasons: list[str] = []
    user_override: bool = False


class ColorProfile(BaseModel):
    skin_lab: Inferred[tuple[float, float, float]] = Inferred()
    skin_hex: str | None = None
    ita_degrees: Inferred[float] = Inferred()    # Individual Typology Angle
    depth: Inferred[str] = Inferred()            # very_light … deep
    undertone: Inferred[str] = Inferred()        # warm | neutral | cool | olive
    hair_lab: Inferred[tuple[float, float, float]] = Inferred()
    hair_color: Inferred[str] = Inferred()
    eye_color: Inferred[str] = Inferred()
    contrast_level: Inferred[float] = Inferred()  # 0..1 (ΔL* hair-skin normalised)
    contrast_label: Inferred[str] = Inferred()    # low | medium | high
    palette: list[PaletteColor] = []
    analysed_at: datetime | None = None
    capture_quality: dict[str, float] = {}

    def palette_score(self, color_name: str) -> float | None:
        for p in self.palette:
            if p.name == color_name:
                return p.score
        return None


class StyleProfile(BaseModel):
    """Declared (explicit) style preferences."""

    aesthetics: list[str] = []
    fits: list[Fit] = []
    avoid_fits: list[Fit] = []
    colors: list[str] = []
    avoid_colors: list[str] = []
    patterns: list[Pattern] = [Pattern.SOLID]
    accessories: list[str] = []
    footwear: list[str] = []
    formality_range: tuple[float, float] = (2.0, 4.0)
    notes: str = ""


class ContextProfile(BaseModel):
    occasions: list[str] = ["casual_outing", "college", "dinner"]
    city: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    climate: str | None = None      # tropical | temperate | continental | arid ...
    lifestyle: str | None = None


class HardConstraint(BaseModel):
    """'Never recommend' rules. Matching outfits are filtered, not just down-ranked."""

    kind: Literal["item", "subcategory", "color", "fit", "pattern", "combination"]
    value: str
    created_at: datetime = Field(default_factory=_now)


class PersonalFashionDNA(BaseModel):
    user_id: str
    display_name: str
    age: int | None = None
    gender: str | None = None
    physical: PhysicalProfile = PhysicalProfile()
    color: ColorProfile = ColorProfile()
    style: StyleProfile = StyleProfile()
    context: ContextProfile = ContextProfile()
    constraints: list[HardConstraint] = []
    # The learned preference model is stored separately (see personalization/)
    # and referenced here only by version to enforce separation of concerns.
    preference_model_version: int = 0
    updated_at: datetime = Field(default_factory=_now)


# --------------------------------------------------------------------------- #
# Context & scoring outputs
# --------------------------------------------------------------------------- #
class WeatherContext(BaseModel):
    temperature_c: float
    apparent_temperature_c: float
    relative_humidity: float = 50.0
    precipitation_mm: float = 0.0
    precipitation_probability: float = 0.0
    wind_kmh: float = 0.0
    is_day: bool = True
    source: str = "open-meteo"
    observed_at: datetime | None = None

    @field_validator("relative_humidity", "precipitation_probability")
    @classmethod
    def _pct(cls, v: float) -> float:
        return max(0.0, min(100.0, v))


class Evidence(BaseModel):
    """One atomic, human-readable reason behind a score."""

    dimension: str
    rule: str                  # stable id of the rule (documented in docs/methodology)
    effect: float              # signed contribution in score points
    text: str                  # grounded explanation referencing items/profile
    confidence: float = 1.0


class DimensionScore(BaseModel):
    dimension: str
    score: float               # 0..100
    evidence: list[Evidence] = []
    confidence: float = 1.0


class OutfitEvaluation(BaseModel):
    outfit: Outfit
    overall: float
    style_score: float         # aesthetic quality (body/color/style/occasion/pref)
    comfort_score: float | None = None
    dimensions: dict[str, DimensionScore]
    weights: dict[str, float]
    verdict: str = ""
    explanation: list[str] = []
    issues: list[Evidence] = []
    owned_fraction: float = 1.0
    framework_note: str = (
        "Scores are an explainable decision-support framework, not an objective "
        "measure of style. Weights are configurable."
    )
