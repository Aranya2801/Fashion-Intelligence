from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

from ai.core.types import ContextProfile, Fit, Garment, Pattern, StyleProfile
from ai.knowledge.aesthetics import AESTHETICS
from ai.knowledge.occasions import OCCASIONS
from ai.knowledge.taxonomy import SUBCATEGORIES


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    display_name: str = Field(min_length=1, max_length=120)
    age: int | None = Field(None, ge=13, le=120)
    gender: str | None = None


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    id: str
    email: str
    display_name: str


class StylePatch(StyleProfile):
    pass


class ContextPatch(ContextProfile):
    age: int | None = None
    gender: str | None = None


class PhysicalCorrection(BaseModel):
    """Manual edit of any physical attribute; always wins over visual estimates."""
    field: Literal["height_cm", "shoulder_hip_ratio", "shoulder_waist_ratio", "leg_torso_ratio", "frame",
                   "shoulder_structure", "torso_length", "hair", "beard", "face_shape_hint"]
    value: float | str


class ColorCorrection(BaseModel):
    field: Literal["undertone", "depth", "contrast_level", "hair_color", "eye_color"]
    value: float | str


class PaletteOverride(BaseModel):
    tier: Literal["high", "medium", "low"]


class GarmentHints(BaseModel):
    subcategory: str | None = None
    pattern: Pattern | None = None
    material: str | None = None
    fit: Fit | None = None
    name: str | None = None

    @field_validator("subcategory")
    @classmethod
    def _sub(cls, v):
        if v is not None and v not in SUBCATEGORIES:
            raise ValueError(f"unknown subcategory {v}")
        return v


class WardrobeAddIn(BaseModel):
    garment: Garment
    draft_id: str | None = None        # id returned by /garments/analyze (links image + model draft)


class WardrobePatch(BaseModel):
    subcategory: str | None = None
    pattern: Pattern | None = None
    material: str | None = None
    fit: Fit | None = None
    name: str | None = None
    formality: float | None = Field(None, ge=1, le=5)
    archived: bool | None = None


class RecommendIn(BaseModel):
    anchor_item_id: str | None = None
    anchor_draft_id: str | None = None
    occasion: str | None = None
    use_weather: bool = True
    wardrobe_only: bool = False
    aesthetics: list[str] | None = None
    roles: list[Literal["best_overall", "minimal", "smart_casual", "street", "experimental"]] | None = None
    weights: dict[str, float] | None = None
    latitude: float | None = None
    longitude: float | None = None

    @field_validator("occasion")
    @classmethod
    def _occ(cls, v):
        if v is not None and v not in OCCASIONS:
            raise ValueError(f"unknown occasion {v}")
        return v

    @field_validator("aesthetics")
    @classmethod
    def _aes(cls, v):
        for a in v or []:
            if a not in AESTHETICS:
                raise ValueError(f"unknown aesthetic {a}")
        return v


class WhyNotIn(BaseModel):
    item_ids: list[str] = []
    catalog_items: list[tuple[str, str]] = []    # (subcategory, colour name) for pieces not owned
    aesthetic: str | None = None
    occasion: str | None = None
    use_weather: bool = False


class ModifyIn(BaseModel):
    directive: str
    wardrobe_only: bool = False


class FeedbackIn(BaseModel):
    outfit_id: str
    kind: Literal["love", "like", "dislike", "never"]


class OutfitPatch(BaseModel):
    saved: bool | None = None
    favorite: bool | None = None
    rating: int | None = Field(None, ge=1, le=5)
    notes: str | None = None


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict] = []
    anchor_item_id: str | None = None
    session_id: str | None = None
