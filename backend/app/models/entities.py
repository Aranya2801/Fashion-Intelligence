"""
Relational schema (PostgreSQL + pgvector).

Personal Fashion DNA is split across tables that mirror its sub-profiles so
that write paths stay separated: feedback endpoints can only write
`recommendation_feedback` and `style_preferences`, never `body_profiles`.
Profile documents are stored as validated JSONB (Pydantic models in
ai/core/types.py) plus scalar columns for fields we query on.
"""
from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base
from app.db.types import JSONType, Vector


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(UTC)


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class User(Base, TimestampMixin):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    display_name: Mapped[str] = mapped_column(String(120))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    profile: Mapped[UserProfile] = relationship(back_populates="user", uselist=False, cascade="all, delete-orphan")


class UserProfile(Base, TimestampMixin):
    """Identity + context profile (occasions, climate, location, lifestyle)."""

    __tablename__ = "user_profiles"
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    age: Mapped[int | None] = mapped_column(Integer)
    gender: Mapped[str | None] = mapped_column(String(40))
    context: Mapped[dict] = mapped_column(JSONType, default=dict)
    constraints: Mapped[list] = mapped_column(JSONType, default=list)     # HardConstraint[]
    consent_retain_photos: Mapped[bool] = mapped_column(Boolean, default=False)
    user: Mapped[User] = relationship(back_populates="profile")


class BodyProfile(Base, TimestampMixin):
    __tablename__ = "body_profiles"
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    data: Mapped[dict] = mapped_column(JSONType, default=dict)            # PhysicalProfile
    frame: Mapped[str | None] = mapped_column(String(32))
    analysis_version: Mapped[int] = mapped_column(Integer, default=0)
    diagnostics: Mapped[dict] = mapped_column(JSONType, default=dict)


class ColorProfileRow(Base, TimestampMixin):
    __tablename__ = "color_profiles"
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    data: Mapped[dict] = mapped_column(JSONType, default=dict)            # ColorProfile
    undertone: Mapped[str | None] = mapped_column(String(16))
    analysis_version: Mapped[int] = mapped_column(Integer, default=0)


class StyleProfileRow(Base, TimestampMixin):
    """Declared preferences (explicit)."""

    __tablename__ = "style_profiles"
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    data: Mapped[dict] = mapped_column(JSONType, default=dict)            # StyleProfile


class StylePreferenceModel(Base, TimestampMixin):
    """Learned preference model (AdPredictor weights), versioned."""

    __tablename__ = "style_preferences"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    version: Mapped[int] = mapped_column(Integer, default=0)
    n_updates: Mapped[int] = mapped_column(Integer, default=0)
    model: Mapped[dict] = mapped_column(JSONType, default=dict)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True, index=True)


class StoredImage(Base, TimestampMixin):
    __tablename__ = "stored_images"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(24))                         # garment | body | face
    path: Mapped[str] = mapped_column(String(512))
    media_type: Mapped[str] = mapped_column(String(64))
    sha256: Mapped[str] = mapped_column(String(64), index=True)


class WardrobeItem(Base, TimestampMixin):
    __tablename__ = "wardrobe_items"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(40), index=True)         # wardrobe category (T-shirts…)
    slot: Mapped[str] = mapped_column(String(16), index=True)
    subcategory: Mapped[str] = mapped_column(String(48), index=True)
    color_name: Mapped[str] = mapped_column(String(48), index=True)
    garment: Mapped[dict] = mapped_column(JSONType)                       # full Garment document
    image_id: Mapped[str | None] = mapped_column(ForeignKey("stored_images.id", ondelete="SET NULL"))
    owned: Mapped[bool] = mapped_column(Boolean, default=True)
    archived: Mapped[bool] = mapped_column(Boolean, default=False)
    attributes: Mapped[list[GarmentAttribute]] = relationship(cascade="all, delete-orphan", back_populates="item")


class GarmentAttribute(Base, TimestampMixin):
    """Per-attribute provenance and confidence; also the log for calibration studies."""

    __tablename__ = "garment_attributes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    item_id: Mapped[str] = mapped_column(ForeignKey("wardrobe_items.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(48))
    value: Mapped[str | None] = mapped_column(String(200))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    source: Mapped[str] = mapped_column(String(16))
    model_value: Mapped[str | None] = mapped_column(String(200))          # what the model predicted
    model_confidence: Mapped[float | None] = mapped_column(Float)
    corrected: Mapped[bool] = mapped_column(Boolean, default=False)
    item: Mapped[WardrobeItem] = relationship(back_populates="attributes")
    __table_args__ = (UniqueConstraint("item_id", "name"),)


class FashionEmbedding(Base, TimestampMixin):
    __tablename__ = "fashion_embeddings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    owner_type: Mapped[str] = mapped_column(String(16))                   # garment | outfit
    owner_id: Mapped[str] = mapped_column(String(32), index=True)
    encoder: Mapped[str] = mapped_column(String(32))
    attr_vec: Mapped[list | None] = mapped_column(Vector(64))
    clip_vec: Mapped[list | None] = mapped_column(Vector(512), nullable=True)
    __table_args__ = (UniqueConstraint("owner_type", "owner_id", "encoder"),)


class Occasion(Base):
    __tablename__ = "occasions"
    key: Mapped[str] = mapped_column(String(32), primary_key=True)
    label: Mapped[str] = mapped_column(String(64))
    formality_min: Mapped[float] = mapped_column(Float)
    formality_max: Mapped[float] = mapped_column(Float)
    spec: Mapped[dict] = mapped_column(JSONType, default=dict)


class WeatherSnapshot(Base):
    __tablename__ = "weather_context"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)
    data: Mapped[dict] = mapped_column(JSONType)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Recommendation(Base, TimestampMixin):
    """One request (e.g. 'style this jacket') with its context and ranking config."""

    __tablename__ = "recommendations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(24))                         # style_item | wardrobe | why_not | modify | chat
    anchor: Mapped[dict | None] = mapped_column(JSONType)
    context: Mapped[dict] = mapped_column(JSONType, default=dict)         # occasion, weather, weights, experiment arm
    preference_model_version: Mapped[int] = mapped_column(Integer, default=0)
    experiment_arm: Mapped[str | None] = mapped_column(String(48))
    outfits: Mapped[list[OutfitRow]] = relationship(back_populates="recommendation")


class OutfitRow(Base, TimestampMixin):
    __tablename__ = "outfits"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    recommendation_id: Mapped[str | None] = mapped_column(ForeignKey("recommendations.id", ondelete="SET NULL"), index=True)
    role: Mapped[str | None] = mapped_column(String(24))
    aesthetic: Mapped[str | None] = mapped_column(String(32))
    rank: Mapped[int | None] = mapped_column(Integer)
    evaluation: Mapped[dict] = mapped_column(JSONType)                    # OutfitEvaluation
    overall: Mapped[float] = mapped_column(Float)
    saved: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    favorite: Mapped[bool] = mapped_column(Boolean, default=False)
    rating: Mapped[int | None] = mapped_column(Integer)
    notes: Mapped[str | None] = mapped_column(Text)
    recommendation: Mapped[Recommendation | None] = relationship(back_populates="outfits")
    items: Mapped[list[OutfitItem]] = relationship(cascade="all, delete-orphan")


class OutfitItem(Base):
    __tablename__ = "outfit_items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    outfit_id: Mapped[str] = mapped_column(ForeignKey("outfits.id", ondelete="CASCADE"), index=True)
    wardrobe_item_id: Mapped[str | None] = mapped_column(ForeignKey("wardrobe_items.id", ondelete="SET NULL"))
    catalog_key: Mapped[str | None] = mapped_column(String(80))
    slot: Mapped[str] = mapped_column(String(16))
    owned: Mapped[bool] = mapped_column(Boolean)


class RecommendationFeedback(Base, TimestampMixin):
    __tablename__ = "recommendation_feedback"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    outfit_id: Mapped[str] = mapped_column(ForeignKey("outfits.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(16))                         # love | like | dislike | never
    predicted_p: Mapped[float | None] = mapped_column(Float)             # model belief before update (calibration)
    model_version_before: Mapped[int] = mapped_column(Integer, default=0)


class Experiment(Base, TimestampMixin):
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String(48), primary_key=True)        # e.g. exp_001_baseline
    title: Mapped[str] = mapped_column(String(200))
    config: Mapped[dict] = mapped_column(JSONType, default=dict)
    results: Mapped[dict] = mapped_column(JSONType, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="pending")


Index("ix_outfits_user_saved", OutfitRow.user_id, OutfitRow.saved)
# HNSW index for cosine similarity search (created in migration 0001; declared here so autogenerate keeps it)
Index("ix_fashion_embeddings_attr_hnsw", FashionEmbedding.attr_vec, postgresql_using="hnsw",
      postgresql_ops={"attr_vec": "vector_cosine_ops"})


class GarmentDraft(Base, TimestampMixin):
    """Result of /garments/analyze before the user confirms it (keeps the model's raw output)."""

    __tablename__ = "garment_drafts"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    image_id: Mapped[str | None] = mapped_column(ForeignKey("stored_images.id", ondelete="SET NULL"))
    garment: Mapped[dict | None] = mapped_column(JSONType)
    measurements: Mapped[dict] = mapped_column(JSONType, default=dict)   # colours/pattern when type unknown
    diagnostics: Mapped[dict] = mapped_column(JSONType, default=dict)


# --------------------------------------------------------------------------- #
# v0.2 — learned ranking models, stylist sessions and memory
# --------------------------------------------------------------------------- #
class RankingModel(Base, TimestampMixin):
    """Per-user learned components (LTR weights, P(like) calibration) and global ones (user_id NULL)."""

    __tablename__ = "ranking_models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=True)
    kind: Mapped[str] = mapped_column(String(32))          # ltr | pref_calibration | attr_calibration
    params: Mapped[dict] = mapped_column(JSONType, default=dict)
    __table_args__ = (UniqueConstraint("user_id", "kind"),)


class StylistSession(Base, TimestampMixin):
    __tablename__ = "stylist_sessions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(200), default="New conversation")
    messages: Mapped[list[StylistMessage]] = relationship(cascade="all, delete-orphan", order_by="StylistMessage.id")


class StylistMessage(Base, TimestampMixin):
    __tablename__ = "stylist_messages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("stylist_sessions.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(16))           # user | assistant
    content: Mapped[str] = mapped_column(Text)
    outfit_ids: Mapped[list] = mapped_column(JSONType, default=list)
    plan: Mapped[dict | None] = mapped_column(JSONType, nullable=True)
    faithfulness: Mapped[dict | None] = mapped_column(JSONType, nullable=True)


class StylistMemory(Base, TimestampMixin):
    __tablename__ = "stylist_memories"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(16))
    text: Mapped[str] = mapped_column(Text)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    source_session_id: Mapped[str | None] = mapped_column(ForeignKey("stylist_sessions.id", ondelete="SET NULL"))
