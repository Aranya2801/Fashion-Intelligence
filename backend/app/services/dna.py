"""Persistence of Personal Fashion DNA sub-profiles and the learned preference model."""
from __future__ import annotations

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ai.core.types import (
    ColorProfile,
    ContextProfile,
    HardConstraint,
    PersonalFashionDNA,
    PhysicalProfile,
    StyleProfile,
)
from ai.personalization.preference_model import PreferenceModel
from app.models.entities import (
    BodyProfile,
    ColorProfileRow,
    StylePreferenceModel,
    StyleProfileRow,
    User,
    UserProfile,
)


def _get(db: Session, model, user_id: str):
    row = db.get(model, user_id)
    if row is None:
        row = model(user_id=user_id)
        db.add(row)
        db.flush()
    return row


def load_dna(db: Session, user: User) -> PersonalFashionDNA:
    prof = _get(db, UserProfile, user.id)
    body = _get(db, BodyProfile, user.id)
    color = _get(db, ColorProfileRow, user.id)
    style = _get(db, StyleProfileRow, user.id)
    pm = current_preference_row(db, user.id)
    return PersonalFashionDNA(
        user_id=user.id, display_name=user.display_name, age=prof.age, gender=prof.gender,
        physical=PhysicalProfile.model_validate(body.data or {}),
        color=ColorProfile.model_validate(color.data or {}),
        style=StyleProfile.model_validate(style.data or {}),
        context=ContextProfile.model_validate(prof.context or {}),
        constraints=[HardConstraint.model_validate(c) for c in (prof.constraints or [])],
        preference_model_version=pm.version if pm else 0,
    )


def save_physical(db: Session, user_id: str, phys: PhysicalProfile, diagnostics: dict | None = None) -> None:
    row = _get(db, BodyProfile, user_id)
    row.data = phys.model_dump(mode="json")
    row.frame = phys.frame.value
    row.analysis_version += 1
    if diagnostics is not None:
        row.diagnostics = diagnostics


def save_color(db: Session, user_id: str, cp: ColorProfile) -> None:
    row = _get(db, ColorProfileRow, user_id)
    row.data = cp.model_dump(mode="json")
    row.undertone = cp.undertone.value
    row.analysis_version += 1


def save_style(db: Session, user_id: str, sp: StyleProfile) -> None:
    _get(db, StyleProfileRow, user_id).data = sp.model_dump(mode="json")


def save_context(db: Session, user_id: str, ctx: ContextProfile, age=None, gender=None) -> None:
    row = _get(db, UserProfile, user_id)
    row.context = ctx.model_dump(mode="json")
    if age is not None:
        row.age = age
    if gender is not None:
        row.gender = gender


def save_constraints(db: Session, user_id: str, cons: list[HardConstraint]) -> None:
    _get(db, UserProfile, user_id).constraints = [c.model_dump(mode="json") for c in cons]


def current_preference_row(db: Session, user_id: str) -> StylePreferenceModel | None:
    return db.scalar(select(StylePreferenceModel).where(StylePreferenceModel.user_id == user_id,
                                                        StylePreferenceModel.is_current.is_(True)))


def load_preference_model(db: Session, user_id: str, style: StyleProfile) -> PreferenceModel:
    row = current_preference_row(db, user_id)
    if row is None:
        m = PreferenceModel.from_style_profile(style)
        save_preference_model(db, user_id, m)
        return m
    m = PreferenceModel.from_dict(row.model)
    # declared preferences can change: refresh priors without touching learned weights
    m.prior_means = PreferenceModel.from_style_profile(style).prior_means
    return m


def save_preference_model(db: Session, user_id: str, m: PreferenceModel) -> None:
    """Append-only versioning so experiments can replay the model at any point in time."""
    db.execute(update(StylePreferenceModel).where(StylePreferenceModel.user_id == user_id)
               .values(is_current=False))
    db.add(StylePreferenceModel(user_id=user_id, version=m.version, n_updates=m.n_updates,
                                model=m.to_dict(), is_current=True))
