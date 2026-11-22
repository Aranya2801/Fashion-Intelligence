"""Persistence and online updates for learned ranking components (v0.2)."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.core.types import OutfitEvaluation
from ai.personalization.calibration import ProbitCalibrator
from ai.ranking.ltr import LearnedWeights
from ai.vision.verification import AttributeCalibration
from app.models.entities import GarmentAttribute, OutfitRow, RankingModel, RecommendationFeedback


def _row(db: Session, user_id: str | None, kind: str) -> RankingModel | None:
    q = select(RankingModel).where(RankingModel.kind == kind)
    q = q.where(RankingModel.user_id.is_(None)) if user_id is None else q.where(RankingModel.user_id == user_id)
    return db.scalar(q)


def _save(db: Session, user_id: str | None, kind: str, params: dict) -> None:
    r = _row(db, user_id, kind)
    if r is None:
        db.add(RankingModel(user_id=user_id, kind=kind, params=params))
    else:
        r.params = params


def load_ltr(db: Session, user_id: str) -> LearnedWeights:
    r = _row(db, user_id, "ltr")
    return LearnedWeights.from_dict(r.params) if r else LearnedWeights()


def load_calibrator(db: Session, user_id: str) -> ProbitCalibrator:
    r = _row(db, user_id, "pref_calibration")
    return ProbitCalibrator.from_dict(r.params) if r else ProbitCalibrator()


def load_attr_calibration(db: Session) -> AttributeCalibration:
    r = _row(db, None, "attr_calibration")
    return AttributeCalibration.from_dict(r.params) if r else AttributeCalibration()


def on_feedback(db: Session, user_id: str, row: OutfitRow, kind: str, latent_z: float) -> dict:
    """Update LTR with pairs from the same recommendation set and the P(like) calibrator."""
    ltr = load_ltr(db, user_id)
    cal = load_calibrator(db, user_id)
    cal.observe(latent_z, int(kind in ("love", "like")))
    cal.fit()
    n_pairs = 0
    if row.recommendation_id:
        siblings = db.scalars(select(OutfitRow).where(OutfitRow.recommendation_id == row.recommendation_id)).all()
        labels = {}
        for fb in db.scalars(select(RecommendationFeedback).where(
                RecommendationFeedback.outfit_id.in_([s.id for s in siblings]))):
            labels[fb.outfit_id] = fb.kind  # latest wins
        labels[row.id] = kind
        shown = []
        for s in siblings:
            ev = OutfitEvaluation.model_validate(s.evaluation)
            shown.append(({d: v.score for d, v in ev.dimensions.items()}, labels.get(s.id)))
        n_pairs = ltr.update_from_feedback(shown)
    _save(db, user_id, "ltr", ltr.to_dict())
    _save(db, user_id, "pref_calibration", cal.to_dict())
    return {"ltr_pairs": n_pairs, "relative_importance": ltr.relative_importance(),
            "calibration": {"a": round(cal.a, 3), "b": round(cal.b, 3), "n": len(cal.zs)}}


def refit_attribute_calibration(db: Session) -> dict:
    """Model-level: fit isotonic maps from every user's confirmed-vs-corrected attribute log."""
    rows = [(a.name, a.model_confidence, a.corrected) for a in db.scalars(
        select(GarmentAttribute).where(GarmentAttribute.model_confidence.is_not(None),
                                       GarmentAttribute.source.in_(["llm_vision", "user"])))]
    cal = AttributeCalibration().fit(rows)
    _save(db, None, "attr_calibration", cal.to_dict())
    return {"attributes": cal.counts}
