from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from ai.context.comfort import season_for
from ai.context.weather import OpenMeteoClient, WeatherUnavailable
from ai.core.types import OutfitEvaluation, WeatherContext
from ai.ranking.ranker import DEFAULT_WEIGHTS, RankingConfig, RecommendationContext
from app.models.entities import OutfitItem, OutfitRow, Recommendation, User, WeatherSnapshot
from app.services import dna as dna_svc

log = logging.getLogger("aranya.recommend")
weather_client = OpenMeteoClient()
_compat = None


def compat_model():
    """Neural compatibility scorer, only if a trained checkpoint exists (models/compat.pt)."""
    global _compat
    if _compat is None:
        from ai.compat.scorer import NeuralCompatibility

        _compat = NeuralCompatibility()
    return _compat if _compat.available else None


async def build_context(db: Session, user: User, *, occasion: str | None, use_weather: bool,
                        weights: dict | None = None, latitude: float | None = None,
                        longitude: float | None = None) -> tuple[RecommendationContext, dict]:
    dna = dna_svc.load_dna(db, user)
    pm = dna_svc.load_preference_model(db, user.id, dna.style)
    lat = latitude if latitude is not None else dna.context.latitude
    lon = longitude if longitude is not None else dna.context.longitude
    weather: WeatherContext | None = None
    meta: dict = {"weather_status": "disabled"}
    if use_weather and lat is not None and lon is not None:
        try:
            weather = await weather_client.current(lat, lon)
            meta["weather_status"] = "live"
            db.add(WeatherSnapshot(user_id=user.id, latitude=lat, longitude=lon, data=weather.model_dump(mode="json")))
        except WeatherUnavailable as exc:
            meta["weather_status"] = f"unavailable: {exc}"
    elif use_weather:
        meta["weather_status"] = "no location set in context profile"
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in w})
    season = season_for(lat, datetime.now(UTC).month)
    from app.services import learning

    ltr = learning.load_ltr(db, user.id)
    use_ltr = ltr.n_pairs >= 10 and not weights           # explicit request weights override learned ones
    cal = learning.load_calibrator(db, user.id)
    ctx = RecommendationContext(dna=dna, preference_model=pm, occasion=occasion, weather=weather,
                                season=season, config=RankingConfig(weights=w, learned=ltr if use_ltr else None),
                                calibrator=cal if len(cal.zs) >= cal.min_samples else None,
                                compat_model=compat_model())
    meta.update({"season": season, "weights": w, "occasion": occasion,
                 "weather": weather.model_dump(mode="json") if weather else None,
                 "preference_model_version": pm.version,
                 "learned_weights": ltr.relative_importance() if use_ltr else None,
                 "calibrated_preference": ctx.calibrator is not None,
                 "neural_compat": bool(ctx.compat_model and ctx.compat_model.available)})
    return ctx, meta


def persist(db: Session, user: User, kind: str, evals: list[OutfitEvaluation], meta: dict,
            anchor: dict | None = None, arm: str | None = None) -> tuple[Recommendation, list[OutfitRow]]:
    rec = Recommendation(user_id=user.id, kind=kind, anchor=anchor, context=meta,
                         preference_model_version=meta.get("preference_model_version", 0), experiment_arm=arm)
    db.add(rec)
    db.flush()
    rows = []
    for i, ev in enumerate(evals):
        row = OutfitRow(user_id=user.id, recommendation_id=rec.id, role=ev.outfit.role,
                        aesthetic=ev.outfit.target_aesthetic, rank=i, evaluation=ev.model_dump(mode="json"),
                        overall=ev.overall)
        db.add(row)
        db.flush()
        for g in ev.outfit.items:
            db.add(OutfitItem(outfit_id=row.id, slot=g.slot.value, owned=g.owned,
                              wardrobe_item_id=g.id if (g.owned and not g.id.startswith(("cat:", "anchor:"))) else None,
                              catalog_key=g.id if g.id.startswith("cat:") else None))
        rows.append(row)
    return rec, rows


def serialize(row: OutfitRow) -> dict:
    ev = OutfitEvaluation.model_validate(row.evaluation)
    return {
        "id": row.id, "role": row.role, "aesthetic": row.aesthetic, "rank": row.rank,
        "saved": row.saved, "favorite": row.favorite, "rating": row.rating,
        "overall": ev.overall, "style_score": ev.style_score, "comfort_score": ev.comfort_score,
        "breakdown": {k: v.score for k, v in ev.dimensions.items()},
        "confidence": {k: v.confidence for k, v in ev.dimensions.items()},
        "weights": ev.weights, "verdict": ev.verdict, "why_it_works": ev.explanation,
        "issues": [e.model_dump() for e in ev.issues], "owned_fraction": ev.owned_fraction,
        "items": [{"id": g.id, "name": g.label(), "slot": g.slot.value, "subcategory": g.subcategory,
                   "color": g.dominant_color.name, "hex": g.dominant_color.hex, "owned": g.owned,
                   "fit": g.fit.value} for g in ev.outfit.items],
        "evidence": {k: [e.model_dump() for e in v.evidence] for k, v in ev.dimensions.items()},
        "framework_note": ev.framework_note,
    }
