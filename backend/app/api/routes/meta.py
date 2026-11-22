"""Static knowledge for the UI, weather, experiments and health."""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ai.context.weather import WeatherUnavailable
from ai.knowledge.aesthetics import AESTHETICS
from ai.knowledge.colors import COLOR_LIBRARY
from ai.knowledge.occasions import OCCASIONS
from ai.knowledge.taxonomy import SUBCATEGORIES, WARDROBE_CATEGORIES
from ai.ranking.ranker import DEFAULT_WEIGHTS
from app.api.deps import claude_client, current_user, pose_estimator
from app.core.config import ROOT
from app.db.session import get_db
from app.models.entities import User
from app.services import dna as dna_svc
from app.services.recommend import weather_client

router = APIRouter(tags=["meta"])


@router.get("/health")
def health():
    return {"status": "ok", "capabilities": {
        "claude": claude_client().available, "pose_model": pose_estimator().available,
        "weather": "open-meteo", "virtual_try_on": False}}


@router.get("/meta/knowledge")
def knowledge():
    return {
        "subcategories": {k: {"slot": s.slot.value, "label": s.label, "formality": s.formality}
                          for k, s in SUBCATEGORIES.items()},
        "wardrobe_categories": WARDROBE_CATEGORIES,
        "aesthetics": {k: {"label": a.label, "description": a.description} for k, a in AESTHETICS.items()},
        "occasions": {k: {"label": o.label, "formality": o.formality} for k, o in OCCASIONS.items()},
        "colors": [{"name": c.name, "hex": c.hex, "family": c.family, "neutral": c.neutral} for c in COLOR_LIBRARY],
        "default_weights": DEFAULT_WEIGHTS,
    }


@router.get("/weather/current")
async def weather(user: User = Depends(current_user), db: Session = Depends(get_db)):
    ctx = dna_svc.load_dna(db, user).context
    if ctx.latitude is None or ctx.longitude is None:
        raise HTTPException(422, "Set your city or coordinates in the context profile first.")
    try:
        return (await weather_client.current(ctx.latitude, ctx.longitude)).model_dump(mode="json")
    except WeatherUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/weather/geocode")
async def geocode(city: str):
    try:
        lat, lon, label = await weather_client.geocode(city)
    except WeatherUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"latitude": lat, "longitude": lon, "label": label}


@router.get("/experiments")
def experiments():
    d = ROOT / "experiments" / "results"
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            continue
    agent = d / "agent_eval.json"
    rob = d / "robustness_alpha0" / "summary.json"
    return {"experiments": [e for e in out if e.get("id")],
            "agent_eval": json.loads(agent.read_text()) if agent.exists() else None,
            "robustness_alpha0": json.loads(rob.read_text()) if rob.exists() else None}
