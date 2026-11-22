"""Outfit generation, Why-Not?, modification, feedback, saved looks, stylist chat, try-on."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.core.types import Garment, HardConstraint, Outfit, OutfitEvaluation
from ai.knowledge.catalog import make_garment
from ai.ranking.ranker import aesthetic_compatibility, evaluate
from ai.recommendation.generator import ROLE_LABELS, OutfitGenerator
from ai.recommendation.why_not import why_not
from ai.tryon.interface import UnconfiguredTryOn
from app.api.deps import claude_client, current_user
from app.db.session import get_db
from app.models.entities import GarmentDraft, OutfitRow, RecommendationFeedback, User, WardrobeItem
from app.schemas.api import ChatIn, FeedbackIn, ModifyIn, OutfitPatch, RecommendIn, WhyNotIn
from app.services import dna as dna_svc
from app.services import recommend as rec_svc
from app.services import wardrobe as wd_svc
from app.services.stylist import Stylist

router = APIRouter(tags=["recommendations"])


def _anchor(db: Session, user: User, body: RecommendIn) -> Garment | None:
    if body.anchor_item_id:
        row = db.get(WardrobeItem, body.anchor_item_id)
        if row is None or row.user_id != user.id:
            raise HTTPException(404, "Anchor item not found")
        return wd_svc.to_garment(row)
    if body.anchor_draft_id:
        d = db.get(GarmentDraft, body.anchor_draft_id)
        if d is None or d.user_id != user.id or not d.garment:
            raise HTTPException(404, "Draft not found or not resolved")
        g = Garment.model_validate(d.garment)
        g.id, g.owned = f"anchor:{d.id}", False
        return g
    return None


@router.post("/recommendations/style")
async def style_item(body: RecommendIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Upload ONE item → several personalised, meaningfully different looks."""
    anchor = _anchor(db, user, body)
    ctx, meta = await rec_svc.build_context(db, user, occasion=body.occasion, use_weather=body.use_weather,
                                            weights=body.weights, latitude=body.latitude, longitude=body.longitude)
    wardrobe = wd_svc.wardrobe_garments(db, user.id)
    looks = OutfitGenerator(ctx).generate(anchor, wardrobe, wardrobe_only=body.wardrobe_only,
                                          roles=body.roles, aesthetics=body.aesthetics)
    if not looks:
        raise HTTPException(422, "Not enough items to build a complete outfit (need a top, bottom and footwear "
                                 "or allow catalogue suggestions).")
    kind = "wardrobe" if body.wardrobe_only else "style_item"
    rec, rows = rec_svc.persist(db, user, kind, looks, meta, anchor=anchor.model_dump(mode="json") if anchor else None)
    return {"recommendation_id": rec.id, "context": meta, "roles": ROLE_LABELS,
            "looks": [rec_svc.serialize(r) for r in rows]}


@router.post("/recommendations/why-not")
async def why_not_endpoint(body: WhyNotIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    wardrobe = wd_svc.wardrobe_garments(db, user.id)
    by_id = {g.id: g for g in wardrobe}
    items = [by_id[i] for i in body.item_ids if i in by_id]
    for sub, col in body.catalog_items:
        try:
            items.append(make_garment(sub, col, owned=False, gid=f"cat:{sub}:{col.replace(' ', '_')}"))
        except KeyError as exc:
            raise HTTPException(422, f"Unknown catalogue item {sub}/{col}") from exc
    if len(items) < 2:
        raise HTTPException(422, "Provide at least two items.")
    ctx, meta = await rec_svc.build_context(db, user, occasion=body.occasion, use_weather=body.use_weather)
    r = why_not(Outfit(items=items), ctx, wardrobe, aesthetic=body.aesthetic)
    evals = [r.original] + ([r.alternative] if r.alternative else [])
    _, rows = rec_svc.persist(db, user, "why_not", evals, meta)
    return {
        "original": rec_svc.serialize(rows[0]),
        "main_issues": [e.model_dump() for e in r.main_issues],
        "alternative": rec_svc.serialize(rows[1]) if r.alternative else None,
        "swaps": [s.__dict__ for s in r.swaps],
    }


@router.post("/outfits/{outfit_id}/modify")
async def modify(outfit_id: str, body: ModifyIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    row = db.get(OutfitRow, outfit_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(404, "Outfit not found")
    if body.directive not in OutfitGenerator.DIRECTIVES:
        raise HTTPException(422, f"Directive must be one of {sorted(OutfitGenerator.DIRECTIVES)}")
    ctx, meta = await rec_svc.build_context(db, user, occasion=None, use_weather=True)
    base = OutfitEvaluation.model_validate(row.evaluation).outfit
    ev = OutfitGenerator(ctx).modify(base, body.directive, wd_svc.wardrobe_garments(db, user.id), body.wardrobe_only)
    ev.outfit.role = row.role
    _, rows = rec_svc.persist(db, user, "modify", [ev], {**meta, "directive": body.directive, "from": outfit_id})
    return rec_svc.serialize(rows[0])


@router.post("/feedback")
def feedback(body: FeedbackIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Writes ONLY to the learned preference model (+ 'never' constraints). Physical profile is untouched."""
    row = db.get(OutfitRow, body.outfit_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(404, "Outfit not found")
    dna = dna_svc.load_dna(db, user)
    pm = dna_svc.load_preference_model(db, user.id, dna.style)
    outfit = OutfitEvaluation.model_validate(row.evaluation).outfit
    p_before, _ = pm.predict(outfit)
    latent_z = pm.latent(outfit)
    db.add(RecommendationFeedback(user_id=user.id, outfit_id=row.id, kind=body.kind, predicted_p=p_before,
                                  model_version_before=pm.version))
    pm.feedback(outfit, body.kind)
    dna_svc.save_preference_model(db, user.id, pm)
    if body.kind == "never":
        cons = dna.constraints + [HardConstraint(kind="combination", value="+".join(sorted(g.id for g in outfit.items)))]
        dna_svc.save_constraints(db, user.id, cons)
    p_after, _ = pm.predict(outfit)
    from app.services import learning

    upd = learning.on_feedback(db, user.id, row, body.kind, latent_z)
    return {"predicted_before": round(p_before, 3), "predicted_after": round(p_after, 3),
            "model_version": pm.version, "learned": pm.learned_summary(5), "ranking": upd}


@router.get("/outfits")
def list_outfits(saved: bool = True, user: User = Depends(current_user), db: Session = Depends(get_db)):
    q = select(OutfitRow).where(OutfitRow.user_id == user.id)
    if saved:
        q = q.where(OutfitRow.saved.is_(True))
    rows = db.scalars(q.order_by(OutfitRow.created_at.desc()).limit(100)).all()
    return {"outfits": [rec_svc.serialize(r) for r in rows]}


@router.patch("/outfits/{outfit_id}")
def patch_outfit(outfit_id: str, body: OutfitPatch, user: User = Depends(current_user), db: Session = Depends(get_db)):
    row = db.get(OutfitRow, outfit_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(404, "Outfit not found")
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(row, k, v)
    return rec_svc.serialize(row)


@router.delete("/outfits/{outfit_id}", status_code=204)
def delete_outfit(outfit_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    row = db.get(OutfitRow, outfit_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(404, "Outfit not found")
    db.delete(row)


@router.post("/outfits/{outfit_id}/recreate")
async def recreate(outfit_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Re-score a saved outfit with today's context and the current preference model."""
    row = db.get(OutfitRow, outfit_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(404, "Outfit not found")
    ctx, meta = await rec_svc.build_context(db, user, occasion=None, use_weather=True)
    o = OutfitEvaluation.model_validate(row.evaluation).outfit
    ev = evaluate(o, ctx, o.target_aesthetic)
    ev.outfit.role = row.role
    _, rows = rec_svc.persist(db, user, "modify", [ev], {**meta, "recreated_from": outfit_id})
    return rec_svc.serialize(rows[0])


@router.get("/aesthetics/compatibility")
async def aesthetics(user: User = Depends(current_user), db: Session = Depends(get_db)):
    ctx, _ = await rec_svc.build_context(db, user, occasion=None, use_weather=False)
    return {"aesthetics": aesthetic_compatibility(ctx, wd_svc.wardrobe_garments(db, user.id)),
            "note": "Compatibility of each aesthetic with your body, colour and declared/learned preferences."}


@router.post("/stylist/chat")
async def chat(body: ChatIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return await Stylist(db, user, claude_client()).chat(body.message, body.history, body.anchor_item_id,
                                                         body.session_id)


@router.get("/stylist/sessions")
def sessions(user: User = Depends(current_user), db: Session = Depends(get_db)):
    from app.models.entities import StylistSession

    rows = db.scalars(select(StylistSession).where(StylistSession.user_id == user.id)
                      .order_by(StylistSession.created_at.desc()).limit(50)).all()
    return {"sessions": [{"id": r.id, "title": r.title, "created_at": r.created_at, "n": len(r.messages)} for r in rows]}


@router.get("/stylist/sessions/{session_id}")
def session_detail(session_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    from app.models.entities import StylistSession

    s = db.get(StylistSession, session_id)
    if s is None or s.user_id != user.id:
        raise HTTPException(404, "Session not found")
    outfits = {}
    for m in s.messages:
        for oid in m.outfit_ids or []:
            r = db.get(OutfitRow, oid)
            if r:
                outfits[oid] = rec_svc.serialize(r)
    return {"id": s.id, "title": s.title, "messages": [
        {"role": m.role, "content": m.content, "outfits": [outfits[o] for o in (m.outfit_ids or []) if o in outfits],
         "plan": m.plan, "faithfulness": m.faithfulness, "created_at": m.created_at} for m in s.messages]}


@router.get("/stylist/memories")
def memories(user: User = Depends(current_user), db: Session = Depends(get_db)):
    from app.models.entities import StylistMemory

    rows = db.scalars(select(StylistMemory).where(StylistMemory.user_id == user.id)
                      .order_by(StylistMemory.created_at.desc())).all()
    return {"memories": [{"id": r.id, "kind": r.kind, "text": r.text, "expires_at": r.expires_at} for r in rows]}


@router.delete("/stylist/memories/{memory_id}", status_code=204)
def forget(memory_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    from app.models.entities import StylistMemory

    r = db.get(StylistMemory, memory_id)
    if r is None or r.user_id != user.id:
        raise HTTPException(404, "Memory not found")
    db.delete(r)


@router.get("/learning/state")
def learning_state(user: User = Depends(current_user), db: Session = Depends(get_db)):
    from app.services import learning

    ltr = learning.load_ltr(db, user.id)
    cal = learning.load_calibrator(db, user.id)
    return {"ltr": {"pairs": ltr.n_pairs, "active": ltr.n_pairs >= 10, "weights": ltr.weights(),
                    "relative_importance": ltr.relative_importance()},
            "calibration": {"a": cal.a, "b": cal.b, "n": len(cal.zs), "active": len(cal.zs) >= cal.min_samples}}


@router.post("/learning/attribute-calibration/refit")
def refit_attr(user: User = Depends(current_user), db: Session = Depends(get_db)):
    from app.services import learning

    out = learning.refit_attribute_calibration(db)
    from app.api import deps
    deps._vision = None  # engine reloads with the new calibration
    return out


@router.post("/tryon", status_code=501)
def tryon():
    t = UnconfiguredTryOn()
    return {"available": t.available, "status": "experimental_future_work",
            "message": "Virtual try-on is not implemented. ARANYA does not fake try-on images; "
                       "see docs/methodology/virtual-try-on.md for the integration contract."}
