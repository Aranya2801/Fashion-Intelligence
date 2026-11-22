"""Garment Vision + Digital Wardrobe."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from ai.core.types import Garment
from ai.knowledge.taxonomy import WARDROBE_CATEGORIES
from ai.vision.garment_vision import GarmentVisionEngine, UnknownGarment
from app.api.deps import current_user, vision_engine
from app.db.session import get_db
from app.models.entities import GarmentDraft, StoredImage, User, WardrobeItem
from app.schemas.api import GarmentHints, WardrobeAddIn, WardrobePatch
from app.services import recommend as rec_svc
from app.services import storage
from app.services import wardrobe as wd_svc

router = APIRouter(tags=["wardrobe"])


@router.post("/garments/analyze")
async def analyze_garment(
    image: UploadFile = File(...), hints: str | None = Form(None),
    user: User = Depends(current_user), db: Session = Depends(get_db),
    engine: GarmentVisionEngine = Depends(vision_engine),
):
    """Analyse ONE clothing photo. Returns a draft with per-attribute confidence; nothing is saved to the wardrobe."""
    data = await image.read()
    try:
        mt = storage.validate_image(data, image.content_type or "")
    except storage.UploadRejected as exc:
        raise HTTPException(415, str(exc)) from exc
    h = GarmentHints.model_validate_json(hints) if hints else GarmentHints()
    path, sha = storage.save(user.id, data, mt)
    img = StoredImage(user_id=user.id, kind="garment", path=path, media_type=mt, sha256=sha)
    db.add(img)
    db.flush()
    try:
        g, diag = engine.analyse(data, mt, hints=h.model_dump(exclude_none=True, mode="json"))
    except UnknownGarment as exc:
        cv = exc.cv
        draft = GarmentDraft(user_id=user.id, image_id=img.id, garment=None,
                             measurements={"colors": [c.model_dump() for c in cv.colors],
                                           "pattern": cv.pattern.value, "pattern_confidence": cv.pattern_confidence},
                             diagnostics={"needs": ["subcategory"]})
        db.add(draft)
        db.flush()
        return {"draft_id": draft.id, "status": "needs_user_input", "needs_confirmation": ["subcategory"],
                "message": "I measured the colours but could not identify the garment type. Please select it.",
                "measurements": draft.measurements, "image_id": img.id}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    g.image_path = None
    draft = GarmentDraft(user_id=user.id, image_id=img.id, garment=g.model_dump(mode="json"), diagnostics=diag)
    db.add(draft)
    db.flush()
    return {"draft_id": draft.id, "status": "needs_confirmation" if g.needs_confirmation else "ok",
            "garment": g.model_dump(mode="json"), "needs_confirmation": g.needs_confirmation,
            "diagnostics": diag, "image_id": img.id}


@router.post("/garments/drafts/{draft_id}/resolve")
async def resolve_draft(draft_id: str, hints: GarmentHints, user: User = Depends(current_user),
                        db: Session = Depends(get_db), engine: GarmentVisionEngine = Depends(vision_engine)):
    """Re-run analysis with user-provided attributes (e.g. the garment type)."""
    d = db.get(GarmentDraft, draft_id)
    if d is None or d.user_id != user.id:
        raise HTTPException(404, "Draft not found")
    img = db.get(StoredImage, d.image_id)
    g, diag = engine.analyse(storage.load(img.path), img.media_type, hints=hints.model_dump(exclude_none=True, mode="json"))
    d.garment, d.diagnostics = g.model_dump(mode="json"), diag
    return {"draft_id": d.id, "status": "needs_confirmation" if g.needs_confirmation else "ok",
            "garment": d.garment, "needs_confirmation": g.needs_confirmation, "diagnostics": diag}


_parser = None


@router.post("/garments/analyze-worn")
async def analyze_worn_photo(image: UploadFile = File(...), user: User = Depends(current_user),
                             db: Session = Depends(get_db), engine: GarmentVisionEngine = Depends(vision_engine)):
    """Photo of you WEARING an outfit → one draft per visible garment (human parsing + per-region analysis)."""
    global _parser
    import io as _io

    from PIL import Image as _Image

    from ai.vision.garment_vision import load_rgb, merge
    from ai.vision.parsing import SegformerParser, crop, decompose_outfit_photo

    if _parser is None:
        _parser = SegformerParser()
    if not _parser.available:
        raise HTTPException(501, "Human parsing model unavailable. Install `transformers` and allow the first-run "
                                 "download of mattmosaku/segformer_b2_clothes (see models/README.md).")
    data = await image.read()
    storage.validate_image(data, image.content_type or "")
    rgb = load_rgb(data)
    _, regions = decompose_outfit_photo(rgb, _parser)
    drafts = []
    for region, cv in regions:
        buf = _io.BytesIO()
        _Image.fromarray(crop(rgb, region)).save(buf, "PNG")
        crop_bytes = buf.getvalue()
        sem = {}
        if engine.perception.available:
            try:
                sem = engine.perception.describe(crop_bytes, "image/png")
            except Exception:
                sem = {}
        path, sha = storage.save(user.id, crop_bytes, "image/png")
        img = StoredImage(user_id=user.id, kind="garment", path=path, media_type="image/png", sha256=sha)
        db.add(img)
        db.flush()
        try:
            g = merge(cv, sem, {})
            engine.refine(g, crop(rgb, region))
            d = GarmentDraft(user_id=user.id, image_id=img.id, garment=g.model_dump(mode="json"),
                             diagnostics={"region": region.name, "region_confidence": region.confidence})
            status = "needs_confirmation" if g.needs_confirmation else "ok"
        except UnknownGarment:
            d = GarmentDraft(user_id=user.id, image_id=img.id, garment=None,
                             measurements={"colors": [c.model_dump() for c in cv.colors], "slot": region.slot},
                             diagnostics={"region": region.name})
            status = "needs_user_input"
        db.add(d)
        db.flush()
        drafts.append({"draft_id": d.id, "region": region.name, "slot": region.slot, "status": status,
                       "garment": d.garment, "colors": [c.name for c in cv.colors], "image_id": img.id})
    return {"garments": drafts, "parser": _parser.name}


@router.get("/wardrobe")
def list_wardrobe(user: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = wd_svc.list_items(db, user.id)
    cats: dict[str, list] = {c: [] for c in WARDROBE_CATEGORIES}
    for r in rows:
        cats.setdefault(r.category, []).append({"id": r.id, "name": r.name, "garment": r.garment, "image_id": r.image_id})
    return {"count": len(rows), "categories": cats}


@router.post("/wardrobe", status_code=201)
def add_to_wardrobe(body: WardrobeAddIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    draft_g, image_id = None, None
    if body.draft_id:
        d = db.get(GarmentDraft, body.draft_id)
        if d is None or d.user_id != user.id:
            raise HTTPException(404, "Draft not found")
        draft_g = Garment.model_validate(d.garment) if d.garment else None
        image_id = d.image_id
    g = body.garment
    g.owned = True
    row = wd_svc.add_item(db, user.id, g, image_id=image_id, model_draft=draft_g)
    return {"id": row.id, "garment": row.garment}


@router.patch("/wardrobe/{item_id}")
def patch_item(item_id: str, body: WardrobePatch, user: User = Depends(current_user), db: Session = Depends(get_db)):
    row = db.get(WardrobeItem, item_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(404, "Item not found")
    ch = body.model_dump(exclude_none=True, mode="json")
    if "archived" in ch:
        row.archived = ch.pop("archived")
    if ch:
        wd_svc.update_item(db, row, ch)
    return {"id": row.id, "garment": row.garment, "archived": row.archived}


@router.delete("/wardrobe/{item_id}", status_code=204)
def delete_item(item_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    row = db.get(WardrobeItem, item_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(404, "Item not found")
    if row.image_id:
        img = db.get(StoredImage, row.image_id)
        if img:
            storage.delete(img.path)
            db.delete(img)
    db.delete(row)


@router.get("/wardrobe/{item_id}/similar")
def similar(item_id: str, k: int = 6, user: User = Depends(current_user), db: Session = Depends(get_db)):
    row = db.get(WardrobeItem, item_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(404, "Item not found")
    sims = wd_svc.similar_items(db, user.id, wd_svc.to_garment(row), k)
    names = {r.id: r.name for r in wd_svc.list_items(db, user.id)}
    return {"similar": [{"id": i, "name": names.get(i), "similarity": s} for i, s in sims]}


@router.get("/wardrobe/gaps")
async def gaps(threshold: float = 78.0, user: User = Depends(current_user), db: Session = Depends(get_db)):
    from ai.recommendation.gap_analysis import analyse_gaps

    ctx, _ = await rec_svc.build_context(db, user, occasion=None, use_weather=False)
    return analyse_gaps(wd_svc.wardrobe_garments(db, user.id), ctx, threshold=threshold)


@router.get("/images/{image_id}")
def get_image(image_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    img = db.get(StoredImage, image_id)
    if img is None or img.user_id != user.id:
        raise HTTPException(404, "Not found")
    return Response(storage.load(img.path), media_type=img.media_type, headers={"Cache-Control": "private, max-age=3600"})


@router.delete("/images", status_code=204)
def delete_all_photos(kind: str = "body", user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Privacy control: delete all stored photos of a kind (body | face | garment)."""
    from sqlalchemy import select

    for img in db.scalars(select(StoredImage).where(StoredImage.user_id == user.id, StoredImage.kind == kind)):
        storage.delete(img.path)
        db.delete(img)
