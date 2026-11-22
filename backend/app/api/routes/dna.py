"""Personal Fashion DNA: read, onboarding analysis and manual correction."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from ai.core.types import Inferred
from ai.vision.body import analyse_view, build_physical_profile
from ai.vision.color_science import image_quality
from ai.vision.garment_vision import load_rgb
from ai.vision.personal_color import FaceNotFound, build_color_profile, rescore_palette
from ai.vision.pose import PoseEstimator, PoseUnavailable
from app.api.deps import current_user, pose_estimator
from app.db.session import get_db
from app.models.entities import StoredImage, User
from app.schemas.api import ColorCorrection, ContextPatch, PaletteOverride, PhysicalCorrection, StylePatch
from app.services import dna as dna_svc
from app.services import storage

router = APIRouter(prefix="/dna", tags=["personal-fashion-dna"])
log = logging.getLogger("aranya.dna")


@router.get("")
def get_dna(user: User = Depends(current_user), db: Session = Depends(get_db)):
    dna = dna_svc.load_dna(db, user)
    pm = dna_svc.load_preference_model(db, user.id, dna.style)
    return {"dna": dna.model_dump(mode="json"), "learned_preferences": pm.learned_summary(),
            "preference_model": {"version": pm.version, "n_updates": pm.n_updates}}


@router.get("/summary")
def summary(user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Dashboard metrics: how complete and how confident each profile section is."""
    dna = dna_svc.load_dna(db, user)
    p, c = dna.physical, dna.color
    body_fields = [p.frame, p.torso_length, p.shoulder_structure, p.leg_torso_ratio, p.shoulder_waist_ratio]
    color_fields = [c.skin_lab, c.undertone, c.contrast_level, c.hair_color]

    def section(fields):
        known = [f for f in fields if f.is_known]
        return {"completeness": round(100 * len(known) / len(fields)),
                "confidence": round(100 * (sum(f.confidence for f in known) / len(known)) if known else 0)}

    s = dna.style
    style_fields = [bool(s.aesthetics), bool(s.fits), bool(s.colors or s.avoid_colors), bool(s.footwear)]
    return {"name": dna.display_name, "body": section(body_fields), "color": section(color_fields),
            "style": {"completeness": round(100 * sum(style_fields) / len(style_fields)),
                      "confidence": 100 if any(style_fields) else 0},
            "needs_confirmation": [f"physical.{k}" for k, v in p if isinstance(v, Inferred) and v.needs_confirmation]
            + [f"color.{k}" for k, v in c if isinstance(v, Inferred) and v.needs_confirmation]}


async def _read(file: UploadFile) -> tuple[bytes, str]:
    data = await file.read()
    storage.validate_image(data, file.content_type or "")
    return data, file.content_type or "image/jpeg"


@router.post("/onboarding/body")
async def onboard_body(
    front: UploadFile = File(...), side: UploadFile | None = File(None), back: UploadFile | None = File(None),
    height_cm: float | None = Form(None), shoulder_cm: float | None = Form(None), waist_cm: float | None = Form(None),
    hip_cm: float | None = Form(None), retain_photos: bool = Form(False),
    user: User = Depends(current_user), db: Session = Depends(get_db), pose: PoseEstimator = Depends(pose_estimator),
):
    measurements = {k: v for k, v in {"shoulder": shoulder_cm, "waist": waist_cm, "hip": hip_cm}.items() if v}
    views, diag = [], {"views": {}, "pose_model": str(pose.model_path), "pose_available": pose.available}
    for name, f in (("front", front), ("side", side), ("back", back)):
        if f is None:
            continue
        data, mt = await _read(f)
        rgb = load_rgb(data)
        q = image_quality(rgb)
        try:
            pr = pose.detect(rgb)
            vm = analyse_view(pr, name, quality=q["overall"])
            views.append(vm)
            diag["views"][name] = {"quality": q, "values": vm.values, "confidence": vm.confidence, "notes": vm.notes}
        except PoseUnavailable as exc:
            diag["views"][name] = {"quality": q, "error": str(exc)}
        if retain_photos:
            path, sha = storage.save(user.id, data, mt)
            db.add(StoredImage(user_id=user.id, kind="body", path=path, media_type=mt, sha256=sha))
    if not views and not (height_cm or measurements):
        raise HTTPException(422, {"message": "Body analysis unavailable for these photos and no manual "
                                             "measurements were provided.", "diagnostics": diag})
    existing = dna_svc.load_dna(db, user).physical
    phys = build_physical_profile(views, height_cm=height_cm, measurements_cm=measurements, existing=existing)
    dna_svc.save_physical(db, user.id, phys, diag)
    return {"physical": phys.model_dump(mode="json"), "diagnostics": diag,
            "photos_retained": retain_photos}


@router.post("/onboarding/color")
async def onboard_color(
    photos: list[UploadFile] = File(...), retain_photos: bool = Form(False),
    user: User = Depends(current_user), db: Session = Depends(get_db),
):
    imgs = []
    for f in photos[:4]:
        data, mt = await _read(f)
        imgs.append(load_rgb(data))
        if retain_photos:
            path, sha = storage.save(user.id, data, mt)
            db.add(StoredImage(user_id=user.id, kind="face", path=path, media_type=mt, sha256=sha))
    existing = dna_svc.load_dna(db, user).color
    try:
        cp = build_color_profile(imgs, existing=existing)
    except FaceNotFound as exc:
        raise HTTPException(422, str(exc)) from exc
    dna_svc.save_color(db, user.id, cp)
    return {"color": cp.model_dump(mode="json")}


@router.patch("/physical")
def correct_physical(body: PhysicalCorrection, user: User = Depends(current_user), db: Session = Depends(get_db)):
    dna = dna_svc.load_dna(db, user)
    phys = dna.physical
    setattr(phys, body.field, Inferred.user(body.value))
    dna_svc.save_physical(db, user.id, phys)
    return {"physical": phys.model_dump(mode="json")}


@router.patch("/color")
def correct_color(body: ColorCorrection, user: User = Depends(current_user), db: Session = Depends(get_db)):
    cp = dna_svc.load_dna(db, user).color
    setattr(cp, body.field, Inferred.user(body.value))
    if body.field == "contrast_level":
        from ai.vision.personal_color import contrast_label
        cp.contrast_label = Inferred.user(contrast_label(float(body.value)))
    cp = rescore_palette(cp)
    dna_svc.save_color(db, user.id, cp)
    return {"color": cp.model_dump(mode="json")}


@router.patch("/palette/{color_name}")
def override_palette(color_name: str, body: PaletteOverride, user: User = Depends(current_user),
                     db: Session = Depends(get_db)):
    cp = dna_svc.load_dna(db, user).color
    for p in cp.palette:
        if p.name == color_name:
            p.tier, p.user_override = body.tier, True
            p.reasons = [*p.reasons, "set by you"]
            break
    else:
        raise HTTPException(404, "Colour not in palette")
    dna_svc.save_color(db, user.id, cp)
    return {"palette": [p.model_dump() for p in cp.palette]}


@router.put("/style")
def put_style(body: StylePatch, user: User = Depends(current_user), db: Session = Depends(get_db)):
    dna_svc.save_style(db, user.id, body)
    return {"style": body.model_dump(mode="json")}


@router.put("/context")
def put_context(body: ContextPatch, user: User = Depends(current_user), db: Session = Depends(get_db)):
    ctx = body.model_dump(exclude={"age", "gender"})
    from ai.core.types import ContextProfile
    dna_svc.save_context(db, user.id, ContextProfile(**ctx), age=body.age, gender=body.gender)
    return {"context": ctx}


@router.delete("/constraints/{index}")
def delete_constraint(index: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    cons = dna_svc.load_dna(db, user).constraints
    if not 0 <= index < len(cons):
        raise HTTPException(404, "No such rule")
    cons.pop(index)
    dna_svc.save_constraints(db, user.id, cons)
    return {"constraints": [c.model_dump(mode="json") for c in cons]}
