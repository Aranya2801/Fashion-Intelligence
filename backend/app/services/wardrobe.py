from __future__ import annotations

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.core.types import Garment, Source
from ai.embeddings.encoders import AttributeEncoder, cosine
from ai.knowledge.taxonomy import wardrobe_category
from app.core.config import get_settings
from app.models.entities import FashionEmbedding, GarmentAttribute, WardrobeItem

ENC = AttributeEncoder()
TRACKED = ("subcategory", "color", "pattern", "material", "fit", "texture", "silhouette", "length", "collar", "sleeve")


def _attr_value(g: Garment, name: str):
    if name == "color":
        return g.dominant_color.name
    v = getattr(g, name, None)
    return getattr(v, "value", v)


def to_garment(row: WardrobeItem) -> Garment:
    g = Garment.model_validate(row.garment)
    g.id, g.owned = row.id, row.owned
    return g


def list_items(db: Session, user_id: str, include_archived: bool = False) -> list[WardrobeItem]:
    q = select(WardrobeItem).where(WardrobeItem.user_id == user_id)
    if not include_archived:
        q = q.where(WardrobeItem.archived.is_(False))
    return list(db.scalars(q.order_by(WardrobeItem.created_at.desc())))


def wardrobe_garments(db: Session, user_id: str) -> list[Garment]:
    return [to_garment(r) for r in list_items(db, user_id)]


def add_item(db: Session, user_id: str, g: Garment, image_id: str | None = None,
             model_draft: Garment | None = None) -> WardrobeItem:
    row = WardrobeItem(user_id=user_id, name=g.label(), category=wardrobe_category(g.subcategory),
                       slot=g.slot.value, subcategory=g.subcategory, color_name=g.dominant_color.name,
                       garment=g.model_dump(mode="json"), image_id=image_id, owned=True)
    db.add(row)
    db.flush()
    g.id = row.id
    row.garment = g.model_dump(mode="json")
    draft = model_draft or g
    for name in TRACKED:
        mv = _attr_value(draft, name)
        fv = _attr_value(g, name)
        src = g.provenance.get(name, Source.PRIOR)
        corrected = mv is not None and fv != mv
        db.add(GarmentAttribute(
            item_id=row.id, name=name, value=None if fv is None else str(fv),
            confidence=1.0 if corrected else g.confidence.get(name, 0.0),
            source=(Source.USER if corrected else src).value if hasattr(src, "value") else str(src),
            model_value=None if mv is None else str(mv), model_confidence=draft.confidence.get(name),
            corrected=corrected,
        ))
    upsert_embedding(db, user_id, g)
    return row


def update_item(db: Session, row: WardrobeItem, changes: dict) -> WardrobeItem:
    g = to_garment(row)
    data = g.model_dump()
    for k, v in changes.items():
        if k in data and v is not None:
            data[k] = v
    g2 = Garment.model_validate(data)
    for k in changes:
        g2.confidence[k] = 1.0
        g2.provenance[k] = Source.USER
        if k in g2.needs_confirmation:
            g2.needs_confirmation.remove(k)
    row.garment = g2.model_dump(mode="json")
    row.name, row.subcategory, row.slot = g2.label(), g2.subcategory, g2.slot.value
    row.color_name, row.category = g2.dominant_color.name, wardrobe_category(g2.subcategory)
    for a in row.attributes:
        if a.name in changes or (a.name == "color" and "dominant_color" in changes):
            a.value = str(_attr_value(g2, a.name))
            a.corrected = a.model_value is not None and a.value != a.model_value
            a.source, a.confidence = Source.USER.value, 1.0
    upsert_embedding(db, row.user_id, g2)
    return row


def upsert_embedding(db: Session, user_id: str, g: Garment) -> None:
    vec = ENC.encode(g).tolist()
    row = db.scalar(select(FashionEmbedding).where(FashionEmbedding.owner_type == "garment",
                                                   FashionEmbedding.owner_id == g.id,
                                                   FashionEmbedding.encoder == ENC.name))
    if row is None:
        db.add(FashionEmbedding(user_id=user_id, owner_type="garment", owner_id=g.id, encoder=ENC.name, attr_vec=vec))
    else:
        row.attr_vec = vec


def similar_items(db: Session, user_id: str, g: Garment, k: int = 6) -> list[tuple[str, float]]:
    vec = ENC.encode(g)
    if not get_settings().is_sqlite:
        from pgvector.sqlalchemy import Vector as PGVector
        from sqlalchemy import Float as SAFloat
        from sqlalchemy import bindparam

        q = bindparam("q", vec.tolist(), type_=PGVector(len(vec)))
        dist = FashionEmbedding.attr_vec.op("<=>", return_type=SAFloat())(q)  # pgvector cosine distance (HNSW)
        rows = db.execute(select(FashionEmbedding.owner_id, dist.label("d"))
                          .where(FashionEmbedding.user_id == user_id, FashionEmbedding.owner_type == "garment",
                                 FashionEmbedding.owner_id != g.id).order_by(dist).limit(k)).all()
        return [(r[0], round(1 - float(r[1]), 4)) for r in rows]
    rows = db.scalars(select(FashionEmbedding).where(FashionEmbedding.user_id == user_id,
                                                     FashionEmbedding.owner_type == "garment",
                                                     FashionEmbedding.owner_id != g.id)).all()
    sims = sorted(((r.owner_id, cosine(vec, np.array(r.attr_vec))) for r in rows), key=lambda x: -x[1])
    return [(i, round(s, 4)) for i, s in sims[:k]]
