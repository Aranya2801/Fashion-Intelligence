"""
Wardrobe Gap Analysis.

Question: which single missing piece would unlock the most new
high-compatibility outfits?

Method (marginal coverage)
    Let 𝒪(W) be the set of complete outfits (top, bottom, footwear, optional
    outer layer) buildable from wardrobe W with Overall ≥ τ.
    For each catalogue candidate c (pre-filtered by palette tier and
    aesthetic fit) we compute  Δ(c) = |𝒪(W ∪ {c})| − |𝒪(W)|  by
    enumerating only the outfits that contain c. Candidates are ranked by
    Δ(c), ties broken by the mean score of the unlocked outfits.

Category strength compares counts per wardrobe category with a capsule
reference (docs/methodology/gap-analysis.md).
"""
from __future__ import annotations

import itertools
from collections import Counter

from ai.core.types import Garment, Outfit, Slot
from ai.knowledge.catalog import catalog
from ai.knowledge.taxonomy import spec, wardrobe_category
from ai.ranking.ranker import RecommendationContext, evaluate

CAPSULE_REFERENCE = {
    "T-shirts": 4, "Shirts": 3, "Jackets": 2, "Coats": 1, "Hoodies": 1, "Sweaters": 2,
    "Jeans": 2, "Trousers": 3, "Shorts": 1, "Shoes": 3, "Watches": 1, "Bags": 1, "Accessories": 1,
}


def _combos(by: dict[Slot, list[Garment]], must: Garment | None = None, limit: int = 4000):
    tops, bottoms, shoes = by[Slot.TOP], by[Slot.BOTTOM], by[Slot.FOOTWEAR]
    outers = by[Slot.OUTERWEAR] + [None]
    if must is not None:
        if must.slot == Slot.TOP:
            tops = [must]
        elif must.slot == Slot.BOTTOM:
            bottoms = [must]
        elif must.slot == Slot.FOOTWEAR:
            shoes = [must]
        elif must.slot == Slot.OUTERWEAR:
            outers = [must]
    n = 0
    for t, b, s, o in itertools.product(tops, bottoms, shoes, outers):
        items = [x for x in (o, t, b, s) if x is not None]
        yield items
        n += 1
        if n >= limit:
            return


def analyse_gaps(wardrobe: list[Garment], ctx: RecommendationContext, threshold: float = 78.0,
                 max_candidates: int = 30, top_n: int = 5) -> dict:
    owned = [g for g in wardrobe if g.owned]
    by: dict[Slot, list[Garment]] = {s: [] for s in Slot}
    for g in owned:
        by[g.slot].append(g)
    aesthetic = ctx.dna.style.aesthetics[0] if ctx.dna.style.aesthetics else "modern_minimal"

    def ok(items) -> float | None:
        ev = evaluate(Outfit(items=items, target_aesthetic=aesthetic), ctx, aesthetic)
        return ev.overall if ev.overall >= threshold else None

    base = [s for s in (ok(c) for c in _combos(by)) if s is not None]

    # candidate filtering: palette & aesthetic affinity, not already owned (same sub+colour)
    have = {(g.subcategory, g.dominant_color.name) for g in owned}
    cands = []
    for c in catalog():
        if c.slot == Slot.ACCESSORY or (c.subcategory, c.dominant_color.name) in have:
            continue
        tier = next((p.tier for p in ctx.dna.color.palette if p.name == c.dominant_color.name), "medium")
        if tier == "low" and c.slot in (Slot.TOP, Slot.OUTERWEAR):
            continue
        aff = sum(1 for a in ([aesthetic] + ctx.dna.style.aesthetics) if a in spec(c.subcategory).aesthetics)
        cands.append((aff + (1 if tier == "high" else 0), c))
    cands.sort(key=lambda x: -x[0])
    results = []
    for _, c in cands[:max_candidates]:
        by_c = {s: list(v) for s, v in by.items()}
        by_c[c.slot].append(c)
        scores = [s for s in (ok(items) for items in _combos(by_c, must=c, limit=600)) if s is not None]
        if scores:
            results.append({
                "item": c.label(), "subcategory": c.subcategory, "color": c.dominant_color.name,
                "category": wardrobe_category(c.subcategory), "unlocks": len(scores),
                "mean_score_unlocked": round(sum(scores) / len(scores), 1),
            })
    results.sort(key=lambda r: (-r["unlocks"], -r["mean_score_unlocked"]))
    counts = Counter(wardrobe_category(g.subcategory) for g in owned)
    strength = {}
    for cat, ref in CAPSULE_REFERENCE.items():
        n = counts.get(cat, 0)
        strength[cat] = {"count": n, "reference": ref,
                         "status": "strong" if n >= ref else ("partial" if n > 0 else "missing")}
    return {
        "threshold": threshold,
        "current_high_compatibility_outfits": len(base),
        "category_strength": strength,
        "recommendations": results[:top_n],
        "method": "marginal coverage of outfits with Overall ≥ threshold",
    }
