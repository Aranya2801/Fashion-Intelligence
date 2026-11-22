"""
"WHY NOT?" — counterfactual evaluation of a user-proposed outfit.

1. Score the proposed outfit with the full explainable ranker.
2. Report the main issues (most negative evidence, grouped by dimension).
3. Search for the *minimal edit* that most improves it: greedy local search
   over single-slot substitutions (owned items first, then catalogue), up to
   `max_swaps` swaps, accepting a swap only if it gains ≥ `min_gain` points.
   This yields counterfactual explanations of the form
   "swap the orange T-shirt for a cream T-shirt → 64 → 91".
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ai.core.types import Evidence, Garment, Outfit, OutfitEvaluation
from ai.ranking.ranker import RecommendationContext, evaluate
from ai.recommendation.generator import OutfitGenerator


@dataclass
class Swap:
    slot: str
    removed: str
    added: str
    added_owned: bool
    gain: float


@dataclass
class WhyNotResult:
    original: OutfitEvaluation
    main_issues: list[Evidence]
    alternative: OutfitEvaluation | None
    swaps: list[Swap] = field(default_factory=list)


def why_not(outfit: Outfit, ctx: RecommendationContext, wardrobe: list[Garment], aesthetic: str | None = None,
            max_swaps: int = 2, min_gain: float = 2.0, wardrobe_only: bool = False) -> WhyNotResult:
    gen = OutfitGenerator(ctx)
    aesthetic = aesthetic or outfit.target_aesthetic or (ctx.dna.style.aesthetics[0] if ctx.dna.style.aesthetics else "modern_minimal")
    outfit = Outfit(items=outfit.items, anchor_id=outfit.anchor_id, target_aesthetic=aesthetic)
    base = evaluate(outfit, ctx, aesthetic)
    pool = gen.pool(wardrobe, aesthetic, wardrobe_only)
    current, cur_ev, swaps = list(outfit.items), base, []
    locked = {outfit.anchor_id} if outfit.anchor_id else set()
    for _ in range(max_swaps):
        best = None
        for i, g in enumerate(current):
            if g.id in locked:
                continue
            for c in pool.get(g.slot, []):
                if c.id == g.id or any(c.id == x.id for x in current):
                    continue
                trial = current[:i] + [c] + current[i + 1:]
                ev = evaluate(Outfit(items=trial, anchor_id=outfit.anchor_id, target_aesthetic=aesthetic), ctx, aesthetic)
                gain = gen._search_score(ev) - gen._search_score(cur_ev)
                if best is None or gain > best[0]:
                    best = (gain, i, c, ev)
        if best is None or best[0] < min_gain:
            break
        gain, i, c, ev = best
        swaps.append(Swap(slot=current[i].slot.value, removed=current[i].label(), added=c.label(),
                          added_owned=c.owned, gain=round(ev.overall - cur_ev.overall, 1)))
        locked.add(c.id)
        current[i] = c
        cur_ev = ev
    issues = [e for e in base.issues][:5]
    return WhyNotResult(original=base, main_issues=issues, alternative=cur_ev if swaps else None, swaps=swaps)
