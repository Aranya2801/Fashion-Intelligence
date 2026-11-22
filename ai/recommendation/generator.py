"""
Outfit generation: constrained beam search + role assignment with MMR diversity.

Search space
    One item per core slot (top, bottom, footwear), an optional outer layer and
    an optional accessory. Items come from the user's wardrobe (owned) and,
    unless `wardrobe_only`, from the canonical catalogue (not owned).

Wardrobe-first
    Every non-owned item costs `catalog_penalty` points during search, so a
    catalogue piece is only proposed when it improves the look by more than
    that margin over the best owned alternative.

Algorithm
    1. Unary pre-filter per slot (hard constraints, occasion bans, season, top-K
       by a cheap unary score) → keeps the search tractable.
    2. Beam search (width B) over slots, anchor slot fixed, partial outfits
       scored with the full explainable ranker (scorers tolerate missing slots).
    3. For each look role (best overall, minimal, smart casual, street,
       experimental) choose the candidate maximising
            role_score − λ · max_sim(candidate, already selected)
       (Maximal Marginal Relevance, Carbonell & Goldstein 1998).
    4. The experimental role maximises preference-model *uncertainty* (UCB
       exploration) subject to a quality floor.
"""
from __future__ import annotations

from dataclasses import dataclass

from ai.core.types import Garment, Outfit, OutfitEvaluation, Slot, WeatherContext
from ai.knowledge.aesthetics import AESTHETICS, ROLE_AESTHETICS
from ai.knowledge.catalog import catalog
from ai.knowledge.occasions import OCCASIONS
from ai.knowledge.taxonomy import spec
from ai.ranking.ranker import RecommendationContext, evaluate, violates

SLOT_ORDER = [Slot.OUTERWEAR, Slot.TOP, Slot.BOTTOM, Slot.FOOTWEAR, Slot.ACCESSORY]
OPTIONAL = {Slot.OUTERWEAR, Slot.ACCESSORY}
ROLE_LABELS = {
    "best_overall": "Best Overall", "minimal": "Aesthetic / Minimal", "smart_casual": "Smart Casual",
    "street": "Street / Trend", "experimental": "Experimental",
}


@dataclass
class GeneratorConfig:
    beam_width: int = 6
    per_slot_k: int = 14
    catalog_penalty: float = 4.0
    mmr_lambda: float = 18.0
    experimental_floor: float = 12.0   # max points below best overall
    include_accessory: bool = True
    exploration: str = "ucb"           # ucb | thompson — strategy for the Experimental look
    seed: int = 0


def outfit_similarity(a: Outfit, b: Outfit, anchor_id: str | None = None) -> float:
    ia = {g.id for g in a.items if g.id != anchor_id}
    ib = {g.id for g in b.items if g.id != anchor_id}
    ca = {(g.slot, g.dominant_color.name) for g in a.items if g.id != anchor_id}
    cb = {(g.slot, g.dominant_color.name) for g in b.items if g.id != anchor_id}
    sa = {(g.slot, g.subcategory) for g in a.items if g.id != anchor_id}
    sb = {(g.slot, g.subcategory) for g in b.items if g.id != anchor_id}

    def j(x, y):
        return len(x & y) / max(1, len(x | y))

    return 0.4 * j(ia, ib) + 0.3 * j(ca, cb) + 0.3 * j(sa, sb)


class OutfitGenerator:
    def __init__(self, ctx: RecommendationContext, config: GeneratorConfig | None = None):
        self.ctx = ctx
        self.cfg = config or GeneratorConfig()

    # ------------------------------------------------------------ pool
    def _unary_ok(self, g: Garment) -> bool:
        occ = OCCASIONS.get(self.ctx.occasion or "")
        if occ and g.subcategory in occ.disallowed_subcategories:
            return False
        if violates(Outfit(items=[g]), self.ctx.dna.constraints):
            return False
        style = self.ctx.dna.style
        if g.fit in style.avoid_fits or g.dominant_color.name in style.avoid_colors:
            return False  # explicit "I don't want X" (anchor items bypass the pool)
        if self.ctx.season and g.seasons and self.ctx.season not in g.seasons and not g.owned:
            return False
        if self.ctx.weather and not g.owned:
            t = self.ctx.weather.apparent_temperature_c
            if t > 28 and g.clo > 0.45:
                return False
            if t < 8 and g.subcategory in ("shorts", "tailored_shorts", "sandals", "tank_top", "linen_shirt"):
                return False
        return True

    def _unary_score(self, g: Garment, aesthetic: str) -> float:
        s = 0.0
        if aesthetic in spec(g.subcategory).aesthetics or aesthetic in g.aesthetics:
            s += 3.0
        ps = self.ctx.dna.color.palette_score(g.dominant_color.name)
        if ps is not None and g.slot in (Slot.TOP, Slot.OUTERWEAR):
            s += (ps - 60) / 10
        proto = AESTHETICS[aesthetic]
        s += 2.0 * proto.fit_affinity.get(g.fit, 0)
        if g.owned:
            s += 2.5
        if self.ctx.preference_model is not None:
            pm = self.ctx.preference_model
            s += 3 * (pm._w(f"sub:{g.subcategory}").mu + pm._w(f"col:{g.dominant_color.name}").mu)
        return s

    def pool(self, wardrobe: list[Garment], aesthetic: str, wardrobe_only: bool) -> dict[Slot, list[Garment]]:
        items = list(wardrobe) + ([] if wardrobe_only else list(catalog()))
        by: dict[Slot, list[Garment]] = {s: [] for s in SLOT_ORDER}
        for g in items:
            if self._unary_ok(g):
                by[g.slot].append(g)
        for s in by:
            by[s].sort(key=lambda g: -self._unary_score(g, aesthetic))
            by[s] = by[s][: self.cfg.per_slot_k]
        return by

    # ---------------------------------------------------------- scoring
    def _search_score(self, ev: OutfitEvaluation) -> float:
        n_cat = sum(1 for g in ev.outfit.items if not g.owned)
        return ev.overall - self.cfg.catalog_penalty * n_cat

    def _eval(self, items: list[Garment], aesthetic: str, anchor_id: str | None) -> OutfitEvaluation:
        o = Outfit(items=items, anchor_id=anchor_id, target_aesthetic=aesthetic)
        return evaluate(o, self.ctx, aesthetic)

    # ----------------------------------------------------------- search
    def search(self, wardrobe: list[Garment], aesthetic: str, anchor: Garment | None = None,
               wardrobe_only: bool = False, keep: int = 3, fixed: list[Garment] | None = None) -> list[OutfitEvaluation]:
        pool = self.pool(wardrobe, aesthetic, wardrobe_only)
        fixed = list(fixed or [])
        if anchor is not None:
            fixed = [anchor] + [f for f in fixed if f.slot != anchor.slot]
        fixed_slots = {f.slot for f in fixed}
        order = [s for s in SLOT_ORDER if s not in fixed_slots]
        if not self.cfg.include_accessory:
            order = [s for s in order if s != Slot.ACCESSORY]
        beams: list[tuple[float, list[Garment]]] = [(0.0, fixed)]
        anchor_id = anchor.id if anchor else None
        for slot in order:
            nxt: list[tuple[float, list[Garment]]] = []
            for _, items in beams:
                cands = pool.get(slot, [])
                opts: list[Garment | None] = list(cands)
                if slot in OPTIONAL:
                    opts.append(None)
                for c in opts:
                    if c is not None and any(c.id == i.id for i in items):
                        continue
                    new = items + ([c] if c else [])
                    if not new:
                        continue
                    ev = self._eval(new, aesthetic, anchor_id)
                    nxt.append((self._search_score(ev), new))
            if not nxt:
                continue
            nxt.sort(key=lambda x: -x[0])
            # dedupe by signature
            seen, beams = set(), []
            for sc, items in nxt:
                sig = tuple(sorted(i.id for i in items))
                if sig in seen:
                    continue
                seen.add(sig)
                beams.append((sc, items))
                if len(beams) >= self.cfg.beam_width:
                    break
        finals = []
        for _, items in beams:
            if not {Slot.TOP, Slot.BOTTOM, Slot.FOOTWEAR} <= {g.slot for g in items}:
                continue  # incomplete outfit (pool had no candidate for a core slot)
            finals.append(self._eval(items, aesthetic, anchor_id))
        finals.sort(key=lambda e: -self._search_score(e))
        return finals[:keep]

    def best_for_aesthetic(self, wardrobe: list[Garment], aesthetic: str) -> OutfitEvaluation | None:
        old = self.cfg.beam_width, self.cfg.per_slot_k
        self.cfg.beam_width, self.cfg.per_slot_k = 3, 8
        try:
            r = self.search(wardrobe, aesthetic, keep=1)
        finally:
            self.cfg.beam_width, self.cfg.per_slot_k = old
        return r[0] if r else None

    # ---------------------------------------------------------- looks
    def generate(self, anchor: Garment | None, wardrobe: list[Garment], *, wardrobe_only: bool = False,
                 roles: list[str] | None = None, aesthetics: list[str] | None = None) -> list[OutfitEvaluation]:
        roles = roles or list(ROLE_LABELS)
        dna = self.ctx.dna
        cand_aes = set(aesthetics or [])
        if not cand_aes:
            cand_aes = set(dna.style.aesthetics) | {a for r in ROLE_AESTHETICS.values() for a in r}
            if self.ctx.occasion in OCCASIONS:
                cand_aes |= set(OCCASIONS[self.ctx.occasion].preferred_aesthetics)
            cand_aes |= {"date_night", "edgy", "dark_academia"}
        pool: list[OutfitEvaluation] = []
        for a in sorted(cand_aes):
            pool += self.search(wardrobe, a, anchor=anchor, wardrobe_only=wardrobe_only, keep=3)
        if not pool:
            return []
        anchor_id = anchor.id if anchor else None
        selected: list[OutfitEvaluation] = []

        def mmr_pick(cands: list[OutfitEvaluation], key) -> OutfitEvaluation | None:
            best, best_v = None, -1e9
            for c in cands:
                if any(c.outfit.signature() == s.outfit.signature() for s in selected):
                    continue
                sim = max((outfit_similarity(c.outfit, s.outfit, anchor_id) for s in selected), default=0.0)
                v = key(c) - self.cfg.mmr_lambda * sim
                if v > best_v:
                    best, best_v = c, v
            return best

        best_overall = max(self._search_score(e) for e in pool)
        for role in roles:
            if role == "best_overall":
                pick = mmr_pick(pool, self._search_score)
            elif role == "experimental":
                pm = self.ctx.preference_model
                floor = best_overall - self.cfg.experimental_floor
                cands = [e for e in pool if self._search_score(e) >= floor]
                if pm is not None and self.cfg.exploration == "thompson":
                    import random as _r
                    rng = _r.Random(self.cfg.seed)
                    key = lambda e: self._search_score(e) * 0.3 + 60 * (pm.thompson(e.outfit, rng) - pm.predict(e.outfit)[0])
                elif pm is not None:
                    key = lambda e: self._search_score(e) * 0.3 + 25 * (pm.ucb(e.outfit, 1.5) - pm.predict(e.outfit)[0])
                else:
                    key = lambda e: self._search_score(e) * 0.3 + 20 * (1 - max(
                        (outfit_similarity(e.outfit, s.outfit, anchor_id) for s in selected), default=0))
                pick = mmr_pick(cands or pool, key)
            else:
                group = set(ROLE_AESTHETICS.get(role, []))
                cands = [e for e in pool if e.outfit.target_aesthetic in group] or pool
                pick = mmr_pick(cands, self._search_score)
            if pick is None:
                continue
            pick.outfit.role = role
            selected.append(pick)
        return selected

    # ---------------------------------------------------------- modify
    DIRECTIVES = {
        "more_minimal": {"aesthetic": "modern_minimal"},
        "more_premium": {"aesthetic": "quiet_luxury"},
        "more_classic": {"aesthetic": "modern_classic"},
        "more_street": {"aesthetic": "streetwear"},
        "more_structured": {"aesthetic": "modern_classic"},
        "more_relaxed": {"aesthetic": "korean_minimal"},
        "date": {"aesthetic": "date_night", "occasion": "date"},
        "office": {"aesthetic": "business_casual", "occasion": "office"},
        "hot_weather": {"weather": WeatherContext(temperature_c=34, apparent_temperature_c=37, relative_humidity=70)},
        "cold_weather": {"weather": WeatherContext(temperature_c=6, apparent_temperature_c=3, relative_humidity=60)},
        "rain": {"weather": WeatherContext(temperature_c=19, apparent_temperature_c=19, relative_humidity=90,
                                           precipitation_mm=2.0, precipitation_probability=90)},
    }

    def modify(self, outfit: Outfit, directive: str, wardrobe: list[Garment], wardrobe_only: bool = False,
               change_cost: float = 3.0) -> OutfitEvaluation:
        """Re-optimise an existing outfit under a directive, preferring minimal edits."""
        if directive not in self.DIRECTIVES:
            raise ValueError(f"Unknown directive '{directive}'. Options: {sorted(self.DIRECTIVES)}")
        d = self.DIRECTIVES[directive]
        ctx = RecommendationContext(
            dna=self.ctx.dna, preference_model=self.ctx.preference_model,
            occasion=d.get("occasion", self.ctx.occasion),
            weather=d.get("weather", self.ctx.weather), season=self.ctx.season, config=self.ctx.config,
        )
        gen = OutfitGenerator(ctx, self.cfg)
        aesthetic = d.get("aesthetic", outfit.target_aesthetic or "modern_minimal")
        anchor = next((g for g in outfit.items if g.id == outfit.anchor_id), None)
        cands = gen.search(wardrobe + [g for g in outfit.items if g.owned], aesthetic, anchor=anchor,
                           wardrobe_only=wardrobe_only, keep=6)
        orig = {g.id for g in outfit.items}
        cands.append(evaluate(Outfit(items=outfit.items, anchor_id=outfit.anchor_id, target_aesthetic=aesthetic), ctx, aesthetic))

        def key(e):
            changes = len({g.id for g in e.outfit.items} ^ orig) / 2
            return gen._search_score(e) - change_cost * changes

        return max(cands, key=key)
