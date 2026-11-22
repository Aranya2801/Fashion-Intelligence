"""
Explainable Outfit Score.

    Overall = Σ_d  w_d · S_d   /  Σ_d w_d          d ∈ {body, color, style,
                                                      occasion, weather,
                                                      preference, wardrobe}

Default weights follow the product specification (25/20/20/15/10/10) with the
wardrobe dimension added at weight 0 by default (wardrobe-first behaviour is
enforced by the generator instead, so that owning an item does not make a
weak outfit look strong). All weights are configurable per request.

`style_score` (aesthetic quality) and `comfort_score` (thermal practicality)
are reported separately so the UI can say "visually excellent, but not for
today's weather".

These numbers are a *decision-support framework*: transparent, monotone in
documented rules, but not an objective measure of taste.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ai.core.types import (
    DimensionScore,
    Evidence,
    HardConstraint,
    Outfit,
    OutfitEvaluation,
    PersonalFashionDNA,
    WeatherContext,
)
from ai.knowledge.aesthetics import AESTHETICS
from ai.personalization.preference_model import PreferenceModel, score_preference
from ai.ranking import scorers

DEFAULT_WEIGHTS = {
    "body": 0.25, "color": 0.20, "style": 0.20, "occasion": 0.15,
    "weather": 0.10, "preference": 0.10, "wardrobe": 0.0, "compat": 0.10,
}
STYLE_DIMS = ("body", "color", "style", "occasion", "preference", "compat")


@dataclass
class RankingConfig:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    learned: object | None = None            # ai.ranking.ltr.LearnedWeights (per-user, from feedback)
    use_body: bool = True
    use_color: bool = True
    use_preference: bool = True
    use_weather: bool = True

    def active_weights(self) -> dict[str, float]:
        w = dict(self.weights)
        if self.learned is not None:
            w.update(self.learned.weights())
        if not self.use_body:
            w["body"] = 0.0
        if not self.use_color:
            w["color"] = 0.0
        if not self.use_preference:
            w["preference"] = 0.0
        if not self.use_weather:
            w["weather"] = 0.0
        return w


@dataclass
class RecommendationContext:
    dna: PersonalFashionDNA
    preference_model: PreferenceModel | None = None
    occasion: str | None = None
    weather: WeatherContext | None = None
    season: str | None = None
    config: RankingConfig = field(default_factory=RankingConfig)
    calibrator: object | None = None         # ai.personalization.calibration.ProbitCalibrator
    rank_calibrated: bool = False            # rank on calibrated P(like) (ablation only, see exp_011)
    compat_model: object | None = None       # ai.compat.scorer.NeuralCompatibility


def violates(outfit: Outfit, constraints: list[HardConstraint]) -> list[str]:
    out = []
    for c in constraints:
        for g in outfit.items:
            if (c.kind == "item" and g.id == c.value) or \
               (c.kind == "subcategory" and g.subcategory == c.value) or \
               (c.kind == "color" and g.dominant_color.name == c.value) or \
               (c.kind == "fit" and g.fit.value == c.value) or \
               (c.kind == "pattern" and g.pattern.value == c.value):
                out.append(f"{g.label()} matches your 'never recommend' rule ({c.kind}: {c.value}).")
        if c.kind == "combination":
            ids = set(c.value.split("+"))
            if ids <= {g.id for g in outfit.items}:
                out.append("This exact combination is on your 'never recommend' list.")
    return out


def _first_name(dna: PersonalFashionDNA) -> str:
    return (dna.display_name or "you").split()[0].capitalize()


def evaluate(outfit: Outfit, ctx: RecommendationContext, aesthetic: str | None = None) -> OutfitEvaluation:
    dna = ctx.dna
    target = aesthetic or outfit.target_aesthetic or (dna.style.aesthetics[0] if dna.style.aesthetics else "modern_minimal")
    proto = AESTHETICS[target]
    dims: dict[str, DimensionScore] = {
        "body": scorers.score_body(outfit, dna.physical, _first_name(dna)),
        "color": scorers.score_color(outfit, dna.color, max_accents=proto.max_accents + 1),
        "style": scorers.score_style(outfit, proto),
        "occasion": scorers.score_occasion(outfit, ctx.occasion),
        "preference": score_preference(ctx.preference_model, outfit, ctx.calibrator, ctx.rank_calibrated),
        "wardrobe": scorers.score_wardrobe(outfit),
    }
    weather_dim, comfort = scorers.score_weather(outfit, ctx.weather, ctx.season)
    dims["weather"] = weather_dim
    if ctx.compat_model is not None and getattr(ctx.compat_model, "available", False):
        dims["compat"] = ctx.compat_model.score_dimension(outfit)

    w = ctx.config.active_weights()
    # Confidence-aware weighting: an unanalysed dimension (conf≈0.2) contributes less.
    eff = {d: w.get(d, 0) * (0.5 + 0.5 * dims[d].confidence) for d in dims}
    tot = sum(eff.values()) or 1.0
    overall = sum(eff[d] * dims[d].score for d in dims) / tot
    sw = {d: eff[d] for d in STYLE_DIMS if eff.get(d)}
    style_score = sum(sw[d] * dims[d].score for d in sw) / (sum(sw.values()) or 1.0)

    issues: list[Evidence] = []
    hard = violates(outfit, dna.constraints)
    for h in hard:
        issues.append(Evidence(dimension="constraint", rule="never_recommend", effect=-100, text=h))
    if hard:
        overall = min(overall, 15.0)

    all_ev = [e for d in dims.values() for e in d.evidence]
    if comfort:
        all_ev += [e for e in comfort.evidence if e not in all_ev]
    issues += sorted([e for e in all_ev if e.effect <= -3], key=lambda e: e.effect)
    explanation = _build_explanation(all_ev, w)

    verdict = _verdict(style_score, comfort.score if comfort else None, bool(hard))
    owned_fraction = sum(g.owned for g in outfit.items) / max(1, len(outfit.items))
    return OutfitEvaluation(
        outfit=outfit, overall=round(overall, 1), style_score=round(style_score, 1),
        comfort_score=round(comfort.score, 1) if comfort else None, dimensions=dims,
        weights={d: round(w.get(d, 0), 3) for d in dims}, verdict=verdict, explanation=explanation,
        issues=_dedupe_ev(issues)[:8], owned_fraction=round(owned_fraction, 3),
    )


# Personal (body/colour) evidence is the point of ARANYA, so it is surfaced first;
# wardrobe ownership is reported as a fact, not as a reason the look works.
_EXPLAIN_PRIORITY = {"body": 1.6, "color": 1.4, "comfort": 1.0, "weather": 0.8, "style": 1.0, "occasion": 0.9}


def _build_explanation(evidence: list[Evidence], weights: dict[str, float], k: int = 7) -> list[str]:
    pos = [e for e in evidence if e.effect >= 2.5 and e.dimension in _EXPLAIN_PRIORITY
           and e.rule not in ("fit_affinity", "neutral_share", "internal_contrast", "structure", "colour_families",
                              "formality_band")]
    pos.sort(key=lambda e: -e.effect * _EXPLAIN_PRIORITY[e.dimension])
    out, dims = [], set()
    for need in ("body", "color"):     # guarantee personal reasons when they exist
        e = next((x for x in pos if x.dimension == need), None)
        if e:
            out.append(e.text)
            dims.add(need)
    for e in pos:
        if e.text not in out:
            out.append(e.text)
    return [t[:1].upper() + t[1:] for t in out[:k]]


def _verdict(style: float, comfort: float | None, hard: bool) -> str:
    if hard:
        return "Excluded by your 'never recommend' rules."
    if comfort is not None and style >= 80 and comfort < 55:
        return "Visually excellent, but not recommended for today's weather."
    if style >= 85:
        return "Strong match for your profile."
    if style >= 72:
        return "Good match with minor trade-offs."
    if style >= 60:
        return "Workable, with clear weaknesses."
    return "Weak match for your profile."


def _dedupe(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _dedupe_ev(xs: list[Evidence]) -> list[Evidence]:
    seen, out = set(), []
    for e in xs:
        if e.text not in seen:
            seen.add(e.text)
            out.append(e)
    return out


def aesthetic_compatibility(ctx: RecommendationContext, wardrobe: list, top_n: int | None = None) -> list[dict]:
    """
    How suitable is each aesthetic for THIS user? For each aesthetic we build the
    best outfit the generator can find (wardrobe + catalogue) and combine its
    body/colour/style scores with the user's declared + learned affinity.
    """
    from ai.recommendation.generator import OutfitGenerator

    gen = OutfitGenerator(ctx)
    rows = []
    for key, proto in AESTHETICS.items():
        best = gen.best_for_aesthetic(wardrobe, key)
        if best is None:
            continue
        d = best.dimensions
        declared = 8.0 if key in ctx.dna.style.aesthetics else 0.0
        learned = 0.0
        if ctx.preference_model is not None:
            learned = 10 * ctx.preference_model._w(f"aes:{key}").mu
        score = 0.35 * d["body"].score + 0.3 * d["color"].score + 0.35 * d["style"].score + declared + learned
        rows.append({"aesthetic": key, "label": proto.label, "compatibility": round(min(100.0, score), 1),
                     "body": d["body"].score, "color": d["color"].score, "style": d["style"].score,
                     "declared": bool(declared), "learned_affinity": round(learned, 2)})
    rows.sort(key=lambda r: -r["compatibility"])
    return rows[:top_n] if top_n else rows
