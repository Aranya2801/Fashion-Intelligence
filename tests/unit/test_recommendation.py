import pytest

from ai.context.comfort import comfort_score, ensemble_clo, required_clo
from ai.core.types import Fit, HardConstraint, Outfit, WeatherContext
from ai.knowledge.catalog import make_garment
from ai.personalization.nl_preferences import RulePreferenceParser, apply_delta
from ai.personalization.preference_model import PreferenceModel
from ai.ranking.ranker import RecommendationContext, evaluate
from ai.recommendation.gap_analysis import analyse_gaps
from ai.recommendation.generator import OutfitGenerator, outfit_similarity
from ai.recommendation.why_not import why_not
from tests.fixtures import make_dna, make_wardrobe


def ctx(**kw):
    return RecommendationContext(dna=make_dna(), preference_model=PreferenceModel(), season="winter", **kw)


def W(gid, wardrobe):
    return next(g for g in wardrobe if g.id == gid)


def test_scores_are_deterministic_and_bounded():
    wd = make_wardrobe()
    o = Outfit(items=[W("w0", wd), W("w2", wd), W("w8", wd), W("w12", wd)])
    a, b = evaluate(o, ctx(), "modern_minimal"), evaluate(o, ctx(), "modern_minimal")
    assert a.overall == b.overall
    for d in a.dimensions.values():
        assert 0 <= d.score <= 100
    assert a.explanation and all(isinstance(x, str) for x in a.explanation)


def test_why_not_orange_example_improves():
    wd = make_wardrobe()
    proposed = Outfit(items=[W("w0", wd), W("w16", wd), W("w17", wd), W("w12", wd)])  # black jacket, orange tee, light jeans
    r = why_not(proposed, ctx(), wd, aesthetic="modern_minimal")
    assert r.alternative is not None
    assert r.alternative.overall > r.original.overall + 5
    assert any("orange" in s.removed for s in r.swaps) or any("light wash" in s.removed for s in r.swaps)
    assert r.main_issues


def test_generator_looks_are_diverse_and_keep_anchor():
    wd = make_wardrobe()
    anchor = W("w0", wd)
    looks = OutfitGenerator(ctx()).generate(anchor, wd)
    assert len(looks) >= 4
    assert all(any(g.id == anchor.id for g in l.outfit.items) for l in looks)
    sigs = {l.outfit.signature() for l in looks}
    assert len(sigs) == len(looks)
    sims = [outfit_similarity(a.outfit, b.outfit, anchor.id) for i, a in enumerate(looks) for b in looks[i + 1:]]
    assert max(sims) < 0.95
    roles = [l.outfit.role for l in looks]
    assert roles[0] == "best_overall"


def test_wardrobe_only_uses_owned_items():
    wd = make_wardrobe()
    looks = OutfitGenerator(ctx()).generate(W("w0", wd), wd, wardrobe_only=True)
    assert looks and all(g.owned for l in looks for g in l.outfit.items)


def test_never_recommend_is_hard_filter():
    wd = make_wardrobe()
    c = ctx()
    c.dna.constraints = [HardConstraint(kind="subcategory", value="white_sneakers")]
    looks = OutfitGenerator(c).generate(W("w0", wd), wd)
    assert all(g.subcategory != "white_sneakers" for l in looks for g in l.outfit.items)


def test_avoid_oversized():
    wd = make_wardrobe() + [make_garment("hoodie", "black", owned=True, gid="hz", fit=Fit.OVERSIZED)]
    c = ctx()
    c.dna.style.avoid_fits = [Fit.OVERSIZED]
    looks = OutfitGenerator(c).generate(W("w8", wd), wd)
    assert all(g.fit != Fit.OVERSIZED for l in looks for g in l.outfit.items)


def test_preference_model_learns_and_stays_separate():
    wd = make_wardrobe()
    c = ctx()
    phys_before = c.dna.physical.model_dump()
    liked = Outfit(items=[W("w0", wd), W("w5", wd), W("w11", wd), W("w13", wd)])
    disliked = Outfit(items=[W("w4", wd), W("w9", wd), W("w12", wd)])
    p0 = c.preference_model.predict(liked)[0]
    for _ in range(4):
        c.preference_model.feedback(liked, "love")
        c.preference_model.feedback(disliked, "dislike")
    assert c.preference_model.predict(liked)[0] > p0 + 0.2
    assert c.preference_model.predict(disliked)[0] < 0.4
    assert c.dna.physical.model_dump() == phys_before
    d = PreferenceModel.from_dict(c.preference_model.to_dict())
    assert d.predict(liked) == pytest.approx(c.preference_model.predict(liked))


def test_comfort_separate_from_style():
    wd = make_wardrobe()
    heavy = Outfit(items=[W("w0", wd), W("w5", wd), W("w11", wd), W("w13", wd)])
    hot = WeatherContext(temperature_c=34, apparent_temperature_c=38, relative_humidity=75)
    cs = comfort_score(heavy, hot)
    assert cs.score < 40
    assert ensemble_clo(heavy) > required_clo(38)
    ev = evaluate(heavy, ctx(weather=hot), "modern_minimal")
    assert ev.comfort_score is not None and ev.comfort_score < ev.style_score


def test_occasion_disallowed():
    wd = make_wardrobe()
    o = Outfit(items=[W("w4", wd), W("w17", wd), W("w12", wd)])
    s = evaluate(o, ctx(occasion="interview"), "business_casual").dimensions["occasion"].score
    assert s < 40


def test_gap_analysis_runs():
    wd = make_wardrobe()
    r = analyse_gaps(wd, ctx(), threshold=70, max_candidates=8)
    assert "category_strength" in r and r["recommendations"]
    assert r["recommendations"][0]["unlocks"] >= r["recommendations"][-1]["unlocks"]


def test_nl_parser():
    d = RulePreferenceParser().parse("I don't want anything oversized")
    assert d.avoid_fits == ["oversized"]
    d2 = RulePreferenceParser().parse("never show me orange, make it more minimal")
    assert "orange" in d2.avoid_colors and any(c.value == "orange" for c in d2.constraints)
    assert d2.directive == "more_minimal"
    s, cons = apply_delta(make_dna().style, [], d2)
    assert "orange" in s.avoid_colors and cons


def test_modify_directive():
    wd = make_wardrobe()
    gen = OutfitGenerator(ctx())
    base = gen.generate(W("w0", wd), wd, roles=["street"])[0]
    out = gen.modify(base.outfit, "date", wd)
    assert any(g.id == "w0" for g in out.outfit.items)
