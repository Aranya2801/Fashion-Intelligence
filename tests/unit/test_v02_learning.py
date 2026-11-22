"""v0.2: learning-to-rank, calibration, exploration, neural compatibility pipeline."""
import random

import pytest

from ai.core.types import Outfit
from ai.personalization.calibration import IsotonicCalibrator, ProbitCalibrator, ece
from ai.personalization.preference_model import PreferenceModel
from ai.ranking.ltr import LTR_DIMS, LearnedWeights
from ai.ranking.ranker import RankingConfig, RecommendationContext, evaluate
from tests.fixtures import make_dna, make_wardrobe


def test_ltr_learns_user_cares_about_colour():
    rng = random.Random(0)
    lw = LearnedWeights()
    w0 = lw.weights()
    for _ in range(400):  # hidden user: only colour matters
        a = {d: rng.uniform(40, 95) for d in LTR_DIMS}
        b = {d: rng.uniform(40, 95) for d in LTR_DIMS}
        better, worse = (a, b) if a["color"] > b["color"] else (b, a)
        lw.update_pair(better, worse)
    w = lw.weights()
    assert w["color"] / sum(w.values()) > 1.5 * w0["color"] / sum(w0.values())
    assert lw.relative_importance()["color"] > 1.5
    assert all(v > 0 for v in w.values())
    assert LearnedWeights.from_dict(lw.to_dict()).weights() == pytest.approx(w)


def test_ltr_plugs_into_ranker():
    wd = {g.id: g for g in make_wardrobe()}
    lw = LearnedWeights()
    lw.theta["body"] = -5.0  # user does not care about body balance
    ctx = RecommendationContext(dna=make_dna(), config=RankingConfig(learned=lw))
    ev = evaluate(Outfit(items=[wd["w0"], wd["w2"], wd["w8"], wd["w12"]]), ctx, "modern_minimal")
    assert ev.weights["body"] < 0.01


def test_probit_calibration_fixes_overconfidence():
    rng = random.Random(1)
    cal = ProbitCalibrator()
    zs, ys = [], []
    for _ in range(1500):  # true P = Φ(0.4 z): raw Φ(z) is over-confident
        z = rng.gauss(0, 1.5)
        y = int(rng.random() < ProbitCalibrator(a=0.4)(z))
        cal.observe(z, y)
        zs.append(z); ys.append(y)
    raw = [ProbitCalibrator()(z) for z in zs]
    cal.fit()
    assert cal.a == pytest.approx(0.4, abs=0.08)
    assert ece([cal(z) for z in zs], ys) < 0.5 * ece(raw, ys)


def test_isotonic_monotone():
    rng = random.Random(2)
    conf = [rng.random() for _ in range(500)]
    correct = [int(rng.random() < c ** 2) for c in conf]  # model is over-confident
    iso = IsotonicCalibrator().fit(conf, correct)
    xs = [i / 20 for i in range(21)]
    vals = [iso(x) for x in xs]
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))
    assert iso(0.5) < 0.45


def test_thompson_sampling_varies_with_uncertainty():
    wd = make_wardrobe()
    o = Outfit(items=wd[:4])
    pm = PreferenceModel()
    rng = random.Random(0)
    spread_before = max(pm.thompson(o, rng) for _ in range(50)) - min(pm.thompson(o, rng) for _ in range(50))
    for _ in range(30):
        pm.feedback(o, "love")
    spread_after = max(pm.thompson(o, rng) for _ in range(50)) - min(pm.thompson(o, rng) for _ in range(50))
    assert spread_after < spread_before


torch = pytest.importorskip("torch")


def test_compat_pipeline_learns_planted_rule(tmp_path):
    from ai.compat.data import write_fixture
    from ai.compat.scorer import NeuralCompatibility
    from ai.compat.train import train

    write_fixture(tmp_path, n_outfits=200)
    model, m = train(str(tmp_path), epochs=15, batch=64, dim=32, out=str(tmp_path / "compat.pt"), log=lambda *_: None)
    assert m["history"][-1]["loss"] < m["history"][0]["loss"]
    assert m["final"]["compat_auc"] > 0.7
    sc = NeuralCompatibility(tmp_path / "compat.pt")
    assert sc.available
    wd = make_wardrobe()
    d = sc.score_dimension(Outfit(items=wd[:4]))
    assert 0 <= d.score <= 100 and any(e.rule == "neural_weakest_pair" for e in d.evidence)


def test_compat_absent_is_unavailable(tmp_path):
    from ai.compat.scorer import NeuralCompatibility
    assert not NeuralCompatibility(tmp_path / "missing.pt").available
