"""
Ablation study: Experiments 001–006 (RESEARCH.md §5).

    python -m experiments.run_experiments --users 30 --rounds 10 --seed 7

Every arm sees the same synthetic users, the same candidate sets and the same
random seeds (paired design). Results are written to experiments/results/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.core.types import ColorProfile, Outfit, PersonalFashionDNA, PhysicalProfile, Slot, StyleProfile  # noqa: E402
from ai.llm.claude import ClaudeClient  # noqa: E402
from ai.personalization.calibration import ProbitCalibrator  # noqa: E402
from ai.personalization.calibration import ece as calib_ece  # noqa: E402
from ai.personalization.preference_model import PreferenceModel, _Phi  # noqa: E402
from ai.ranking.ltr import LearnedWeights  # noqa: E402
from ai.ranking.ranker import RankingConfig, RecommendationContext, evaluate  # noqa: E402
from ai.recommendation.generator import GeneratorConfig, OutfitGenerator, outfit_similarity  # noqa: E402
from experiments import metrics as M  # noqa: E402
from experiments.simulator import SyntheticUser, make_user, random_outfits  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
CONFIGS = ROOT / "experiments" / "configs"


@dataclass
class Arm:
    id: str
    title: str
    use_color: bool
    use_body: bool
    declared: bool
    prior: bool
    feedback: bool
    catalog_penalty: float
    requires_llm: bool = False
    ltr: bool = False
    calibrate: bool = False
    calibrate_rank: bool = False
    explore: str = "greedy"          # greedy | ucb | thompson (which 5 looks are shown for feedback)


def load_arms() -> list[Arm]:
    arms = []
    for p in sorted(CONFIGS.glob("exp_*.json")):
        d = json.loads(p.read_text())
        arms.append(Arm(**d))
    return arms


def system_dna(u: SyntheticUser, arm: Arm) -> PersonalFashionDNA:
    o = u.observed_dna
    return PersonalFashionDNA(
        user_id=o.user_id, display_name=o.display_name,
        physical=o.physical if arm.use_body else PhysicalProfile(),
        color=o.color if arm.use_color else ColorProfile(),
        style=StyleProfile(aesthetics=o.style.aesthetics if arm.declared else []),
        context=o.context,
    )


def system_score(o: Outfit, ctx: RecommendationContext, aesthetics: list[str]) -> tuple[float, str]:
    best, best_a = -1.0, aesthetics[0]
    for a in aesthetics:
        ev = evaluate(o, ctx, a)
        if ev.overall > best:
            best, best_a, best_dims = ev.overall, a, {k: v.score for k, v in ev.dimensions.items()}
    system_score.last_dims = best_dims
    return best, best_a


def perturbed(dna: PersonalFashionDNA, rng: np.random.Generator) -> PersonalFashionDNA:
    d = dna.model_copy(deep=True)
    if d.color.skin_lab.is_known:
        from ai.vision.personal_color import score_palette

        skin = np.array(d.color.skin_lab.value) + rng.normal(0, 1.5, 3)
        d.color.skin_lab.value = tuple(map(float, skin))
        hair = np.array(d.color.hair_lab.value) if d.color.hair_lab.is_known else None
        d.color.palette = score_palette(skin, d.color.undertone.value, d.color.contrast_level.value, hair)
    return d


def run_user(args) -> dict:
    i, seed, rounds, n_cand, arms, alpha = args
    u = make_user(i, seed, alpha_range=alpha)
    calib_rng = random.Random(seed + i)
    calib = [u.utility(o, noisy=False) for o in random_outfits(u, 200, calib_rng)]
    q = {k: float(np.percentile(calib, p)) for k, p in (("love", 85), ("like", 60), ("dislike", 40))}
    round_sets = [random_outfits(u, n_cand, random.Random(seed * 7 + i * 31 + r)) for r in range(rounds)]
    out = {"user": u.uid, "alpha": u.alpha, "arms": {}}
    for arm in arms:
        if arm.requires_llm:
            continue
        dna = system_dna(u, arm)
        pm = PreferenceModel.from_style_profile(dna.style) if arm.prior else (PreferenceModel() if arm.feedback else None)
        weights = dict(RankingConfig().weights)
        if pm is None:
            weights["preference"] = 0.0
        learned = LearnedWeights() if arm.ltr else None
        cal = ProbitCalibrator() if arm.calibrate else None
        ctx = RecommendationContext(dna=dna, preference_model=pm, config=RankingConfig(weights=weights, learned=learned),
                                    calibrator=cal, rank_calibrated=arm.calibrate_rank)
        aes = dna.style.aesthetics or ["modern_minimal"]
        per_round, agree, calib_p, calib_y = [], [], [], []
        raw_p, shown_util = [], []
        xrng = random.Random(seed * 17 + i)
        u.rng.seed(seed * 13 + i)  # same feedback noise across arms
        # fresh copies per arm: scoring annotates outfits (target_aesthetic), which must not leak across arms
        arm_sets = [[o.model_copy(deep=True) for o in rs] for rs in round_sets]
        for r, cands in enumerate(arm_sets):
            scored, dims_list = [], []
            for o in cands:
                scored.append(system_score(o, ctx, aes))
                dims_list.append(system_score.last_dims)
            for o, (_, a) in zip(cands, scored):
                o.target_aesthetic = a
            pred = [s for s, _ in scored]
            true = [u.utility(o, noisy=False) for o in cands]
            per_round.append(M.ndcg_at_k(pred, true, 5))
            agree.append(M.pairwise_agreement(pred, true))
            if arm.feedback and pm is not None:
                w_pref = ctx.config.active_weights().get("preference", 0.1)
                sel = list(pred)
                if arm.explore == "thompson":
                    sel = [x + 100 * w_pref * (pm.thompson(o, xrng) - pm.predict(o)[0]) for x, o in zip(pred, cands)]
                elif arm.explore == "ucb":
                    sel = [x + 100 * w_pref * (_Phi(pm.ucb(o, 1.0) / pm.predict(o)[1]) - pm.predict(o)[0])
                           for x, o in zip(pred, cands)]
                top = np.argsort(-np.asarray(sel))[:5]
                shown = []
                for j in top:
                    o = cands[j]
                    p_raw, _ = pm.predict(o)
                    z = pm.latent(o)
                    ut = u.utility(o)
                    y = int(ut > q["like"])
                    raw_p.append(p_raw)
                    calib_p.append(cal(z) if cal is not None else p_raw)
                    calib_y.append(y)
                    if cal is not None:
                        cal.observe(z, y)
                    shown_util.append(float(np.mean([c <= u.utility(o, noisy=False) for c in calib])))
                    kind = "love" if ut > q["love"] else ("like" if ut > q["like"] else ("dislike" if ut < q["dislike"] else None))
                    shown.append((dims_list[j], kind))
                    if kind:
                        pm.feedback(o, kind)
                if learned is not None:
                    learned.update_from_feedback(shown)
                if cal is not None:
                    cal.fit()
        # consistency under small profile perturbation (last round's candidates)
        cands = arm_sets[-1]
        base = [system_score(o, ctx, aes)[0] for o in cands]
        pctx = RecommendationContext(dna=perturbed(dna, np.random.default_rng(i)), preference_model=pm, config=ctx.config)
        pert = [system_score(o, pctx, aes)[0] for o in cands]
        consistency = M.kendall_tau(base, pert)

        # generation: diversity, wardrobe utilisation, quality percentile
        gen = OutfitGenerator(ctx, GeneratorConfig(beam_width=4, per_slot_k=9, catalog_penalty=arm.catalog_penalty))
        anchors = [g for g in u.wardrobe if g.slot in (Slot.OUTERWEAR, Slot.TOP)]
        grng = random.Random(seed + 99 * i)
        ild, owned, quality, used = [], [], [], set()
        for anchor in grng.sample(anchors, 2):
            looks = gen.generate(anchor, u.wardrobe, aesthetics=list(dict.fromkeys(aes + ["smart_casual", "streetwear", "quiet_luxury", "edgy"])))
            if not looks:
                continue
            S = np.array([[outfit_similarity(a.outfit, b.outfit, anchor.id) for b in looks] for a in looks])
            ild.append(M.intra_list_diversity(S))
            owned.append(float(np.mean([l.owned_fraction for l in looks])))
            best_true = u.utility(looks[0].outfit, noisy=False)
            quality.append(float(np.mean([c <= best_true for c in calib])))
            used |= {g.id for l in looks for g in l.outfit.items if g.owned}
        out["arms"][arm.id] = {
            "ndcg_by_round": per_round, "ndcg@5": float(np.mean(per_round)), "pairwise_agreement": float(np.mean(agree)),
            "ndcg@5_last3": float(np.mean(per_round[-3:])), "consistency_tau": consistency,
            "ild": float(np.mean(ild)) if ild else math.nan, "owned_fraction": float(np.mean(owned)) if owned else math.nan,
            "wardrobe_utilisation": len(used) / len(u.wardrobe),
            "top_look_percentile": float(np.mean(quality)) if quality else math.nan,
            "calibration": {"p": calib_p, "y": calib_y},
            "ece_raw": calib_ece(raw_p, calib_y) if raw_p else math.nan,
            "ece_cal": calib_ece(calib_p, calib_y) if calib_p else math.nan,
            "shown_utility_pct": float(np.mean(shown_util)) if shown_util else math.nan,
            "learned_importance": learned.relative_importance() if learned else None,
        }
    return out


def aggregate(users: list[dict], arms: list[Arm], meta: dict) -> dict:
    summary = {"meta": meta, "arms": {}}
    aggregate._prev = None
    base_id = next(a.id for a in arms if not a.requires_llm)
    for arm in arms:
        if arm.requires_llm:
            summary["arms"][arm.id] = {"title": arm.title, "status": "skipped",
                                       "reason": "requires ANTHROPIC_API_KEY; see experiments/llm_baseline.py"}
            continue
        rows = [u["arms"][arm.id] for u in users]
        agg = {"title": arm.title, "status": "done", "n_users": len(rows)}
        for k in ("ndcg@5", "ndcg@5_last3", "pairwise_agreement", "consistency_tau", "ild", "owned_fraction",
                  "wardrobe_utilisation", "top_look_percentile", "ece_raw", "ece_cal", "shown_utility_pct"):
            vals = [r[k] for r in rows if not (isinstance(r[k], float) and math.isnan(r[k]))]
            if not vals:
                continue
            m, ci = M.mean_ci(vals)
            agg[k] = {"mean": round(m, 4), "ci95": round(ci, 4)}
        curve = np.mean([r["ndcg_by_round"] for r in rows], axis=0)
        agg["ndcg_curve"] = [round(float(x), 4) for x in curve]
        p = [x for r in rows for x in r["calibration"]["p"]]
        y = [x for r in rows for x in r["calibration"]["y"]]
        if p:
            ece, table = M.expected_calibration_error(p, y)
            agg["ece"] = round(ece, 4)
            agg["reliability"] = table
        imps = [r["learned_importance"] for r in rows if r.get("learned_importance")]
        if imps:
            agg["learned_importance_mean"] = {d: round(float(np.mean([x[d] for x in imps])), 3) for d in imps[0]}
            agg["learned_importance_sd"] = {d: round(float(np.std([x[d] for x in imps])), 3) for d in imps[0]}
        agg["per_user_ndcg"] = [round(r["ndcg@5"], 5) for r in rows]
        prev = getattr(aggregate, "_prev", None)
        if prev is not None:
            agg["p_vs_previous_ndcg"] = round(M.paired_bootstrap_p([u["arms"][prev]["ndcg@5"] for u in users],
                                                                  [r["ndcg@5"] for r in rows]), 4)
            agg["previous_arm"] = prev
        aggregate._prev = arm.id
        if arm.id != base_id:
            agg["p_vs_baseline_ndcg"] = round(M.paired_bootstrap_p([u["arms"][base_id]["ndcg@5"] for u in users],
                                                                  [r["ndcg@5"] for r in rows]), 4)
        summary["arms"][arm.id] = agg
    return summary


def plot(summary: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    done = {k: v for k, v in summary["arms"].items() if v["status"] == "done"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    cmap = plt.get_cmap("tab20")
    ids = list(done)
    ax[0].bar(range(len(ids)), [done[k]["ndcg@5"]["mean"] for k in ids],
              yerr=[done[k]["ndcg@5"]["ci95"] for k in ids], color="#2b2b2b", capsize=3)
    ax[0].set_xticks(range(len(ids)), [k.replace("exp_", "") for k in ids], rotation=30, ha="right", fontsize=8)
    ax[0].set_ylabel("NDCG@5 (mean ± 95% CI)")
    ax[0].set_ylim(0.3, 0.9)
    ax[0].set_title("Recommendation relevance by arm")
    for k in ids:
        idx = ids.index(k)
        ax[1].plot(range(1, len(done[k]["ndcg_curve"]) + 1), done[k]["ndcg_curve"], label=k.replace("exp_", ""),
                   ls="--" if k in ("exp_004_wardrobe", "exp_008_calibrated") else "-", color=cmap(idx % 20),
                   lw=2.2 if k in ("exp_006_feedback", "exp_007_ltr") else 1.2)
    ax[1].set_xlabel("feedback round")
    ax[1].set_ylabel("NDCG@5")
    ax[1].set_title("Learning curve")
    ax[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=160)
    rel = next((v for v in done.values() if v.get("reliability")), None)
    if rel:
        fig, a = plt.subplots(figsize=(4.2, 4))
        xs = [r["mean_pred"] for r in rel["reliability"]]
        ys = [r["frac_pos"] for r in rel["reliability"]]
        a.plot([0, 1], [0, 1], ls="--", color="#999")
        a.plot(xs, ys, marker="o", color="#2b2b2b")
        a.set_xlabel("predicted P(like)")
        a.set_ylabel("observed like rate")
        a.set_title(f"Reliability (ECE={rel['ece']:.3f})")
        a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "calibration.png", dpi=160)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--candidates", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--alpha", type=float, nargs=2, default=(0.2, 0.7),
                    help="range of rule-agreement α for synthetic users; '0 0' = users who ignore stylist rules")
    ap.add_argument("--tag", default="", help="results sub-directory, e.g. robustness_alpha0")
    a = ap.parse_args()
    arms = load_arms()
    if any(x.requires_llm for x in arms) and ClaudeClient().available:
        print("LLM baseline configured — run experiments/llm_baseline.py separately (paid API calls).")
    t = time.time()
    jobs = [(i, a.seed, a.rounds, a.candidates, arms, tuple(a.alpha)) for i in range(a.users)]
    with Pool(a.workers) as pool:
        users = pool.map(run_user, jobs)
    meta = {"users": a.users, "rounds": a.rounds, "candidates_per_round": a.candidates, "seed": a.seed,
            "runtime_s": round(time.time() - t, 1), "alpha_range": list(a.alpha),
            "simulator": "experiments/simulator.py (see docstring caveats)"}
    summary = aggregate(users, arms, meta)
    out = RESULTS / a.tag if a.tag else RESULTS
    out.mkdir(parents=True, exist_ok=True)
    for arm_id, res in summary["arms"].items():
        (out / f"{arm_id}.json").write_text(json.dumps({"id": arm_id, **{k: v for k, v in res.items()
                                                                              if k != "reliability"}}, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(summary, out)
    print(json.dumps({k: {m: v.get(m) for m in ("ndcg@5", "pairwise_agreement", "ild", "wardrobe_utilisation",
                                               "top_look_percentile", "ece", "p_vs_baseline_ndcg")}
                      for k, v in summary["arms"].items()}, indent=1))


if __name__ == "__main__":
    main()
