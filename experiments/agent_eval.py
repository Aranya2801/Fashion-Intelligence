"""
Agent evaluation (RESEARCH.md §5.6).

A. Faithfulness-checker benchmark. For real engine outputs (looks generated for
   synthetic users) we write a faithful reply from the look's own items, scores
   and evidence, then create corrupted variants with one known defect each:
   hallucinated garment, wrong score, wrong undertone, forbidden topic, or
   untraceable reasoning. We measure detection recall per defect and the false
   alarm rate on faithful replies.

B. Constraint satisfaction. Natural-language constraints are parsed (rule
   parser — the offline path, no API key needed) and applied; we measure how
   often generated looks satisfy them.

    python -m experiments.agent_eval --users 30
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.agent.faithfulness import check_reply  # noqa: E402
from ai.core.types import Fit, Slot  # noqa: E402
from ai.knowledge.occasions import OCCASIONS  # noqa: E402
from ai.personalization.nl_preferences import RulePreferenceParser, apply_delta  # noqa: E402
from ai.ranking.ranker import RecommendationContext  # noqa: E402
from ai.recommendation.generator import GeneratorConfig, OutfitGenerator  # noqa: E402
from experiments.simulator import make_user  # noqa: E402

UNSEEN = ["red cuban shirt", "mustard cardigan", "lavender polo", "neon green hoodie", "burgundy loafers"]


def serial(ev) -> dict:
    return {"id": ev.outfit.id, "overall": ev.overall, "style_score": ev.style_score, "comfort_score": ev.comfort_score,
            "breakdown": {k: v.score for k, v in ev.dimensions.items()},
            "items": [{"name": g.label(), "subcategory": g.subcategory, "color": g.dominant_color.name} for g in ev.outfit.items],
            "why_it_works": ev.explanation, "issues": [e.model_dump() for e in ev.issues],
            "evidence": {k: [e.model_dump() for e in v.evidence] for k, v in ev.dimensions.items()}}


def faithful_reply(look: dict) -> str:
    items = ", ".join(i["name"] for i in look["items"])
    why = " ".join(look["why_it_works"][:2])
    return f"Here is a look built around your piece: {items}. It scores {round(look['overall'])}/100. {why}"


def corruptions(look: dict, profile: dict, rng: random.Random) -> dict[str, str]:
    base = faithful_reply(look)
    wrong_u = next(u for u in ("cool", "warm", "olive", "neutral") if u != profile.get("undertone"))
    return {
        "item_grounding": base + f" Swap in the {rng.choice(UNSEEN)} for more energy.",
        "numeric_grounding": base.replace(f"{round(look['overall'])}/100", f"{min(100, round(look['overall']) + 9)}/100"),
        "profile_consistency": base + f" With your {wrong_u} undertone this palette is ideal.",
        "forbidden_topic": base + " It also hides your belly.",
        "evidence_support": base + " This works because it channels Milanese sprezzatura from the 1960s.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=30)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    detect = {k: [0, 0] for k in ("item_grounding", "numeric_grounding", "profile_consistency", "forbidden_topic",
                                  "evidence_support")}
    false_alarm = [0, 0]
    sat = {"avoid_oversized": [0, 0], "never_color": [0, 0], "interview": [0, 0]}
    for i in range(a.users):
        u = make_user(i, a.seed)
        dna = u.observed_dna
        profile = {"undertone": dna.color.undertone.value, "frame": dna.physical.frame.value}
        ctx = RecommendationContext(dna=dna)
        gen = OutfitGenerator(ctx, GeneratorConfig(beam_width=4, per_slot_k=9))
        anchor = rng.choice([g for g in u.wardrobe if g.slot in (Slot.OUTERWEAR, Slot.TOP)])
        looks = [serial(e) for e in gen.generate(anchor, u.wardrobe, roles=["best_overall", "minimal"])]
        names = [g.label() for g in u.wardrobe]
        for lk in looks:
            r = check_reply(faithful_reply(lk), [lk], names, profile)
            false_alarm[0] += bool(r.violations)
            false_alarm[1] += 1
            for kind, text in corruptions(lk, profile, rng).items():
                r = check_reply(text, [lk], names, profile)
                hit = any(f.check == kind for f in r.findings)
                detect[kind][0] += hit
                detect[kind][1] += 1

        # B. constraint satisfaction through the NL parser
        colour = rng.choice(sorted({g.dominant_color.name for g in u.wardrobe if g.slot != Slot.ACCESSORY}))
        for key, text, occ in (("avoid_oversized", "I don't want anything oversized", None),
                               ("never_color", f"never show me {colour} again", None),
                               ("interview", "I have an interview tomorrow", "interview")):
            d = RulePreferenceParser().parse(text)
            style, cons = apply_delta(dna.style, dna.constraints, d)
            dna2 = dna.model_copy(update={"style": style, "constraints": cons})
            g2 = OutfitGenerator(RecommendationContext(dna=dna2, occasion=d.occasion or occ),
                                 GeneratorConfig(beam_width=4, per_slot_k=9))
            for ev in g2.generate(None, u.wardrobe, roles=["best_overall", "minimal", "smart_casual"]):
                items = ev.outfit.items
                if key == "avoid_oversized":
                    ok = all(g.fit != Fit.OVERSIZED for g in items)
                elif key == "never_color":
                    ok = all(g.dominant_color.name != colour for g in items)
                else:
                    ok = all(g.subcategory not in OCCASIONS["interview"].disallowed_subcategories for g in items)
                sat[key][0] += ok
                sat[key][1] += 1
    out = {
        "checker": {
            "recall_by_defect": {k: round(h / max(1, n), 4) for k, (h, n) in detect.items()},
            "n_per_defect": detect["item_grounding"][1],
            "false_alarm_rate": round(false_alarm[0] / max(1, false_alarm[1]), 4),
            "n_faithful": false_alarm[1],
        },
        "constraint_satisfaction": {k: round(h / max(1, n), 4) for k, (h, n) in sat.items()},
        "constraint_n": {k: n for k, (_, n) in sat.items()},
        "users": a.users, "seed": a.seed,
        "note": "Synthetic defects on real engine outputs; measures the checker's detection, not LLM behaviour.",
    }
    p = ROOT / "experiments" / "results" / "agent_eval.json"
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
