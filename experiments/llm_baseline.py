"""
Experiment 000 — Baseline LLM recommendation.

Claude receives the candidate outfits as text plus only what a user would type
in a generic chatbot (age, gender, declared aesthetics) — no structured body or
colour profile, no scores — and returns a ranking. We compute the same NDCG@5
and pairwise agreement against the simulator's hidden utility as the other arms.

Requires ANTHROPIC_API_KEY (paid). Usage:
    python -m experiments.llm_baseline --users 10 --rounds 3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.llm.claude import ClaudeClient  # noqa: E402
from experiments import metrics as M  # noqa: E402
from experiments.simulator import make_user, random_outfits  # noqa: E402

SCHEMA = {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
          "required": ["ranking"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--candidates", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    client = ClaudeClient()
    if not client.available:
        sys.exit("ANTHROPIC_API_KEY not set — the LLM baseline cannot run.")
    ndcg, agree = [], []
    for i in range(a.users):
        u = make_user(i, a.seed)
        for r in range(a.rounds):
            cands = random_outfits(u, a.candidates, random.Random(a.seed * 7 + i * 31 + r))
            listing = "\n".join(f"{k}: " + ", ".join(g.label() for g in o.items) for k, o in enumerate(cands))
            out = client.structured(
                system="You are a menswear stylist. Rank outfits from best to worst for this person.",
                content=(f"Person: 24-year-old man who likes {', '.join(u.observed_dna.style.aesthetics)}.\n"
                         f"Outfits:\n{listing}\nReturn all indices ordered best→worst."),
                tool_name="ranking", schema=SCHEMA, max_tokens=400)
            order = [k for k in out["ranking"] if 0 <= k < len(cands)]
            pred = [0.0] * len(cands)
            for pos, k in enumerate(order):
                pred[k] = len(order) - pos
            true = [u.utility(o, noisy=False) for o in cands]
            ndcg.append(M.ndcg_at_k(pred, true, 5))
            agree.append(M.pairwise_agreement(pred, true))
    res = {"id": "exp_000_llm_baseline", "title": "Baseline LLM recommendation", "status": "done",
           "ndcg@5": dict(zip(("mean", "ci95"), map(lambda x: round(x, 4), M.mean_ci(ndcg)))),
           "pairwise_agreement": dict(zip(("mean", "ci95"), map(lambda x: round(x, 4), M.mean_ci(agree)))),
           "model": client.reasoning_model, "users": a.users, "rounds": a.rounds}
    (ROOT / "experiments" / "results" / "exp_000_llm_baseline.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
