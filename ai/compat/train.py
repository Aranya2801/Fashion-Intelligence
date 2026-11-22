"""
Train / evaluate the type-aware compatibility model on Polyvore Outfits.

    python -m ai.compat.train --data /path/to/polyvore_outfits --split nondisjoint \
        --epochs 10 --out models/compat.pt

Reports the two standard Polyvore metrics on the validation split:
* Compatibility AUC  — ROC-AUC of C(outfit) on compatible vs. corrupted outfits
* FITB accuracy      — choose the correct item among 4 candidates
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from ai.compat.data import PolyvoreOutfits
from ai.compat.model import TypeAwareCompat


def _batch(ds: PolyvoreOutfits, ids: list[str]):
    it = [ds.items[i] for i in ids]
    return (torch.from_numpy(np.stack([x.text for x in it])),
            torch.from_numpy(np.stack([x.col for x in it])),
            torch.tensor([x.typ for x in it]))


@torch.no_grad()
def outfit_compat(model: TypeAwareCompat, ds: PolyvoreOutfits, ids: list[str]) -> float:
    t, c, y = _batch(ds, ids)
    return float(model.outfit_score(model.embed(t, c, y), y))


def roc_auc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


@torch.no_grad()
def evaluate(model: TypeAwareCompat, ds: PolyvoreOutfits, part: str = "valid") -> dict:
    model.eval()
    out = {}
    root = ds.root / ds.split
    if (root / f"compatibility_{part}.txt").exists():
        s, l = [], []
        for label, ids in ds.compatibility_questions(part):
            s.append(outfit_compat(model, ds, ids))
            l.append(label)
        out["compat_auc"] = round(roc_auc(s, l), 4)
        out["compat_n"] = len(l)
    if (root / f"fill_in_blank_{part}.json").exists():
        correct = n = 0
        for ctx, answers in ds.fitb_questions(part):
            t, c, y = _batch(ds, ctx)
            ec = model.embed(t, c, y)
            best, best_k = None, -1
            for k, a in enumerate(answers):
                ta, ca, ya = _batch(ds, [a])
                ea = model.embed(ta, ca, ya)
                d = model.pair_distance(ec, ea.expand_as(ec), y, ya.expand_as(y)).mean()
                if best is None or d < best:
                    best, best_k = d, k
            correct += best_k == 0
            n += 1
        out["fitb_acc"] = round(correct / max(1, n), 4)
        out["fitb_n"] = n
    model.train()
    return out


def fit_outfit_head(model: TypeAwareCompat, ds: PolyvoreOutfits, part: str = "valid", steps: int = 200) -> None:
    """Fit (a, b) so C(outfit) is a calibrated probability of compatibility."""
    data = list(ds.compatibility_questions(part)) if (ds.root / ds.split / f"compatibility_{part}.txt").exists() else []
    if not data:
        return
    with torch.no_grad():
        feats = []
        for label, ids in data:
            t, c, y = _batch(ds, ids)
            e = model.embed(t, c, y)
            i, j = torch.triu_indices(len(ids), len(ids), 1)
            feats.append((float(model.pair_distance(e[i], e[j], y[i], y[j]).mean()), label))
    d = torch.tensor([f[0] for f in feats])
    lab = torch.tensor([float(f[1]) for f in feats])
    opt = torch.optim.LBFGS([model.a, model.b], max_iter=steps)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model.a - model.b * d, lab)
        loss.backward()
        return loss

    opt.step(closure)


def train(data: str, split: str = "nondisjoint", epochs: int = 10, batch: int = 256, lr: float = 1e-3,
          dim: int = 64, seed: int = 0, out: str | None = None, log=print) -> tuple[TypeAwareCompat, dict]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    ds = PolyvoreOutfits(data, split)
    model = TypeAwareCompat(dim=dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    t0 = time.time()
    for ep in range(epochs):
        trip = list(ds.triplets("train", rng))
        losses, accs = [], []
        for k in range(0, len(trip), batch):
            chunk = trip[k:k + batch]
            a, p, n = zip(*chunk)
            A, P, N = _batch(ds, list(a)), _batch(ds, list(p)), _batch(ds, list(n))
            loss, acc = model.triplet_loss(A, P, N, A[2], P[2])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            accs.append(float(acc))
        ev = evaluate(model, ds, "valid")
        row = {"epoch": ep + 1, "loss": round(float(np.mean(losses)), 4), "triplet_acc": round(float(np.mean(accs)), 4), **ev}
        history.append(row)
        log(json.dumps(row))
    fit_outfit_head(model, ds)
    metrics = {"history": history, "final": evaluate(model, ds, "valid"), "seconds": round(time.time() - t0, 1),
               "n_train_outfits": len(ds.outfits.get("train", {})), "split": split, "dim": dim}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "config": {"dim": dim}, "metrics": metrics,
                    "trained_on": f"polyvore_outfits/{split}"}, out)
        Path(out).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    return model, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="nondisjoint")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--out", default="models/compat.pt")
    a = ap.parse_args()
    _, m = train(a.data, a.split, a.epochs, a.batch, a.lr, a.dim, out=a.out)
    print(json.dumps(m["final"], indent=2))


if __name__ == "__main__":
    main()
