"""Evaluation metrics used in RESEARCH.md §5."""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np


def ndcg_at_k(scores_pred: list[float], gains_true: list[float], k: int = 5) -> float:
    """NDCG@k with graded relevance = true utility rescaled to [0, 1] within the set."""
    g = np.asarray(gains_true, float)
    g = (g - g.min()) / (g.max() - g.min() + 1e-9)
    order = np.argsort(-np.asarray(scores_pred))[:k]
    ideal = np.argsort(-g)[:k]
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum((2 ** g[order] - 1) * disc[: len(order)]))
    idcg = float(np.sum((2 ** g[ideal] - 1) * disc[: len(ideal)]))
    return dcg / idcg if idcg > 0 else 0.0


def pairwise_agreement(pred: list[float], true: list[float]) -> float:
    """Fraction of item pairs ordered the same way (≈ (Kendall τ + 1)/2, ties ignored)."""
    ok = tot = 0
    for i, j in combinations(range(len(pred)), 2):
        if true[i] == true[j] or pred[i] == pred[j]:
            continue
        tot += 1
        ok += (pred[i] - pred[j]) * (true[i] - true[j]) > 0
    return ok / tot if tot else 0.5


def kendall_tau(a: list[float], b: list[float]) -> float:
    return 2 * pairwise_agreement(a, b) - 1


def intra_list_diversity(sim_matrix: np.ndarray) -> float:
    n = sim_matrix.shape[0]
    if n < 2:
        return 0.0
    iu = np.triu_indices(n, 1)
    return float(np.mean(1 - sim_matrix[iu]))


def expected_calibration_error(p: list[float], y: list[int], bins: int = 10) -> tuple[float, list[dict]]:
    p_a, y_a = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p_a >= lo) & (p_a < hi if hi < 1 else p_a <= hi)
        if not m.any():
            continue
        conf, acc = float(p_a[m].mean()), float(y_a[m].mean())
        ece += m.mean() * abs(conf - acc)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean_pred": round(conf, 3), "frac_pos": round(acc, 3)})
    return float(ece), table


def mean_ci(xs: list[float], z: float = 1.96) -> tuple[float, float]:
    a = np.asarray(xs, float)
    if a.size < 2:
        return float(a.mean()) if a.size else math.nan, 0.0
    return float(a.mean()), float(z * a.std(ddof=1) / math.sqrt(a.size))


def paired_bootstrap_p(a: list[float], b: list[float], n: int = 4000, seed: int = 0) -> float:
    """One-sided p-value that mean(b - a) <= 0, by paired bootstrap over users."""
    d = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(d, d.size, replace=True).mean() for _ in range(n)])
    return float(np.mean(means <= 0))
