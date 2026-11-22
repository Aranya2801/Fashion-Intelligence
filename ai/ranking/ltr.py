"""
Learning-to-rank over the explainable dimensions.

The overall score keeps its interpretable form

    f(o) = Σ_d w_d · S_d(o) / Σ_d w_d ,        w_d = softplus(θ_d) > 0

but the weights are *learned per user* from feedback with a pairwise logistic
(RankNet) loss, anchored to the documented default weights by a Gaussian prior:

    L(θ) = Σ_(a≻b) log(1 + exp(−(f(a) − f(b)) / τ))  +  λ/2 · ‖θ − θ₀‖²

Pairs come from one recommendation set: a look the user loved is preferred
to one they liked, which is preferred to an unrated look, which is preferred
to one they disliked. Updates are online SGD, so the model adapts after every
feedback event, and the learned weights stay readable ("for you, colour
matters 1.6× more than the default").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ai.ranking.ranker import DEFAULT_WEIGHTS

LTR_DIMS = ("body", "color", "style", "occasion", "weather", "preference")
LABEL_RANK = {"love": 3, "like": 2, None: 1, "dislike": 0, "never": -1}


def _softplus(x: float) -> float:
    return math.log1p(math.exp(-abs(x))) + max(x, 0.0)


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-6)))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


@dataclass
class LearnedWeights:
    lr: float = 0.05
    l2: float = 0.5           # strength of the pull toward the default weights
    tau: float = 4.0          # temperature in score points
    theta0: dict[str, float] = field(default_factory=lambda: {d: _inv_softplus(DEFAULT_WEIGHTS[d]) for d in LTR_DIMS})
    theta: dict[str, float] = field(default_factory=dict)
    n_pairs: int = 0

    def __post_init__(self):
        if not self.theta:
            self.theta = dict(self.theta0)

    def weights(self) -> dict[str, float]:
        return {d: _softplus(self.theta[d]) for d in LTR_DIMS}

    def score(self, dims: dict[str, float]) -> float:
        w = self.weights()
        W = sum(w.values())
        return sum(w[d] * dims.get(d, 50.0) for d in LTR_DIMS) / W

    def _grad_f(self, dims: dict[str, float]) -> dict[str, float]:
        w = self.weights()
        W = sum(w.values())
        f = sum(w[d] * dims.get(d, 50.0) for d in LTR_DIMS) / W
        return {d: (dims.get(d, 50.0) - f) / W * _sigmoid(self.theta[d]) for d in LTR_DIMS}

    def update_pair(self, better: dict[str, float], worse: dict[str, float]) -> float:
        """One SGD step on a preference pair. Returns the pair's loss before the step."""
        margin = (self.score(better) - self.score(worse)) / self.tau
        loss = math.log1p(math.exp(-margin)) if margin > -30 else -margin
        g = -_sigmoid(-margin) / self.tau          # dL/dmargin·(1/τ)
        gb, gw = self._grad_f(better), self._grad_f(worse)
        for d in LTR_DIMS:
            grad = g * (gb[d] - gw[d]) + self.l2 * (self.theta[d] - self.theta0[d]) / 100.0
            self.theta[d] -= self.lr * grad * 100.0  # scores are on a 0–100 scale
        self.n_pairs += 1
        return loss

    def update_from_feedback(self, shown: list[tuple[dict[str, float], str | None]]) -> int:
        """`shown`: [(dimension scores, feedback label or None)] from one recommendation set."""
        n = 0
        for i, (da, la) in enumerate(shown):
            for db, lb in shown[i + 1:]:
                ra, rb = LABEL_RANK.get(la, 1), LABEL_RANK.get(lb, 1)
                if ra == rb:
                    continue
                if ra > rb:
                    self.update_pair(da, db)
                else:
                    self.update_pair(db, da)
                n += 1
        return n

    def relative_importance(self) -> dict[str, float]:
        """Learned weight ÷ default weight, normalised — the 'what matters to you' view."""
        w = self.weights()
        W = sum(w.values())
        W0 = sum(DEFAULT_WEIGHTS[d] for d in LTR_DIMS)
        return {d: round((w[d] / W) / (DEFAULT_WEIGHTS[d] / W0), 3) for d in LTR_DIMS}

    def to_dict(self) -> dict:
        return {"lr": self.lr, "l2": self.l2, "tau": self.tau, "theta": self.theta, "n_pairs": self.n_pairs}

    @classmethod
    def from_dict(cls, d: dict) -> LearnedWeights:
        m = cls(lr=d.get("lr", 0.05), l2=d.get("l2", 0.5), tau=d.get("tau", 4.0))
        m.theta.update(d.get("theta", {}))
        m.n_pairs = d.get("n_pairs", 0)
        return m
