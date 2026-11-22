"""
Probability calibration.

1. `ProbitCalibrator` — fixes the over-confidence of the preference model
   (ECE 0.145 in v0.1). It refits P(like) = Φ(a·z + b) on logged pairs
   (z = s/√v from the model *before* each update, y = observed like), with a
   Gaussian prior pulling (a, b) toward the identity (1, 0). With a ≈ 1/T this
   generalises temperature scaling (Guo et al., 2017) by adding a bias.
2. `IsotonicCalibrator` — non-parametric, monotone map from a model's raw
   confidence to observed accuracy (pool-adjacent-violators). Used for vision
   attribute confidences, where y = "the user did NOT correct this attribute".
3. `ece` — expected calibration error for reporting.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass, field


def _Phi(t: float) -> float:
    return 0.5 * (1 + math.erf(t / math.sqrt(2)))


def _phi(t: float) -> float:
    return math.exp(-0.5 * t * t) / math.sqrt(2 * math.pi)


@dataclass
class ProbitCalibrator:
    a: float = 1.0
    b: float = 0.0
    prior: float = 4.0        # strength of the pull to identity (in pseudo-observations)
    min_samples: int = 30
    zs: list[float] = field(default_factory=list)
    ys: list[int] = field(default_factory=list)

    def observe(self, z: float, y: int) -> None:
        self.zs.append(float(z))
        self.ys.append(int(y))

    def fit(self, iters: int = 60) -> ProbitCalibrator:
        n = len(self.zs)
        if n < self.min_samples:
            return self
        a, b = self.a, self.b
        for _ in range(iters):  # Newton–Raphson on the penalised probit log-likelihood
            ga = gb = 0.0
            haa = hab = hbb = 0.0
            for z, y in zip(self.zs, self.ys):
                t = a * z + b
                P = min(max(_Phi(t), 1e-9), 1 - 1e-9)
                p = _phi(t)
                r = (y - P) * p / (P * (1 - P))
                w = p * p / (P * (1 - P))
                ga += r * z
                gb += r
                haa += w * z * z
                hab += w * z
                hbb += w
            ga -= self.prior * (a - 1.0)
            gb -= self.prior * b
            haa += self.prior
            hbb += self.prior
            det = haa * hbb - hab * hab
            if det <= 1e-12:
                break
            da = (hbb * ga - hab * gb) / det
            db = (haa * gb - hab * ga) / det
            base = self._penalised_ll(a, b)
            step = 1.0
            while step > 1e-4 and self._penalised_ll(a + step * da, b + step * db) < base:
                step *= 0.5  # backtracking line search keeps Fisher scoring monotone
            a, b = a + step * da, b + step * db
            if step * (abs(da) + abs(db)) < 1e-6:
                break
        self.a, self.b = float(min(max(a, 0.05), 5.0)), float(min(max(b, -3.0), 3.0))
        return self

    def _penalised_ll(self, a: float, b: float) -> float:
        ll = 0.0
        for z, y in zip(self.zs, self.ys):
            P = min(max(_Phi(a * z + b), 1e-12), 1 - 1e-12)
            ll += math.log(P) if y else math.log(1 - P)
        return ll - 0.5 * self.prior * ((a - 1.0) ** 2 + b * b)

    def __call__(self, z: float) -> float:
        return _Phi(self.a * z + self.b)

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "n": len(self.zs), "zs": self.zs[-2000:], "ys": self.ys[-2000:]}

    @classmethod
    def from_dict(cls, d: dict) -> ProbitCalibrator:
        return cls(a=d.get("a", 1.0), b=d.get("b", 0.0), zs=list(d.get("zs", [])), ys=list(d.get("ys", [])))


@dataclass
class IsotonicCalibrator:
    """Pool-adjacent-violators isotonic regression with Laplace smoothing per block."""

    xs: list[float] = field(default_factory=list)   # block upper edges
    ys: list[float] = field(default_factory=list)   # block values
    min_samples: int = 20

    def fit(self, conf: list[float], correct: list[int]) -> IsotonicCalibrator:
        if len(conf) < self.min_samples:
            self.xs, self.ys = [], []
            return self
        agg: dict[float, list[float]] = {}
        for x, y in zip(conf, correct):          # pool tied confidences first
            a = agg.setdefault(round(float(x), 6), [0.0, 0.0])
            a[0] += y
            a[1] += 1
        blocks: list[list[float]] = []  # [sum_y, count, max_x]
        for x in sorted(agg):
            blocks.append([agg[x][0], agg[x][1], x])
            while len(blocks) > 1 and (blocks[-2][0] + 0.5) / (blocks[-2][1] + 1) > (blocks[-1][0] + 0.5) / (blocks[-1][1] + 1):
                s_, c_, mx = blocks.pop()
                blocks[-1][0] += s_
                blocks[-1][1] += c_
                blocks[-1][2] = mx
        self.xs = [b[2] for b in blocks]
        self.ys = [(b[0] + 0.5) / (b[1] + 1) for b in blocks]
        return self

    def __call__(self, x: float) -> float:
        if not self.xs:
            return x
        i = min(bisect_left(self.xs, x), len(self.ys) - 1)
        return self.ys[i]

    def to_dict(self) -> dict:
        return {"xs": self.xs, "ys": self.ys}

    @classmethod
    def from_dict(cls, d: dict) -> IsotonicCalibrator:
        return cls(xs=list(d.get("xs", [])), ys=list(d.get("ys", [])))


def ece(p: list[float], y: list[int], bins: int = 10) -> float:
    if not p:
        return float("nan")
    tot = 0.0
    for k in range(bins):
        lo, hi = k / bins, (k + 1) / bins
        idx = [i for i, v in enumerate(p) if lo <= v < hi or (k == bins - 1 and v == 1.0)]
        if idx:
            conf = sum(p[i] for i in idx) / len(idx)
            acc = sum(y[i] for i in idx) / len(idx)
            tot += len(idx) / len(p) * abs(conf - acc)
    return tot
