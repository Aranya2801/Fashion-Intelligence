"""
Learned Style Preference Model.

A Bayesian online probit regression over sparse, interpretable outfit
features, trained with Assumed Density Filtering — the "AdPredictor"
algorithm of Graepel, Candela, Borchert & Herbrich (ICML 2010).

Why this model
* Online: one closed-form update per feedback event; no retraining.
* Calibrated uncertainty: every weight is N(μ, σ²), so the model knows what it
  has *not* learned yet (drives the Experimental look via UCB).
* Explainable: the contribution μ_i·x_i of each feature ("colour: cream",
  "fit:bottom:relaxed", "pair:outer|bottom black|charcoal") can be shown.
* Cold start: priors come from the declared Style Profile.

Separation of concerns: this model is the ONLY place feedback is written.
The physical and colour profiles are never touched by feedback.

Feedback → label/strength
    ❤️ love  → y=+1, 2 updates      👍 like → y=+1, 1 update
    👎 dislike → y=−1, 1 update     ❌ never → y=−1, 2 updates + hard constraint
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

from ai.core.types import Outfit, Slot, StyleProfile
from ai.ranking.features import extract

FEEDBACK = {"love": (+1, 2), "like": (+1, 1), "dislike": (-1, 1), "never": (-1, 2)}


def _phi(t: float) -> float:
    return math.exp(-0.5 * t * t) / math.sqrt(2 * math.pi)


def _Phi(t: float) -> float:
    return 0.5 * (1 + math.erf(t / math.sqrt(2)))


def outfit_features(outfit: Outfit) -> list[str]:
    feats = ["bias"]
    if outfit.target_aesthetic:
        feats.append(f"aes:{outfit.target_aesthetic}")
    for g in outfit.items:
        s = g.slot.value
        feats += [
            f"sub:{g.subcategory}",
            f"col:{g.dominant_color.name}",
            f"fam:{s}:{g.dominant_color.family}",
            f"fit:{s}:{g.fit.value}",
            f"pat:{g.pattern.value}",
        ]
        if g.material:
            feats.append(f"mat:{g.material.lower()}")
        if g.slot == Slot.FOOTWEAR:
            feats.append(f"shoe:{g.subcategory}")
        if g.slot == Slot.ACCESSORY:
            feats.append(f"acc:{g.subcategory}")
    f = extract(outfit)
    feats.append(f"form:{round(f.mean_formality)}")
    feats.append(f"neutral:{'high' if f.neutral_share > 0.8 else ('mid' if f.neutral_share > 0.5 else 'low')}")
    feats.append(f"accents:{min(f.accent_count, 3)}")
    top, bottom, outer = outfit.first(Slot.TOP), outfit.first(Slot.BOTTOM), outfit.first(Slot.OUTERWEAR)
    if top and bottom:
        feats.append(f"pair:top|bottom:{top.dominant_color.name}|{bottom.dominant_color.name}")
    if outer and bottom:
        feats.append(f"pair:outer|bottom:{outer.subcategory}|{bottom.subcategory}")
    if outer and top:
        feats.append(f"pair:outer|top:{outer.dominant_color.name}|{top.dominant_color.name}")
    return feats


@dataclass
class Weight:
    mu: float = 0.0
    var: float = 1.0


@dataclass
class PreferenceModel:
    beta: float = 1.0                 # observation noise
    prior_var: float = 0.6            # σ² for unseen features
    epsilon: float = 0.0              # dynamics: pull toward prior per update (forgetting)
    weights: dict[str, Weight] = field(default_factory=dict)
    prior_means: dict[str, float] = field(default_factory=dict)
    n_updates: int = 0
    version: int = 0

    # ---------------------------------------------------------------- prior
    @classmethod
    def from_style_profile(cls, sp: StyleProfile, **kw) -> PreferenceModel:
        m = cls(**kw)
        pm: dict[str, float] = {}
        for a in sp.aesthetics:
            pm[f"aes:{a}"] = 0.35
        for c in sp.colors:
            pm[f"col:{c}"] = 0.25
        for c in sp.avoid_colors:
            pm[f"col:{c}"] = -0.6
        for fit in sp.fits:
            for s in ("top", "bottom", "outerwear"):
                pm[f"fit:{s}:{fit.value}"] = 0.2
        for fit in sp.avoid_fits:
            for s in ("top", "bottom", "outerwear"):
                pm[f"fit:{s}:{fit.value}"] = -0.7
        for p in sp.patterns:
            pm[f"pat:{p.value}"] = 0.15
        for f in sp.footwear:
            pm[f"shoe:{f}"] = 0.25
        for a in sp.accessories:
            pm[f"acc:{a}"] = 0.2
        m.prior_means = pm
        return m

    def _w(self, f: str) -> Weight:
        w = self.weights.get(f)
        if w is None:
            w = Weight(self.prior_means.get(f, 0.0), self.prior_var)
        return w

    # ------------------------------------------------------------ inference
    def _stats(self, feats: Iterable[str]) -> tuple[float, float]:
        s, v = 0.0, self.beta ** 2
        for f in set(feats):
            w = self._w(f)
            s += w.mu
            v += w.var
        return s, v

    def predict(self, outfit: Outfit) -> tuple[float, float]:
        """Returns (P(like), predictive std of the latent score)."""
        s, v = self._stats(outfit_features(outfit))
        return _Phi(s / math.sqrt(v)), math.sqrt(v)

    def latent(self, outfit: Outfit) -> float:
        """z = s/√v, the standardised latent score (input to calibration)."""
        s, v = self._stats(outfit_features(outfit))
        return s / math.sqrt(v)

    def thompson(self, outfit: Outfit, rng) -> float:
        """Thompson sample: draw every active weight from its posterior, return Φ of the sampled score."""
        s = 0.0
        for f in set(outfit_features(outfit)):
            w = self._w(f)
            s += rng.gauss(w.mu, math.sqrt(w.var))
        return _Phi(s / self.beta)

    def ucb(self, outfit: Outfit, kappa: float = 1.0) -> float:
        s, v = self._stats(outfit_features(outfit))
        return s + kappa * math.sqrt(v - self.beta ** 2)

    def explain(self, outfit: Outfit, k: int = 5) -> list[tuple[str, float]]:
        feats = set(outfit_features(outfit)) - {"bias"}
        contrib = [(f, self._w(f).mu) for f in feats]
        contrib = [c for c in contrib if abs(c[1]) > 0.05]
        return sorted(contrib, key=lambda x: -abs(x[1]))[:k]

    # --------------------------------------------------------------- update
    def update(self, outfit: Outfit, label: int, repeats: int = 1) -> None:
        feats = list(set(outfit_features(outfit)))
        for _ in range(repeats):
            s, v = self._stats(feats)
            sd = math.sqrt(v)
            t = label * s / sd
            Phi = max(_Phi(t), 1e-12)
            vt = _phi(t) / Phi
            wt = vt * (vt + t)
            for f in feats:
                w = self._w(f)
                mu = w.mu + label * (w.var / sd) * vt
                var = w.var * max(1e-4, 1 - (w.var / v) * wt)
                if self.epsilon:
                    p_mu, p_var = self.prior_means.get(f, 0.0), self.prior_var
                    nv = var * p_var / ((1 - self.epsilon) * p_var + self.epsilon * var)
                    mu = nv * ((1 - self.epsilon) * mu / var + self.epsilon * p_mu / p_var)
                    var = nv
                self.weights[f] = Weight(mu, var)
            self.n_updates += 1
        self.version += 1

    def feedback(self, outfit: Outfit, kind: str) -> None:
        if kind not in FEEDBACK:
            raise ValueError(f"Unknown feedback '{kind}'. Use one of {list(FEEDBACK)}.")
        y, reps = FEEDBACK[kind]
        self.update(outfit, y, reps)

    # -------------------------------------------------------- introspection
    def learned_summary(self, k: int = 8) -> dict[str, list[tuple[str, float, float]]]:
        """Top liked / disliked features with their certainty (1 − σ²/σ₀²)."""
        items = [(f, w.mu, 1 - w.var / self.prior_var) for f, w in self.weights.items() if f != "bias"]
        likes = sorted([i for i in items if i[1] > 0.1], key=lambda x: -x[1])[:k]
        dislikes = sorted([i for i in items if i[1] < -0.1], key=lambda x: x[1])[:k]
        return {"likes": [(f, round(m, 3), round(c, 3)) for f, m, c in likes],
                "dislikes": [(f, round(m, 3), round(c, 3)) for f, m, c in dislikes]}

    # ------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        return {"beta": self.beta, "prior_var": self.prior_var, "epsilon": self.epsilon,
                "weights": {k: [w.mu, w.var] for k, w in self.weights.items()},
                "prior_means": self.prior_means, "n_updates": self.n_updates, "version": self.version}

    @classmethod
    def from_dict(cls, d: dict) -> PreferenceModel:
        m = cls(beta=d.get("beta", 1.0), prior_var=d.get("prior_var", 0.6), epsilon=d.get("epsilon", 0.0))
        m.weights = {k: Weight(v[0], v[1]) for k, v in d.get("weights", {}).items()}
        m.prior_means = d.get("prior_means", {})
        m.n_updates = d.get("n_updates", 0)
        m.version = d.get("version", 0)
        return m


def score_preference(model: PreferenceModel | None, outfit: Outfit, calibrator=None, rank_calibrated: bool = False):
    """
    The ranking uses the raw posterior P(like). A fitted calibrator is reported
    as the displayed probability; ranking on calibrated values compresses the
    preference dimension and lowered NDCG in the v0.2 ablation (exp_011), so it
    is opt-in via `rank_calibrated`.
    """
    from ai.core.types import DimensionScore, Evidence

    if model is None:
        return DimensionScore(dimension="preference", score=50.0, confidence=0.1,
                              evidence=[Evidence(dimension="preference", rule="no_model", effect=0,
                                                 text="No preference history yet.")])
    p, sd = model.predict(outfit)
    p_cal = calibrator(model.latent(outfit)) if calibrator is not None else None
    if p_cal is not None and rank_calibrated:
        p = p_cal
    certainty = max(0.0, min(1.0, 1 - (sd ** 2 - model.beta ** 2) / (len(outfit_features(outfit)) * model.prior_var)))
    ev = []
    for f, mu in model.explain(outfit):
        pretty = f.replace("col:", "colour ").replace("sub:", "").replace("aes:", "aesthetic ").replace("_", " ")
        ev.append(Evidence(dimension="preference", rule="learned_feature", effect=round(mu * 10, 2),
                           text=f"You have {'responded well to' if mu > 0 else 'tended to reject'} {pretty}.",
                           confidence=round(certainty, 3)))
    if p_cal is not None:
        ev.append(Evidence(dimension="preference", rule="calibrated_probability", effect=0.0,
                           text=f"Calibrated chance you will like this look: {round(100 * p_cal)}%.",
                           confidence=round(certainty, 3)))
    return DimensionScore(dimension="preference", score=round(100 * p, 1), evidence=ev, confidence=round(certainty, 3))
