"""
Cross-model verification and calibration of garment attribute confidences.

1. CLIP zero-shot verification
   For an attribute (e.g. material) with candidate values V, CLIP scores the
   image against prompts "a product photo of a {v} {garment}" and returns a
   distribution q(v). The LLM gives a value v̂ with self-reported confidence c.
   We fuse the two as a product of experts over V:

       p_LLM(v) = c if v = v̂ else (1 − c)/(|V| − 1)
       p(v)     ∝ p_LLM(v)^λ · q(v)^(1−λ)          (λ = 0.5 by default)

   The fused confidence is p(v̂) when the experts agree, and the attribute is
   flagged for confirmation when they disagree (argmax q ≠ v̂ with q margin).

2. Empirical calibration
   Every confirmed wardrobe item logs (model_value, model_confidence, corrected)
   per attribute in `garment_attributes`. An isotonic map per attribute,
   fitted on these logs, turns self-reported confidence into an empirical
   probability that the attribute is right.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ai.personalization.calibration import IsotonicCalibrator

VERIFIABLE = {
    "material": ["cotton", "denim", "leather", "suede", "wool", "linen", "nylon", "knit", "corduroy", "polyester"],
    "pattern": ["solid", "stripe", "check", "graphic", "floral", "camo"],
    "fit": ["slim", "regular", "relaxed", "oversized"],
}


def fuse(llm_value: str, llm_conf: float, clip_probs: dict[str, float], lam: float = 0.5) -> tuple[str, float, bool]:
    """Product-of-experts fusion. Returns (value, fused confidence, agreement)."""
    vals = list(clip_probs)
    if llm_value not in vals:
        vals.append(llm_value)
    k = len(vals)
    c = min(max(llm_conf, 1e-3), 1 - 1e-3)
    logp = {}
    for v in vals:
        pl = c if v == llm_value else (1 - c) / (k - 1)
        q = max(clip_probs.get(v, 1e-3), 1e-6)
        logp[v] = lam * math.log(pl) + (1 - lam) * math.log(q)
    m = max(logp.values())
    Z = sum(math.exp(x - m) for x in logp.values())
    post = {v: math.exp(x - m) / Z for v, x in logp.items()}
    best = max(post, key=post.get)
    clip_top = max(clip_probs, key=clip_probs.get) if clip_probs else llm_value
    agree = clip_top == llm_value
    return best, round(post[best], 4), agree


class ClipVerifier:
    """Zero-shot attribute verifier on top of ai.embeddings.encoders.ClipEncoder."""

    def __init__(self, encoder=None):
        from ai.embeddings.encoders import ClipEncoder

        self.enc = encoder or ClipEncoder()
        self._text_cache: dict[str, np.ndarray] = {}

    @property
    def available(self) -> bool:
        return self.enc.available

    def _t(self, prompt: str) -> np.ndarray:
        if prompt not in self._text_cache:
            self._text_cache[prompt] = self.enc.encode_text(prompt)
        return self._text_cache[prompt]

    def distribution(self, pil_image, attribute: str, garment_label: str, temperature: float = 100.0) -> dict[str, float]:
        img = self.enc.encode_image(pil_image)
        vals = VERIFIABLE[attribute]
        logits = np.array([temperature * float(img @ self._t(f"a product photo of a {v} {garment_label}")) for v in vals])
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return {v: float(x) for v, x in zip(vals, p)}


@dataclass
class AttributeCalibration:
    """Per-attribute isotonic maps fitted from correction logs."""

    maps: dict[str, IsotonicCalibrator] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def fit(self, rows: list[tuple[str, float, bool]]) -> AttributeCalibration:
        """rows: (attribute name, model confidence, was corrected)."""
        by: dict[str, tuple[list[float], list[int]]] = {}
        for name, conf, corrected in rows:
            if conf is None:
                continue
            xs, ys = by.setdefault(name, ([], []))
            xs.append(float(conf))
            ys.append(0 if corrected else 1)
        for name, (xs, ys) in by.items():
            self.maps[name] = IsotonicCalibrator().fit(xs, ys)
            self.counts[name] = len(xs)
        return self

    def apply(self, name: str, conf: float) -> float:
        m = self.maps.get(name)
        return float(m(conf)) if m and m.xs else conf

    def to_dict(self) -> dict:
        return {"maps": {k: v.to_dict() for k, v in self.maps.items()}, "counts": self.counts}

    @classmethod
    def from_dict(cls, d: dict) -> AttributeCalibration:
        return cls(maps={k: IsotonicCalibrator.from_dict(v) for k, v in d.get("maps", {}).items()},
                   counts=d.get("counts", {}))
