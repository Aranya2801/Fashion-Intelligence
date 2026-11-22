"""
Neural compatibility as an 8th ranking dimension ("compat").

Loads a checkpoint produced by `ai.compat.train` (trained on Polyvore Outfits).
If no checkpoint exists the scorer reports `available = False` and the ranker
simply leaves the dimension out — no untrained network is ever used.

Explainability: the score decomposes into pairwise distances, so the evidence
names the most and least compatible pair in the outfit.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ai.core.types import DimensionScore, Evidence, Outfit

DEFAULT_CKPT = Path(os.getenv("ARANYA_MODELS_DIR", Path(__file__).resolve().parents[2] / "models")) / "compat.pt"


class NeuralCompatibility:
    def __init__(self, path: str | Path = DEFAULT_CKPT):
        self.path = Path(path)
        self._model = None
        self.meta: dict = {}

    @property
    def available(self) -> bool:
        if self._model is not None:
            return True
        if not self.path.exists():
            return False
        try:
            self._load()
            return True
        except Exception:
            return False

    def _load(self):
        import torch

        from ai.compat.model import TypeAwareCompat

        ck = torch.load(self.path, map_location="cpu", weights_only=False)
        m = TypeAwareCompat(dim=ck["config"]["dim"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        self._model = m
        self.meta = {"trained_on": ck.get("trained_on"), "metrics": ck.get("metrics", {}).get("final")}

    def pair_matrix(self, outfit: Outfit):
        import torch

        from ai.compat.features import garment_features

        items = outfit.items
        feats = [garment_features(g) for g in items]
        t = torch.from_numpy(np.stack([f[0] for f in feats]))
        c = torch.from_numpy(np.stack([f[1] for f in feats]))
        y = torch.tensor([f[2] for f in feats])
        with torch.no_grad():
            e = self._model.embed(t, c, y)
            n = len(items)
            D = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    D[i, j] = D[j, i] = float(self._model.pair_distance(e[i], e[j], y[i], y[j]))
            score = float(self._model.outfit_score(e, y))
        return D, score

    def score_dimension(self, outfit: Outfit) -> DimensionScore:
        if not self.available or len(outfit.items) < 2:
            return DimensionScore(dimension="compat", score=50.0, confidence=0.0)
        D, p = self.pair_matrix(outfit)
        items = outfit.items
        n = len(items)
        pairs = [(D[i, j], i, j) for i in range(n) for j in range(i + 1, n)]
        pairs.sort()
        best, worst = pairs[0], pairs[-1]
        ev = [
            Evidence(dimension="compat", rule="neural_best_pair", effect=0.0,
                     text=f"Learned compatibility: {items[best[1]].label()} and {items[best[2]].label()} are the "
                          "strongest pairing (model trained on Polyvore outfits)."),
            Evidence(dimension="compat", rule="neural_weakest_pair", effect=-round(max(0.0, (worst[0] - best[0]) * 5), 2),
                     text=f"Learned compatibility: {items[worst[1]].label()} with {items[worst[2]].label()} is the "
                          "weakest pairing in this outfit."),
        ]
        # domain shift (Polyvore → ARANYA garments) → moderate confidence
        return DimensionScore(dimension="compat", score=round(100 * p, 1), evidence=ev, confidence=0.6)
