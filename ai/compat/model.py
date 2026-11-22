"""
Type-aware compatibility embeddings (after Vasileva et al., ECCV 2018).

    f(x)      = MLP([W_text·t ; W_col·c ; E_type[y]])  ∈ R^d      (shared space)
    m_(u,v)   = softplus(M[u,v]) ∈ R^d_+                           (one mask per type pair)
    d(i, j)   = ‖ m_(y_i, y_j) ⊙ (f(x_i) − f(x_j)) ‖₂
    C(outfit) = σ( a − b · mean_{i<j} d(i, j) )                     (outfit compatibility)

Type-pair masks let "compatible" mean different things for (top, bottom) than
for (top, shoes), which a single metric space cannot express (a top close to
both a skirt and a shoe forces the skirt close to the shoe).

Training objective: triplet margin loss on (anchor, positive from the same
outfit with type v, negative of type v sampled from another outfit), plus an
L1 penalty on masks and an L2 penalty on embeddings, as in the paper; the
outfit-level head (a, b) is fit afterwards on compatibility labels.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai.compat.features import TEXT_DIM, TYPES


class TypeAwareCompat(nn.Module):
    def __init__(self, dim: int = 64, hidden: int = 256, n_types: int = len(TYPES), dropout: float = 0.1):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(TEXT_DIM, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.col = nn.Sequential(nn.Linear(4, 32), nn.ReLU())
        self.type_emb = nn.Embedding(n_types, 16)
        self.head = nn.Sequential(nn.Linear(hidden + 32 + 16, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        self.masks = nn.Parameter(torch.randn(n_types, n_types, dim) * 0.1 + 0.5)
        self.a = nn.Parameter(torch.tensor(2.0))
        self.b = nn.Parameter(torch.tensor(1.0))
        self.n_types = n_types

    def embed(self, text: torch.Tensor, col: torch.Tensor, typ: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.text(text), self.col(col), self.type_emb(typ)], dim=-1)
        return self.head(h)

    def mask(self, tu: torch.Tensor, tv: torch.Tensor) -> torch.Tensor:
        # symmetric: use the mask of the unordered pair
        lo, hi = torch.minimum(tu, tv), torch.maximum(tu, tv)
        return F.softplus(self.masks[lo, hi])

    def pair_distance(self, ei, ej, ti, tj) -> torch.Tensor:
        return torch.linalg.vector_norm(self.mask(ti, tj) * (ei - ej), dim=-1)

    def outfit_score(self, emb: torch.Tensor, typ: torch.Tensor) -> torch.Tensor:
        """emb: (n, d), typ: (n,) → scalar compatibility in (0, 1)."""
        n = emb.shape[0]
        if n < 2:
            return torch.tensor(0.5)
        i, j = torch.triu_indices(n, n, 1)
        d = self.pair_distance(emb[i], emb[j], typ[i], typ[j])
        return torch.sigmoid(self.a - self.b * d.mean())

    def triplet_loss(self, a, p, n, ta, tp, margin: float = 0.3, l1_mask: float = 5e-4, l2_emb: float = 5e-3):
        ea, ep, en = self.embed(*a), self.embed(*p), self.embed(*n)
        dp = self.pair_distance(ea, ep, ta, tp)
        dn = self.pair_distance(ea, en, ta, tp)  # negative has the positive's type
        loss = F.relu(dp - dn + margin).mean()
        reg = l1_mask * F.softplus(self.masks).mean() + l2_emb * (ea.pow(2).mean() + ep.pow(2).mean() + en.pow(2).mean())
        acc = (dp < dn).float().mean()
        return loss + reg, acc
