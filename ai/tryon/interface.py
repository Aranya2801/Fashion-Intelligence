"""
Virtual Try-On — architecture and interface (EXPERIMENTAL / FUTURE WORK).

ARANYA does not ship a try-on model, and it never fakes a try-on image.
This module defines the contract a real model must satisfy so it can be
plugged in without touching the rest of the system.

Pipeline
    user photo ─┐
    garment(s) ─┼─► preprocess (pose, parsing, garment mask, agnostic person)
    outfit     ─┘         │
                          ▼
                 TryOnModel.render()   e.g. IDM-VTON / OOTDiffusion / StableVITON
                          │            (diffusion-based, run on GPU worker)
                          ▼
                 post-check: identity preservation (face embedding cosine),
                 garment fidelity (colour ΔE00 vs. garment mask), artefact score
                          │
                          ▼
                 TryOnResult (image + quality metrics + model card id)

Candidate open models are listed in docs/methodology/virtual-try-on.md with
their licences; most are non-commercial research licences.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ai.core.types import Outfit


@dataclass
class TryOnRequest:
    person_image: bytes
    outfit: Outfit
    garment_images: dict[str, bytes] = field(default_factory=dict)   # garment_id → image
    seed: int | None = None


@dataclass
class TryOnResult:
    image_png: bytes
    model_id: str
    identity_similarity: float      # face-embedding cosine, person vs render
    garment_color_delta_e: float    # mean ΔE00 between garment and rendered region
    warnings: list[str] = field(default_factory=list)


class TryOnModel(Protocol):
    model_id: str

    @property
    def available(self) -> bool: ...

    def render(self, request: TryOnRequest) -> TryOnResult: ...


class TryOnNotAvailable(RuntimeError):
    pass


class UnconfiguredTryOn:
    """Default provider: reports clearly that try-on is not implemented."""

    model_id = "none"
    available = False

    def render(self, request: TryOnRequest) -> TryOnResult:
        raise TryOnNotAvailable(
            "Virtual try-on is an experimental future module. No try-on model is configured; "
            "see docs/methodology/virtual-try-on.md for the integration contract."
        )
