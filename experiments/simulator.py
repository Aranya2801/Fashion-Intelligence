"""
Synthetic-user simulator for offline evaluation.

IMPORTANT — what this does and does not show
--------------------------------------------
Real taste data for one person cannot be invented. The simulator therefore
creates synthetic users whose *hidden* utility is

    U(o) = α · R_true(o) + (1 − α) · T(o) + ε,      ε ~ N(0, σ²)

* R_true — the body+colour stylist rules evaluated on the user's TRUE profile.
  The system only ever sees a NOISY OBSERVED profile (Lab noise on skin/hair,
  undertone flipped with probability p_flip, proportion ratios with noise),
  mimicking computer-vision error.
* T      — idiosyncratic taste: a sparse random linear function over outfit
  features (favourite aesthetic, liked/disliked colours, fit and pairing
  preferences) that NO rule encodes. It can only be learned from feedback.
* α ~ U(α_lo, α_hi) per user controls how much the user agrees with stylist
  rules; α = 0 gives a population that ignores the rules entirely.

So the simulation tests *mechanisms* — does the system exploit profile signal
under measurement noise, does feedback learning recover hidden taste, are the
looks diverse, are probabilities calibrated — not whether ARANYA's rules match
real human taste. That requires the user study protocol in RESEARCH.md §6.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from ai.core.types import (
    ColorProfile,
    ContextProfile,
    Fit,
    Outfit,
    PersonalFashionDNA,
    PhysicalProfile,
    Slot,
    Source,
    StyleProfile,
    flag,
)
from ai.knowledge.aesthetics import AESTHETICS
from ai.knowledge.catalog import catalog, make_garment
from ai.knowledge.colors import BY_NAME
from ai.knowledge.taxonomy import spec
from ai.personalization.preference_model import outfit_features
from ai.ranking import scorers
from ai.vision.personal_color import contrast_label, score_palette

UNDERTONES = ["warm", "cool", "neutral", "olive"]
FRAMES = ["v_taper", "balanced", "straight", "lower_dominant"]
TORSO = ["long", "average", "short"]
SHOULDERS = ["narrow", "average", "broad"]


@dataclass
class SyntheticUser:
    uid: str
    alpha: float
    true_dna: PersonalFashionDNA
    observed_dna: PersonalFashionDNA
    taste: dict[str, float]
    true_aesthetic: str
    wardrobe: list
    noise_sd: float = 4.0
    rng: random.Random = field(default_factory=random.Random)

    def rule_component(self, o: Outfit) -> float:
        b = scorers.score_body(o, self.true_dna.physical).score
        c = scorers.score_color(o, self.true_dna.color).score
        return 0.5 * b + 0.5 * c

    def taste_component(self, o: Outfit) -> float:
        s = sum(self.taste.get(f, 0.0) for f in set(outfit_features(o)) if not f.startswith("aes:"))
        main = [g for g in o.items if g.slot != Slot.ACCESSORY]
        native = sum(1 for g in main if self.true_aesthetic in spec(g.subcategory).aesthetics) / max(1, len(main))
        s += 1.5 * native  # affinity for the user's (hidden) true aesthetic
        return float(np.clip(50 + 12 * s, 0, 100))

    def utility(self, o: Outfit, noisy: bool = True) -> float:
        u = self.alpha * self.rule_component(o) + (1 - self.alpha) * self.taste_component(o)
        return u + (self.rng.gauss(0, self.noise_sd) if noisy else 0.0)


def _color_profile(skin, hair, undertone, contrast, conf=1.0) -> ColorProfile:
    cp = ColorProfile(
        skin_lab=flag(tuple(map(float, skin)), conf, Source.VISION),
        hair_lab=flag(tuple(map(float, hair)), conf, Source.VISION),
        undertone=flag(undertone, conf, Source.DERIVED),
        contrast_level=flag(float(contrast), conf, Source.DERIVED),
        contrast_label=flag(contrast_label(float(contrast)), conf, Source.DERIVED),
    )
    cp.palette = score_palette(np.array(skin), undertone, float(contrast), np.array(hair))
    return cp


def _phys(frame, torso, shoulder, conf=1.0) -> PhysicalProfile:
    return PhysicalProfile(frame=flag(frame, conf, Source.DERIVED), torso_length=flag(torso, conf, Source.DERIVED),
                           shoulder_structure=flag(shoulder, conf, Source.DERIVED))


def make_user(i: int, seed: int, alpha_range=(0.2, 0.7), p_flip=0.2, lab_noise=3.0, p_body_err=0.2) -> SyntheticUser:
    rng = random.Random(seed * 1000 + i)
    nrng = np.random.default_rng(seed * 1000 + i)
    L = rng.uniform(30, 75)
    undertone = rng.choice(UNDERTONES)
    a = {"warm": 13, "cool": 15, "neutral": 13, "olive": 8}[undertone] + rng.uniform(-2, 2)
    b = {"warm": 24, "cool": 12, "neutral": 17, "olive": 24}[undertone] + rng.uniform(-3, 3)
    skin = np.array([L, a, b])
    hair = np.array([rng.uniform(12, 45), rng.uniform(0, 8), rng.uniform(0, 14)])
    contrast = min(1.0, abs(skin[0] - hair[0]) / 60)
    frame, torso, shoulder = rng.choice(FRAMES), rng.choice(TORSO), rng.choice(SHOULDERS)
    true_aes = rng.choice(sorted(AESTHETICS))

    # observed = true + measurement error
    o_skin = skin + nrng.normal(0, lab_noise, 3)
    o_hair = hair + nrng.normal(0, lab_noise, 3)
    o_under = rng.choice([u for u in UNDERTONES if u != undertone]) if rng.random() < p_flip else undertone
    o_frame = rng.choice(FRAMES) if rng.random() < p_body_err else frame
    o_torso = rng.choice(TORSO) if rng.random() < p_body_err else torso
    o_contrast = min(1.0, abs(o_skin[0] - o_hair[0]) / 60)

    # declared aesthetics: true one + one plausible neighbour, sometimes missing the true one
    others = [k for k in AESTHETICS if k != true_aes]
    declared = [true_aes, rng.choice(others)] if rng.random() < 0.75 else rng.sample(others, 2)

    # hidden taste
    taste: dict[str, float] = {}
    colors = sorted(BY_NAME)
    for c in rng.sample(colors, 4):
        taste[f"col:{c}"] = rng.uniform(0.5, 1.2)
    for c in rng.sample(colors, 4):
        taste[f"col:{c}"] = -rng.uniform(0.5, 1.2)
    fav_fit = rng.choice(list(Fit))
    for s in ("top", "bottom", "outerwear"):
        taste[f"fit:{s}:{fav_fit.value}"] = 0.6
    subs = sorted({g.subcategory for g in catalog()})
    for sname in rng.sample(subs, 6):
        taste[f"sub:{sname}"] = rng.choice([-1, 1]) * rng.uniform(0.4, 1.0)

    # wardrobe: 3 outer, 6 tops, 5 bottoms, 4 shoes, 2 accessories sampled from the catalogue
    cat = list(catalog())
    by = {s: [g for g in cat if g.slot == s] for s in Slot}
    picks = []
    for s, n in ((Slot.OUTERWEAR, 3), (Slot.TOP, 6), (Slot.BOTTOM, 5), (Slot.FOOTWEAR, 4), (Slot.ACCESSORY, 2)):
        for g in rng.sample(by[s], n):
            picks.append(make_garment(g.subcategory, g.dominant_color.name, owned=True, gid=f"u{i}w{len(picks)}",
                                      fit=fav_fit if (s in (Slot.TOP, Slot.BOTTOM) and rng.random() < 0.3) else None))

    true = PersonalFashionDNA(user_id=f"sim{i}", display_name=f"Sim {i}", physical=_phys(frame, torso, shoulder),
                              color=_color_profile(skin, hair, undertone, contrast),
                              style=StyleProfile(aesthetics=[true_aes]), context=ContextProfile())
    obs = PersonalFashionDNA(user_id=f"sim{i}", display_name=f"Sim {i}",
                             physical=_phys(o_frame, o_torso, shoulder, conf=0.7),
                             color=_color_profile(o_skin, o_hair, o_under, o_contrast, conf=0.7),
                             style=StyleProfile(aesthetics=declared), context=ContextProfile())
    return SyntheticUser(uid=f"sim{i}", alpha=rng.uniform(*alpha_range), true_dna=true, observed_dna=obs,
                         taste=taste, true_aesthetic=true_aes, wardrobe=picks, rng=rng)


def random_outfits(user: SyntheticUser, n: int, rng: random.Random, anchor=None) -> list[Outfit]:
    by = {s: [g for g in user.wardrobe if g.slot == s] for s in Slot}
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        items = [rng.choice(by[Slot.TOP]), rng.choice(by[Slot.BOTTOM]), rng.choice(by[Slot.FOOTWEAR])]
        if rng.random() < 0.6:
            items.insert(0, rng.choice(by[Slot.OUTERWEAR]))
        if anchor is not None:
            items = [g for g in items if g.slot != anchor.slot] + [anchor]
        sig = tuple(sorted(g.id for g in items))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(Outfit(items=items, anchor_id=anchor.id if anchor else None))
    return out
