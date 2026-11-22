"""Shared test fixtures: a profile built from explicit values (no fake CV output)."""
from __future__ import annotations

import numpy as np

from ai.core.types import (
    ColorProfile,
    ContextProfile,
    Fit,
    Inferred,
    PersonalFashionDNA,
    PhysicalProfile,
    Source,
    StyleProfile,
    flag,
)
from ai.knowledge.catalog import make_garment
from ai.vision.personal_color import score_palette


def make_dna(**style_kw) -> PersonalFashionDNA:
    skin = (58.0, 13.0, 21.0)   # an intermediate, warm-leaning skin reading
    hair = (18.0, 2.0, 3.0)
    phys = PhysicalProfile(
        height_cm=Inferred.user(178.0),
        shoulder_waist_ratio=flag(1.29, 0.8, Source.VISION),
        shoulder_hip_ratio=flag(1.12, 0.8, Source.VISION),
        leg_torso_ratio=flag(1.44, 0.75, Source.VISION),
        frame=flag("balanced", 0.76, Source.DERIVED),
        shoulder_structure=flag("average", 0.7, Source.DERIVED),
        torso_length=flag("long", 0.72, Source.DERIVED),
    )
    col = ColorProfile(
        skin_lab=flag(skin, 0.8, Source.VISION), undertone=flag("warm", 0.7, Source.DERIVED),
        hair_lab=flag(hair, 0.7, Source.VISION), contrast_level=flag(0.67, 0.7, Source.DERIVED),
        contrast_label=flag("high", 0.7, Source.DERIVED),
    )
    col.palette = score_palette(np.array(skin), "warm", 0.67, np.array(hair))
    style = StyleProfile(aesthetics=["modern_minimal", "quiet_luxury", "smart_casual"],
                         fits=[Fit.REGULAR, Fit.SLIM], **style_kw)
    return PersonalFashionDNA(user_id="u1", display_name="Aranya Ghosh", age=24, gender="male",
                              physical=phys, color=col, style=style,
                              context=ContextProfile(city="Kolkata", latitude=22.57, longitude=88.36))


def make_wardrobe():
    spec = [
        ("leather_jacket", "black"), ("overshirt", "olive"), ("t_shirt", "optic white"), ("t_shirt", "black"),
        ("t_shirt", "heather grey"), ("crewneck_sweater", "cream"), ("oxford_shirt", "powder blue"),
        ("mock_neck", "black"), ("jeans", "dark denim"), ("jeans", "black"), ("chinos", "stone"),
        ("tailored_trousers", "charcoal"), ("white_sneakers", "optic white"), ("chelsea_boots", "black"),
        ("loafers", "dark brown"), ("watch_metal", "light grey"), ("t_shirt", "orange"), ("jeans", "light wash denim"),
    ]
    return [make_garment(s, c, owned=True, gid=f"w{i}") for i, (s, c) in enumerate(spec)]
