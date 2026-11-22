"""
Compatibility scorers.

Each scorer is a transparent, additive rule model:

    score = clamp( base + Σ_i  effect_i · c_i , 0, 100 )

where `effect_i` is the documented contribution of rule *i* and `c_i` the
confidence of the profile attribute the rule depends on (so an uncertain body
estimate moves the score less than a confirmed one). Every rule that fires
emits an `Evidence` record whose text names the actual garments and profile
attributes involved — this is what the "Why this works" / "Why not?" views
render. Rule ids are documented in docs/methodology/scoring.md.
"""
from __future__ import annotations

import numpy as np

from ai.context.comfort import comfort_score
from ai.core.types import (
    ColorProfile,
    DimensionScore,
    Evidence,
    Fit,
    Outfit,
    Pattern,
    PhysicalProfile,
    Slot,
    WeatherContext,
)
from ai.knowledge.aesthetics import AestheticPrototype
from ai.knowledge.occasions import OCCASIONS
from ai.knowledge.taxonomy import spec
from ai.ranking.features import (
    area_weights,
    chroma,
    de,
    extract,
    hue,
    hue_gap,
    is_neutral_item,
    lightness,
)
from ai.vision.color_science import delta_e_2000


def _clamp(x: float) -> float:
    return float(max(0.0, min(100.0, x)))


class _Acc:
    """Evidence accumulator."""

    def __init__(self, dim: str, base: float):
        self.dim, self.base, self.ev = dim, base, []

    def add(self, rule: str, effect: float, text: str, conf: float = 1.0):
        if abs(effect * conf) < 0.05:
            return
        self.ev.append(Evidence(dimension=self.dim, rule=rule, effect=round(effect * conf, 2), text=text,
                                confidence=round(conf, 3)))

    def result(self, conf: float = 1.0) -> DimensionScore:
        s = self.base + sum(e.effect for e in self.ev)
        return DimensionScore(dimension=self.dim, score=round(_clamp(s), 1),
                              evidence=sorted(self.ev, key=lambda e: -abs(e.effect)), confidence=round(conf, 3))


# =========================================================================== #
# BODY
# =========================================================================== #
def score_body(outfit: Outfit, phys: PhysicalProfile, name: str = "you") -> DimensionScore:
    acc = _Acc("body", 75.0)
    known = [phys.frame, phys.torso_length, phys.shoulder_structure]
    if not any(a.is_known for a in known):
        acc.add("body_unknown", 0, "Body profile not analysed yet — body score is neutral.", 1.0)
        return acc.result(conf=0.2)

    outer, top = outfit.first(Slot.OUTERWEAR), outfit.first(Slot.TOP)
    bottom, shoes = outfit.first(Slot.BOTTOM), outfit.first(Slot.FOOTWEAR)
    upper = outer or top
    f = extract(outfit)

    # --- R1 leg line / torso length -------------------------------------
    tl = phys.torso_length
    if tl.is_known and bottom and shoes:
        cont = de(bottom, shoes)
        both_dark = lightness(bottom) < 35 and lightness(shoes) < 35
        if tl.value == "long":
            if cont < 18 or both_dark:
                acc.add("leg_line_continuity", +9,
                        f"{bottom.label()} into {shoes.label()} keeps an unbroken leg line, which lengthens "
                        f"the lower half for {name}'s longer-torso proportion.", tl.confidence)
            elif abs(lightness(bottom) - lightness(shoes)) > 45:
                acc.add("leg_line_break", -9,
                        f"Strong light/dark break between {bottom.label()} and {shoes.label()} cuts the leg "
                        f"line, emphasising the longer torso.", tl.confidence)
            if outer and outer.length in ("mid_thigh", "knee") and spec(outer.subcategory).key not in ("overcoat", "trench_coat"):
                acc.add("outer_length_long_torso", -5,
                        f"{outer.label()} sits low on the thigh; a hip-length layer would rebalance the proportion.",
                        tl.confidence)
            if outer and outer.length in ("cropped", "hip"):
                acc.add("outer_length_short", +5,
                        f"The {outer.length}-length {outer.label()} raises the visual waist.", tl.confidence)
        elif tl.value == "short":
            if outer and spec(outer.subcategory).key in ("overcoat", "trench_coat"):
                acc.add("long_coat_long_legs", +6,
                        f"{name}'s longer legs carry the length of the {outer.label()} well.", tl.confidence)
            if abs(lightness(bottom) - lightness(shoes)) > 40:
                acc.add("contrast_break_ok", +3,
                        "A contrast break at the ankle is well tolerated by the longer leg line.", tl.confidence)

    # --- R2 frame balance ---------------------------------------------------
    fr = phys.frame
    if fr.is_known and upper:
        st = spec(upper.subcategory).structure
        if fr.value in ("straight", "balanced"):
            if st >= 0.6:
                acc.add("structure_adds_shape", +7,
                        f"The structured {upper.label()} builds shoulder definition on a {fr.value} frame.",
                        fr.confidence)
            if bottom and bottom.fit in (Fit.SLIM, Fit.REGULAR) and upper.fit in (Fit.REGULAR, Fit.SLIM):
                acc.add("taper_silhouette", +4,
                        f"Regular-to-tapered lines from {upper.label()} to {bottom.label()} create a gentle V.",
                        fr.confidence)
        elif fr.value == "v_taper":
            if upper.fit in (Fit.SLIM, Fit.REGULAR):
                acc.add("v_taper_fit", +6,
                        f"A {upper.fit.value} {upper.label()} follows {name}'s natural shoulder-to-waist taper "
                        f"instead of hiding it.", fr.confidence)
            if upper.fit == Fit.OVERSIZED:
                acc.add("v_taper_hidden", -6,
                        f"The oversized {upper.label()} blurs the shoulder-to-waist taper.", fr.confidence)
            if f.upper_weight > 1.8 * max(f.lower_weight, 1e-3) and f.upper_weight > 0.4:
                acc.add("top_heavy", -4, "Visual weight is concentrated on the upper body; a heavier trouser "
                                         "or shoe would ground the look.", fr.confidence)
        elif fr.value == "lower_dominant":
            if st >= 0.6 or (upper.visual_weight > 0.6):
                acc.add("shoulder_emphasis", +8,
                        f"The {upper.label()} adds width and weight at the shoulders, balancing the hips.",
                        fr.confidence)
            if bottom and lightness(bottom) < 40:
                acc.add("dark_lower", +4, f"The darker {bottom.label()} recedes visually.", fr.confidence)
            if bottom and bottom.fit == Fit.SLIM:
                acc.add("slim_lower_dominant", -5, f"A slim {bottom.label()} emphasises the hip line.",
                        fr.confidence)

    # --- R3 shoulder structure ---------------------------------------------
    ss = phys.shoulder_structure
    if ss.is_known and upper:
        if ss.value == "narrow" and spec(upper.subcategory).structure >= 0.65:
            acc.add("narrow_structured", +5, f"Structured shoulders on the {upper.label()} widen a narrower frame.",
                    ss.confidence)
        if ss.value == "narrow" and upper.fit == Fit.OVERSIZED:
            acc.add("narrow_oversized", -7, f"The drop-shoulder volume of the oversized {upper.label()} "
                                            "overwhelms a narrower shoulder line.", ss.confidence)
        if ss.value == "broad" and upper.subcategory in ("blazer",) and upper.fit == Fit.SLIM:
            acc.add("broad_slim_blazer", -3, "A slim, structured blazer can look tight across broad shoulders.",
                    ss.confidence)
    # --- R4 volume balance -------------------------------------------------
    if upper and bottom and upper.fit == Fit.OVERSIZED and bottom.fit in (Fit.RELAXED, Fit.OVERSIZED):
        acc.add("double_volume", -6, f"Volume on both {upper.label()} and {bottom.label()} removes the body's "
                                     "outline; balance one loose piece with one cleaner piece.", 1.0)
    conf = float(np.mean([a.confidence for a in known if a.is_known]))
    return acc.result(conf)


# =========================================================================== #
# COLOUR
# =========================================================================== #
def score_color(outfit: Outfit, cp: ColorProfile, max_accents: int = 2) -> DimensionScore:
    acc = _Acc("color", 72.0)
    w = area_weights(outfit)
    main = [g for g in outfit.items if g.slot != Slot.ACCESSORY]
    chromatic = [g for g in main if not is_neutral_item(g)]

    # --- C1 accent budget ----------------------------------------------------
    names = {g.dominant_color.name for g in chromatic}
    if len(names) == 0:
        acc.add("neutral_base", +6, "An all-neutral palette keeps the look calm and versatile.")
    elif len(names) <= max_accents:
        acc.add("controlled_accent", +5, f"{len(names)} chromatic colour(s) ({', '.join(sorted(names))}) on a "
                                         "neutral base reads intentional.")
    else:
        acc.add("too_many_accents", -7 * (len(names) - max_accents),
                f"{len(names)} competing chromatic colours ({', '.join(sorted(names))}).")

    # --- C2 hue relations between chromatic pairs ---------------------------
    for i in range(len(chromatic)):
        for j in range(i + 1, len(chromatic)):
            a, b = chromatic[i], chromatic[j]
            if a.dominant_color.name == b.dominant_color.name:
                continue
            gap = hue_gap(hue(a), hue(b))
            ca, cb = chroma(a), chroma(b)
            if gap < 35:
                acc.add("analogous", +4, f"{a.dominant_color.name} and {b.dominant_color.name} are analogous hues.")
            elif 150 <= gap <= 210:
                if min(ca, cb) > 35:
                    acc.add("complementary_loud", -6, f"Saturated complements ({a.dominant_color.name} vs "
                                                      f"{b.dominant_color.name}) compete for attention.")
                else:
                    acc.add("complementary_muted", +3, f"Muted complementary pairing of {a.dominant_color.name} "
                                                       f"and {b.dominant_color.name}.")
            elif 55 <= gap <= 110 and min(ca, cb) > 30:
                acc.add("hue_clash", -8, f"{a.dominant_color.name} and {b.dominant_color.name} sit at a clashing "
                                         f"hue interval ({gap:.0f}°) at high saturation.")

    # --- C3 near-miss matching (top vs bottom, outer vs bottom) -------------
    pairs = [(outfit.first(Slot.TOP), outfit.first(Slot.BOTTOM)), (outfit.first(Slot.OUTERWEAR), outfit.first(Slot.BOTTOM))]
    for a, b in pairs:
        if a and b:
            d = de(a, b)
            if 5 < d < 12 and abs(lightness(a) - lightness(b)) < 8 and not (lightness(a) < 25 and lightness(b) < 25):
                acc.add("near_miss", -6, f"{a.label()} and {b.label()} are close but not matching — it reads as an "
                                         "accidental mismatch. Go tonal or add clear contrast.")
            elif d <= 5 and lightness(a) > 25:
                acc.add("tonal", +3, f"Tonal {a.label()} and {b.label()} creates a long, quiet column.")

    # --- C4 contrast near the face vs personal contrast --------------------
    face_item = outfit.first(Slot.TOP) or outfit.first(Slot.OUTERWEAR)
    outer = outfit.first(Slot.OUTERWEAR)
    if cp.skin_lab.is_known and face_item:
        skin = np.array(cp.skin_lab.value)
        dl = abs(lightness(face_item) - skin[0]) / 60.0
        target = 0.25 + 0.6 * (cp.contrast_level.value if cp.contrast_level.is_known else 0.5)
        gap_ = abs(min(1.0, dl) - target)
        conf = cp.skin_lab.confidence
        if gap_ < 0.15:
            acc.add("face_contrast_match", +7, f"The {face_item.label()} next to the face matches your "
                                               f"{cp.contrast_label.value or 'natural'} contrast level.", conf)
        elif gap_ > 0.35:
            if min(1.0, dl) < target:
                txt = (f"The {face_item.label()} is too close to your skin in lightness; a "
                       f"{cp.contrast_label.value or 'medium'}-contrast colouring needs more light–dark separation "
                       "near the face.")
            else:
                direction = "lighter" if lightness(face_item) > skin[0] else "darker"
                txt = (f"The {face_item.label()} is much {direction} than ideal against your skin for "
                       f"{cp.contrast_label.value or 'medium'}-contrast colouring.")
            acc.add("face_contrast_mismatch", -6, txt, conf)
        if float(delta_e_2000(np.array(face_item.dominant_color.lab), skin)) < 9:
            acc.add("washout", -8, f"The {face_item.label()} is very close to your skin tone and can wash out the face.",
                    conf)
        if outer and face_item is not outer:
            dl_layers = abs(lightness(outer) - lightness(face_item))
            if dl_layers > 25:
                acc.add("layer_frame", +4, f"The lighter/darker inner {face_item.label()} frames the face against "
                                           f"the {outer.label()}.", conf)

    # --- C5 palette compatibility (face-adjacent items weigh more) ----------
    if cp.palette:
        tot, wsum = 0.0, 0.0
        for g in main:
            s = cp.palette_score(g.dominant_color.name)
            if s is None:
                continue
            k = 0.7 if g.slot in (Slot.TOP, Slot.OUTERWEAR) else 0.3
            k *= w.get(g.id, 0.1)
            tot += k * (s - 60.0)
            wsum += k
            if g.slot in (Slot.TOP, Slot.OUTERWEAR):
                tier = next((p.tier for p in cp.palette if p.name == g.dominant_color.name), None)
                if tier == "high":
                    acc.add("palette_high", +3, f"{g.dominant_color.name.capitalize()} is a high-compatibility colour "
                                                "in your palette.", cp.undertone.confidence or 0.5)
                elif tier == "low":
                    acc.add("palette_low", -5, f"{g.dominant_color.name.capitalize()} is lower-compatibility for your "
                                               "colouring when worn near the face.", cp.undertone.confidence or 0.5)
        if wsum:
            acc.add("palette_alignment", 0.25 * tot / wsum, "Overall palette alignment of the outfit colours.",
                    cp.undertone.confidence or 0.5)
    # --- C6 loud accents near the face / large area ----------------------
    for g in chromatic:
        c = chroma(g)
        if c > 45:
            area = w.get(g.id, 0.1)
            near_face = g.slot in (Slot.TOP, Slot.OUTERWEAR)
            pen = (c - 45) / 4 * (1.6 if near_face else 1.0) * (0.6 + 2 * area)
            acc.add("loud_accent", -min(14.0, pen), f"The highly saturated {g.label()} competes with the rest of the "
                                                    f"outfit{' right next to the face' if near_face else ''}.")
    # --- C7 value staircase: stacked light/dark jumps -----------------------
    stack = [x for x in (outfit.first(Slot.OUTERWEAR), outfit.first(Slot.TOP), outfit.first(Slot.BOTTOM),
                         outfit.first(Slot.FOOTWEAR)) if x is not None]
    jumps = sum(abs(lightness(a) - lightness(b)) for a, b in zip(stack, stack[1:])) / 100
    if jumps > 1.25:
        acc.add("contrast_overload", -8 * (jumps - 1.25) / 0.5,
                f"Repeated hard light/dark jumps ({' → '.join(x.dominant_color.name for x in stack)}) fragment the "
                "silhouette.")
    # --- C8 pattern load -----------------------------------------------------
    pats = [g for g in main if g.pattern not in (Pattern.SOLID, Pattern.TEXTURED)]
    if len(pats) >= 2:
        acc.add("pattern_clash", -7, f"Two patterned pieces ({', '.join(g.label() for g in pats)}) compete.")
    conf = cp.skin_lab.confidence if cp.skin_lab.is_known else 0.6
    return acc.result(conf)


# =========================================================================== #
# STYLE (aesthetic prototype match)
# =========================================================================== #
def score_style(outfit: Outfit, proto: AestheticPrototype) -> DimensionScore:
    acc = _Acc("style", 36.0)
    f = extract(outfit)
    w = area_weights(outfit)
    lo, hi = proto.formality
    if lo <= f.mean_formality <= hi:
        acc.add("formality_band", +12, f"Formality {f.mean_formality:.1f}/5 sits inside the {proto.label} band.")
    else:
        d = (lo - f.mean_formality) if f.mean_formality < lo else (f.mean_formality - hi)
        acc.add("formality_off", -14 * d, f"Formality {f.mean_formality:.1f}/5 is outside the {proto.label} band "
                                          f"({lo}–{hi}).")
    fit_aff = sum(w[g.id] * proto.fit_affinity.get(g.fit, 0) for g in outfit.items if g.slot != Slot.ACCESSORY)
    acc.add("fit_affinity", 10 * fit_aff, f"Fits align with {proto.label} proportions." if fit_aff > 0
            else f"Fits work against {proto.label} proportions.")
    nd = f.neutral_share - proto.neutral_share
    acc.add("neutral_share", 8 - 20 * abs(nd), f"Neutral share {f.neutral_share:.0%} vs {proto.neutral_share:.0%} "
                                               f"typical for {proto.label}.")
    if f.accent_count > proto.max_accents:
        acc.add("accent_budget", -6 * (f.accent_count - proto.max_accents),
                f"{f.accent_count} accent colours exceed the {proto.label} budget of {proto.max_accents}.")
    acc.add("chroma_level", 6 - 0.35 * abs(f.mean_chroma - proto.chroma_target),
            f"Colour intensity {'fits' if abs(f.mean_chroma - proto.chroma_target) < 10 else 'departs from'} "
            f"{proto.label}.")
    acc.add("internal_contrast", 6 - 18 * abs(f.lightness_spread - proto.contrast_target),
            f"Light–dark spread {f.lightness_spread:.2f} vs target {proto.contrast_target:.2f}.")
    peak = max((chroma(g) for g in outfit.items if g.slot != Slot.ACCESSORY), default=0.0)
    if peak > proto.chroma_target + 25:
        acc.add("peak_chroma", -(peak - proto.chroma_target - 25) / 2.5,
                f"The most saturated piece is far louder than {proto.label} usually allows.")
    if f.pattern_count:
        acc.add("pattern_tolerance", (proto.pattern_tolerance - 0.4) * 12 * f.pattern_count,
                f"{f.pattern_count} patterned piece(s) — {proto.label} is "
                f"{'pattern-friendly' if proto.pattern_tolerance > 0.4 else 'solid-led'}.")
    acc.add("structure", 6 - 14 * abs(f.structure - proto.structure_target),
            f"Structure {f.structure:.2f} vs {proto.structure_target:.2f} for {proto.label}.")
    main = [g for g in outfit.items if g.slot != Slot.ACCESSORY]
    native = [g for g in main if proto.key in spec(g.subcategory).aesthetics or proto.key in g.aesthetics]
    share = len(native) / max(1, len(main))
    acc.add("native_pieces", 20 * share - 6, f"{len(native)}/{len(main)} pieces are native to {proto.label}"
            + (f" ({', '.join(g.label() for g in native[:3])})." if native else "."))
    if proto.families:
        fam = sum(w[g.id] for g in outfit.items if g.dominant_color.family in proto.families)
        acc.add("colour_families", 8 * fam - 3, f"{fam:.0%} of the colour area is in {proto.label}'s families.")
    return acc.result()


# =========================================================================== #
# OCCASION
# =========================================================================== #
def score_occasion(outfit: Outfit, occasion_key: str | None) -> DimensionScore:
    acc = _Acc("occasion", 70.0)
    if not occasion_key or occasion_key not in OCCASIONS:
        acc.add("no_occasion", 0, "No occasion selected — neutral occasion score.")
        return acc.result(0.5)
    occ = OCCASIONS[occasion_key]
    f = extract(outfit)
    lo, hi = occ.formality
    if lo <= f.mean_formality <= hi:
        acc.add("occasion_band", +15, f"Formality {f.mean_formality:.1f}/5 is right for {occ.label.lower()} "
                                      f"({lo}–{hi}).")
    else:
        d = (lo - f.mean_formality) if f.mean_formality < lo else (f.mean_formality - hi)
        acc.add("occasion_off", -22 * d, f"Formality {f.mean_formality:.1f}/5 is {'too casual' if f.mean_formality < lo else 'too formal'} "
                                         f"for {occ.label.lower()} ({lo}–{hi}).")
    if f.formality_spread > occ.max_formality_spread:
        acc.add("formality_spread", -6 * (f.formality_spread - occ.max_formality_spread),
                f"Pieces span {f.formality_spread:.1f} formality levels — mixed signals for {occ.label.lower()}.")
    bad = [g for g in outfit.items if g.subcategory in occ.disallowed_subcategories]
    for g in bad:
        acc.add("disallowed_piece", -30, f"{g.label().capitalize()} is not appropriate for {occ.label.lower()}.")
    return acc.result()


# =========================================================================== #
# WEATHER (season + comfort)
# =========================================================================== #
def score_weather(outfit: Outfit, weather: WeatherContext | None, season: str | None) -> tuple[DimensionScore, DimensionScore | None]:
    acc = _Acc("weather", 75.0)
    if season:
        off = [g for g in outfit.items if g.seasons and season not in g.seasons and g.slot != Slot.ACCESSORY]
        if off:
            acc.add("off_season", -7 * len(off), f"{', '.join(g.label() for g in off)} is out of season for {season}.")
        else:
            acc.add("in_season", +5, f"All pieces suit {season}.")
    comfort = None
    if weather is not None:
        comfort = comfort_score(outfit, weather)
        acc.add("comfort_blend", 0.5 * (comfort.score - 75), "Thermal and weather practicality (see comfort score).")
        acc.ev.extend(comfort.evidence)
        return acc.result(), comfort
    acc.add("no_weather", 0, "No live weather — weather score uses season only.")
    return acc.result(0.5), None


# =========================================================================== #
# WARDROBE
# =========================================================================== #
def score_wardrobe(outfit: Outfit) -> DimensionScore:
    acc = _Acc("wardrobe", 0.0)
    main = outfit.items
    owned = [g for g in main if g.owned]
    frac = len(owned) / max(1, len(main))
    missing = [g for g in main if not g.owned]
    acc.add("owned_fraction", 100 * frac, f"{len(owned)}/{len(main)} pieces are already in your wardrobe."
            + (f" Missing: {', '.join(g.label() for g in missing)}." if missing else ""))
    return acc.result()
