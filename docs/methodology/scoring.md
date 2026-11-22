# Scoring methodology

This document is the specification of every number ARANYA shows. Source of truth: `ai/ranking/scorers.py`, `ai/ranking/ranker.py`, `ai/context/comfort.py`, `ai/personalization/preference_model.py`. The rule table below is **extracted from the source code** so it cannot drift.

## 1. Dimension scores

Each dimension is an additive rule model

    S_d = clamp( base_d + Σ_i effect_i · c_i , 0, 100 )

| Dimension | Base | Confidence c_d | Inputs |
|---|---|---|---|
| Body | 75 | mean confidence of known physical categories; 0.2 if none | Physical profile, garment structure/fit/length, lightness |
| Colour | 72 | skin-colour confidence (0.6 if no colour profile) | Colour profile, garment CIELAB |
| Style | 36 | 1.0 | Aesthetic prototype vs outfit features |
| Occasion | 70 | 1.0 (0.5 if no occasion selected) | Occasion band, spread, banned pieces |
| Weather | 75 | 1.0 (0.5 without live weather) | Season, comfort score |
| Preference | 100·P(like) | posterior certainty | Learned preference model |
| Wardrobe | 0 + 100·owned fraction | 1.0 | Ownership |

`c_i` is the confidence of the profile attribute a rule depends on, so a rule driven by an uncertain estimate moves the score less.

## 2. Overall score

    Overall = Σ_d w_d (½ + ½ c_d) S_d  /  Σ_d w_d (½ + ½ c_d)

Default weights: body 0.25 · colour 0.20 · style 0.20 · occasion 0.15 · weather 0.10 · preference 0.10 · wardrobe 0.00. Weights are configurable per request (`weights` in `/recommendations/style`). A "never recommend" violation caps Overall at 15.

* **Style score** — same formula restricted to body, colour, style, occasion, preference.
* **Comfort score** — §4, reported separately.
* **Verdict** — "Visually excellent, but not recommended for today's weather" when style ≥ 80 and comfort < 55; otherwise thresholds 85 / 72 / 60 on the style score.

## 3. Rules

| Dimension | Rule id | Effect (score points, before × confidence) |
|---|---|---|
| body | `body_unknown` | `0` |
| body | `leg_line_continuity` | `+9` |
| body | `leg_line_break` | `-9` |
| body | `outer_length_long_torso` | `-5` |
| body | `outer_length_short` | `+5` |
| body | `long_coat_long_legs` | `+6` |
| body | `contrast_break_ok` | `+3` |
| body | `structure_adds_shape` | `+7` |
| body | `taper_silhouette` | `+4` |
| body | `v_taper_fit` | `+6` |
| body | `v_taper_hidden` | `-6` |
| body | `top_heavy` | `-4` |
| body | `shoulder_emphasis` | `+8` |
| body | `dark_lower` | `+4` |
| body | `slim_lower_dominant` | `-5` |
| body | `narrow_structured` | `+5` |
| body | `narrow_oversized` | `-7` |
| body | `broad_slim_blazer` | `-3` |
| body | `double_volume` | `-6` |
| color | `neutral_base` | `+6` |
| color | `controlled_accent` | `+5` |
| color | `too_many_accents` | `-7 * (len(names) - max_accents)` |
| color | `analogous` | `+4` |
| color | `complementary_loud` | `-6` |
| color | `complementary_muted` | `+3` |
| color | `hue_clash` | `-8` |
| color | `near_miss` | `-6` |
| color | `tonal` | `+3` |
| color | `face_contrast_match` | `+7` |
| color | `face_contrast_mismatch` | `-6` |
| color | `washout` | `-8` |
| color | `layer_frame` | `+4` |
| color | `palette_high` | `+3` |
| color | `palette_low` | `-5` |
| color | `palette_alignment` | `0.25 * tot / wsum` |
| color | `loud_accent` | `-min(14, (C*−45)/4 · face·area)` |
| color | `contrast_overload` | `-8 * (jumps - 1.25) / 0.5` |
| color | `pattern_clash` | `-7` |
| style | `formality_band` | `+12` |
| style | `formality_off` | `-14 * d` |
| style | `fit_affinity` | `10 * fit_aff` |
| style | `neutral_share` | `8 - 20 * abs(nd)` |
| style | `accent_budget` | `-6 * (f.accent_count - proto.max_accents)` |
| style | `chroma_level` | `6 - 0.35 * abs(f.mean_chroma - proto.chroma_target)` |
| style | `internal_contrast` | `6 - 18 * abs(f.lightness_spread - proto.contrast_target)` |
| style | `peak_chroma` | `-(peak - proto.chroma_target - 25) / 2.5` |
| style | `pattern_tolerance` | `(proto.pattern_tolerance - 0.4) * 12 * f.pattern_count` |
| style | `structure` | `6 - 14 * abs(f.structure - proto.structure_target)` |
| style | `native_pieces` | `20 * share - 6` |
| style | `colour_families` | `8 * fam - 3` |
| occasion | `no_occasion` | `0` |
| occasion | `occasion_band` | `+15` |
| occasion | `occasion_off` | `-22 * d` |
| occasion | `formality_spread` | `-6 * (f.formality_spread - occ.max_formality_spread)` |
| occasion | `disallowed_piece` | `-30` |
| weather | `off_season` | `-7 * len(off)` |
| weather | `in_season` | `+5` |
| weather | `comfort_blend` | `0.5 * (comfort.score - 75)` |
| weather | `no_weather` | `0` |
| wardrobe | `owned_fraction` | `100 * frac` |
| comfort | `rain_no_layer` | `-6` |
| comfort | `wind_exposure` | `-6` |

### Feature definitions (`ai/ranking/features.py`)

* **Area weights** — share of a full-length view: outer 0.36, top 0.24 (0.14 under an outer layer, 0.53 without one), bottom 0.30, footwear 0.07, accessory 0.03; normalised.
* **Neutral** — named colour flagged neutral (black, greys, whites, creams, stone, taupe, navy, midnight) or chroma < 12.
* **Accent count** — distinct chromatic colour names on non-accessory items.
* **Lightness spread** — (max L\* − min L\*)/100 over main items.
* **Structure** — mean taxonomy structure (0 soft … 1 tailored).
* **Upper/lower visual weight** — Σ area × garment visual weight (form weight 60 % + colour weight 40 %, colour weight = 0.65(1 − L\*/100) + 0.35·min(1, C\*/60)).

## 4. Comfort

    I_cl  = 0.835 Σ clo_i + 0.161                      (ensemble insulation)
    I_req = clamp((27 − T_apparent)/10, 0.30, 3.0)     (IREQ-like neutral requirement, walking)
    S     = 100 · exp(−((I_cl − I_req)/σ)²),  σ = 0.45 over-dressed, 0.35 under-dressed
    − humidity penalty (RH > 65 % and T > 24 °C: 6 per non-breathable material, −2 per breathable, capped)
    − 12 per water-sensitive piece when rain is likely (≥ 0.3 mm or ≥ 50 %)
    − 6 if rain and no outer layer below 22 °C;  − 6 for wind > 30 km/h with I_cl < 0.7

Garment clo values are taxonomy priors adjusted by material (wool ×1.25, linen ×0.7, down ×1.6 …).

## 5. Preference probability

AdPredictor (Graepel et al., 2010). For active features F(o): s = Σ μ_f, v = β² + Σ σ_f², P(like) = Φ(s/√v). Update for label y ∈ {±1}: t = y s/√v, ν = φ(t)/Φ(t), ω = ν(ν + t);
μ_f ← μ_f + y σ_f²/√v · ν;  σ_f² ← σ_f² (1 − σ_f²/v · ω). Hyper-parameters β = 1, σ₀² = 0.6. Priors: +0.35 declared aesthetic, +0.25 preferred colour, −0.6 avoided colour, +0.2 preferred fit, −0.7 avoided fit, +0.25 preferred footwear.

## 6. Aesthetic compatibility (Style Explorer)

For each aesthetic the generator finds its best outfit (wardrobe + catalogue); compatibility = 0.35 body + 0.30 colour + 0.35 style + 8 (if declared) + 10 μ(aes) (learned), capped at 100.

## 7. Why these are not "scientific" scores

The rules are a formalisation of widely taught menswear principles (proportion balancing, controlled contrast, accent budgets, formality matching). They are **transparent and testable**, not validated measures of beauty. RESEARCH.md §5.3 shows that when a user's taste ignores these principles, the body and colour modules stop helping — and the preference model takes over.
