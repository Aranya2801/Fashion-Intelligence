# Model Card — ARANYA components

ARANYA is a system of components, not one model. This card documents each one: what it does, how it was built, known limitations and intended use.

## Intended use

Personal styling decision support for an adult who has chosen to build a profile. **Not** for: body assessment, health, weight or attractiveness judgements; identity inference; ranking people; any use on photos of someone who has not consented.

## 1. Body proportion estimator (`ai/vision/body.py`)

* **Inputs**: front (required), side, back full-length photos; optional height and measurements.
* **Method**: MediaPipe Pose Landmarker (BlazePose GHUM, Apache-2.0) landmarks + person mask; silhouette run-length breadths; joint-length leg:torso ratio; inverse-variance multi-view fusion.
* **Outputs**: shoulder:hip, shoulder:waist, leg:torso ratios; frame / shoulder structure / torso length categories — each with confidence and uncertainty note.
* **Not estimated, by design**: weight, BMI, body fat, posture pathologies, any health attribute.
* **Known limitations**: loose clothing inflates breadths; arms close to the torso inflate waist/hip (detected and penalised); lens distortion at short distances; pose model accuracy varies with body types and skin tones under-represented in its training data. Reference bands are approximate and used only to describe, never to judge.
* **Validation**: geometry unit-tested on synthetic landmark/mask fixtures with known ratios. Real-photo accuracy against tape measurements is part of the planned study (RESEARCH.md §6).

## 2. Personal colour engine (`ai/vision/personal_color.py`)

* **Method**: Haar face detection; Shades-of-Grey (p=6) illuminant estimate on non-face pixels; YCrCb skin gate (widened for deeper tones); trimmed CIELAB median; ITA°; hue-angle undertone heuristic; hair-skin ΔL\* contrast; palette scoring (temperature · value · chroma · wash-out).
* **Validation**: CIEDE2000 matches Sharma et al. (2005) test data to 1e-4; white balance tested on synthetic casts.
* **Known limitations**: mixed lighting, makeup, filters and strong camera processing shift readings; undertone and personal palettes are **stylist constructs** without strong scientific validation; the Haar detector has lower recall for non-frontal faces and may perform unevenly across skin tones; eye colour is reported only when the eye region is large enough and never with high confidence. Depth categories use neutral names; no ethnicity is inferred or stored.

## 3. Garment vision (`ai/vision/garment_color.py`, `garment_vision.py`)

* **Measured** (deterministic): foreground mask, dominant/secondary colours (CIELAB, nearest named colour, ΔE00), pattern evidence.
* **Perceived** (Claude, configurable model, default `claude-sonnet-5-5`): subcategory, material, texture, fit, silhouette, length, collar, sleeve, aesthetics — enum-constrained, with self-reported confidences shrunk ×0.85.
* **Limitations**: LLM confidences are uncalibrated until enough user corrections accumulate (logged in `garment_attributes`); fit is hard to judge on a hanger or flat-lay; fibre content is rarely visible (reported as uncertain). Without an API key, ARANYA asks the user for the garment type.

## 4. Compatibility scorer (`ai/ranking/*`)

* Transparent additive rule model over 7 dimensions; every rule documented in `docs/methodology/scoring.md`; confidence-aware weighting.
* **Limitations**: rules encode mainstream Western menswear conventions; they will disagree with some cultures, subcultures and individuals. The preference model and per-request weights exist to correct for this. Scores are decision support, not truth.

## 5. Preference model (`ai/personalization/preference_model.py`)

* Bayesian online probit regression (AdPredictor / ADF), priors from declared style.
* **Simulation results**: NDCG@5 improves from 0.63 to ~0.78 over 12 feedback rounds; over-confident at high P(like) (ECE 0.145). See RESEARCH.md §5.
* **Limitations**: linear in hand-designed features; cold start relies on declared preferences.

## 6. Stylist agent (`backend/app/services/stylist.py`)

* Claude (default `claude-opus-5-5`) with tool use over ARANYA engines; system prompt forbids inventing outfits/scores and comments on weight, health or attractiveness.
* **Limitations**: language quality depends on the model; all factual content (items, scores) comes from tools and is persisted for audit.

## 7. Comfort model (`ai/context/comfort.py`)

* McCullough ensemble insulation vs. an IREQ-like requirement on apparent temperature; humidity, rain and wind modifiers.
* **Limitations**: simplified; for ranking only, not for safety in extreme conditions.

## 8. v0.2 components

* **Learned weights (LTR)** — per-user, prior-anchored; active after 10 preference pairs; never overrides weights passed explicitly in a request.
* **P(like) calibration** — probit recalibration fitted on the user's own ratings; used for displayed probabilities, not for ranking (ranking on calibrated values lowered NDCG in exp 011).
* **Neural compatibility** — trained on Polyvore Outfits (fashion e-commerce, mostly women's and Western styling, 2017); domain shift to one man's wardrobe is large, hence confidence 0.6 and weight 0.10. No checkpoint ships with the repo; Polyvore results are not yet measured.
* **Human parsing (SegFormer, ATR labels)** — trained on ATR; accuracy varies with pose, occlusion, layering and garment types under-represented in ATR (e.g. kurtas, dhotis); regions are confidence-weighted and always user-confirmable.
* **CLIP verification** — inherits CLIP's web-data biases; used only to adjust confidence, never to assert an attribute on its own.
* **Faithfulness checker** — high recall on templated defects; paraphrased hallucinations ("a burgundy knit" when only "oxblood sweater" exists) can evade lexical matching.
