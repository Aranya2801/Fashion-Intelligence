# ARANYA: An Explainable, Body-Aware, Colour-Aware, Context-Aware and Preference-Adaptive System for Personalized Outfit Recommendation

*Research document · v0.2 · ARANYA Fashion Intelligence*

---

## Abstract

Generic outfit recommenders learn what is compatible *on average* — which garments co-occur in curated looks — and then return the same advice to every person. We describe **ARANYA**, a multimodal system that first builds a persistent, uncertainty-aware **Personal Fashion DNA** of one person (proportions from pose and segmentation, colouring from illuminant-corrected CIELAB skin and hair measurements, declared style, context and a learned preference model), and then ranks outfits built around a single uploaded garment with a transparent, additive **explainable compatibility score** over seven (optionally eight) dimensions. Every rule that fires emits grounded evidence, so each look comes with a "why this works" and every user-proposed outfit with a "why not?" counterfactual. Preferences are learned online with a Bayesian probit model (Assumed Density Filtering), kept strictly separate from physical attributes. In a paired ablation on 40 synthetic users with noisy observed profiles, each component improved NDCG@5 over a generic-rules baseline (0.468 → 0.714 with feedback learning). v0.2 adds per-user learning-to-rank over the explainable dimensions (→ 0.730), probit calibration that lowers the ECE of P(like) from 0.153 to 0.090 without changing the ranking, a type-aware neural compatibility model, human-parsing and CLIP-verified garment perception, and a plan–act–critique stylist agent with cross-session memory whose deterministic faithfulness checker catches all templated defect types in our benchmark. A robustness study with users who ignore stylist rules shows the body and colour modules then add nothing, while preference learning still recovers hidden taste. We also report what did not work: exploration (Thompson, UCB) gave no gain within 12 rounds, and personalisation steadily reduces list diversity.

## 1. Problem

Fashion recommendation research has mostly optimised *compatibility* (does item A go with item B?) learned from large outfit corpora (e.g. Polyvore-style datasets, Han et al. 2017; Vasileva et al. 2018) or *popularity/collaborative signals*. Three gaps make these systems weak personal advisors:

1. **They do not represent the wearer.** Proportions and colouring — the two inputs a human stylist checks first — are absent, so "a black jacket goes well with a white shirt" is said to everyone.
2. **They are not explainable at the level a person can act on.** Embedding distances do not say *which* piece to change.
3. **They conflate stable traits with taste.** Feedback such as "I dislike oversized" is a preference, not a body fact; mixing the two corrupts both.

## 2. Hypothesis

> **H1.** Combining a personal body representation, a personal colour representation, declared style, context and an online preference model improves the ranking of outfits for that person compared with generic compatibility rules.
>
> **H2.** The improvement from body/colour modules depends on how much the person's taste agrees with established stylist principles; the improvement from preference learning does not.
>
> **H3.** The system can stay explainable (every score decomposes into documented, grounded rules) without sacrificing ranking quality relative to the same features used opaquely.

H3 is a design constraint we enforce rather than test here; H1 and H2 are evaluated in §5.

## 3. System

### 3.1 Personal Fashion DNA

| Sub-profile | Content | Written by | Never written by |
|---|---|---|---|
| A. Physical | shoulder:hip, shoulder:waist, leg:torso ratios; frame, shoulder structure, torso length; height & optional measurements | onboarding CV, user corrections | feedback |
| B. Colour | skin L\*a\*b\*, ITA°, depth, undertone, hair, eyes (if reliable), contrast; palette (high/medium/low) | colour engine, user corrections | feedback |
| C. Style (declared) | aesthetics, fits, avoid-fits, colours, avoid-colours, footwear, formality range | user, NL preference parser | CV |
| D. Wardrobe | garments with per-attribute value/confidence/source | garment vision + user | — |
| E. Context | city/coordinates, climate, occasions | user | — |
| F. Learned preferences | Gaussian weights over outfit features | feedback only | CV |

Every inferred field is an `Inferred[T] = (value, confidence, source, uncertainty_note, needs_confirmation)`. A user value has confidence 1 and is never overwritten by re-analysis (unit-tested).

### 3.2 Body analysis

MediaPipe Pose Landmarker (BlazePose GHUM) provides 33 landmarks and a person mask. Silhouette breadth at deltoid, waist and hip rows is the length of the contiguous foreground run containing the body midline (so a separated arm is excluded). The leg:torso ratio uses joint lengths. Per-measurement confidence is the product of landmark visibility, frontality (shoulder depth difference and tilt), image quality, a mask factor, and an arm-overlap penalty; multi-view estimates are fused by inverse-variance weighting with an agreement bonus/penalty. Categorical summaries (frame, shoulder structure, torso length) are derived from reference bands and inherit the confidence of their inputs. No weight, body-fat, BMI or health inference is made.

### 3.3 Colour intelligence

1. Face localisation (OpenCV Haar cascade, bundled).
2. **Illuminant estimation with Shades-of-Grey** (Minkowski p = 6; Finlayson & Trezzi 2004) on *non-face* pixels, von Kries correction in linear RGB.
3. Skin sampling on cheek and forehead patches with a widened YCrCb gate, trimmed (10–90 % L\*) median in CIELAB.
4. **ITA°** = atan((L\* − 50)/b\*) for depth (Chardon et al. 1991; Del Bino et al. 2006 classes, renamed to neutral terms).
5. **Undertone** from the hue angle h_ab of skin (pink-leaning → cool, golden → warm, high h with low a\* → olive), with confidence decreasing near class boundaries.
6. Contrast = |ΔL\*(hair, skin)| / 60.
7. **Palette scoring**: for each of 52 named menswear colours, S = 0.50·T + 0.30·V + 0.20·C − W, where T is temperature alignment with undertone, V the match between the colour's lightness contrast against skin and the person's contrast level, C chroma match to a personal chroma level (neutrals held constant), and W a wash-out penalty when ΔE00(colour, skin) < 12. Tiers: ≥70 high, ≥55 medium, else low.

Steps 1–4 are standard colour science (CIEDE2000 implementation verified against Sharma et al. 2005 test pairs to 1e-4). Steps 5–7 operationalise stylist colour theory and are *heuristics*; the UI says so and lets the user re-tier any colour.

### 3.4 Garment vision

Colour is **measured**, not guessed: foreground by border-colour distance (uniform backdrops) or GrabCut, optional white reference from a light neutral background, k-means (k = 5) in CIELAB with CIEDE2000 cluster merging, nearest named colour. Pattern evidence comes from the number of significant clusters, edge density and the gradient-orientation histogram (one dominant orientation → stripe; two orthogonal peaks → check). Open-vocabulary attributes (subcategory, material, texture, fit, silhouette, collar, sleeve, aesthetics) come from Claude via forced tool use with an enum schema and self-reported confidences, shrunk by 0.85 because they are uncalibrated. Anything below 0.60 is flagged for confirmation; without a vision model the system asks the user for the garment type instead of inventing one.

### 3.5 Knowledge layer

A taxonomy of 58 menswear subcategories with formality (1–5), ISO 9920-style clo insulation, structural rigidity, form visual weight, native aesthetics, seasons and water sensitivity; 16 aesthetic prototypes in an interpretable attribute space (formality band, fit affinities, neutral share, accent budget, chroma and contrast targets, pattern tolerance, structure, colour families); 14 occasions with formality bands, spread limits and disallowed pieces.

### 3.6 Explainable compatibility score

    Overall = Σ_d w_d · (½ + ½·c_d) · S_d  /  Σ_d w_d · (½ + ½·c_d)

with dimensions d ∈ {body, colour, style, occasion, weather, preference, wardrobe}, default weights 25/20/20/15/10/10/0 (configurable per request) and c_d the dimension's confidence — an un-analysed profile contributes less rather than pretending to be known. Each S_d = clamp(base + Σ_i effect_i · c_i) over documented rules (`docs/methodology/scoring.md`). **Style score** (aesthetic quality) and **comfort score** are reported separately; comfort uses McCullough's ensemble insulation I_cl = 0.835 Σ I_clu + 0.161 against an IREQ-style requirement fitted to apparent temperature, plus humidity, rain-sensitivity and wind modifiers. This produces verdicts such as *"Visually excellent, but not recommended for today's weather."*

### 3.7 Generation, diversity and counterfactuals

Outfits around the anchor are found by **beam search** over slots (outer layer and accessory optional) with unary pre-filtering (hard "never" constraints, explicit avoid-fits/colours, occasion bans, season and temperature). **Wardrobe-first**: each non-owned catalogue piece costs a fixed margin, so it is proposed only when it beats the best owned alternative by that margin. Look roles (Best Overall, Minimal, Smart Casual, Street, Experimental) are filled by **Maximal Marginal Relevance** (Carbonell & Goldstein 1998) over a structural outfit similarity; the Experimental role maximises preference-model uncertainty (UCB) above a quality floor. **Why not?** performs greedy minimal-edit local search over single-slot substitutions and reports the swaps and score change. **Gap analysis** ranks missing catalogue pieces by marginal coverage — the number of new outfits above a threshold they unlock.

### 3.8 Preference learning

AdPredictor-style Bayesian online probit regression (Graepel et al. 2010) over sparse interpretable features (subcategory, colour, slot-family, slot-fit, pattern, material, formality bucket, neutral share, accent count, colour and silhouette pairings, aesthetic). Priors come from the declared style profile. ❤️ = two positive updates, 👍 = one, 👎 = one negative, ❌ = two negative plus a hard constraint. The model exposes P(like), its predictive variance (used for exploration) and per-feature contributions (used for explanations).

### 3.9 v0.2 — learning-to-rank and calibration

Per-user dimension weights w_d = softplus(θ_d) are learned online with a pairwise logistic (RankNet) loss on preference pairs from each recommendation set (love ≻ like ≻ unrated ≻ dislike), anchored to the default weights by a Gaussian prior (`ai/ranking/ltr.py`). The overall score keeps its additive, explainable form; only the weights become personal. P(like) is recalibrated as Φ(a·z + b) by penalised Fisher scoring on the user's logged ratings (`ai/personalization/calibration.py`). Thompson sampling and UCB exploration over the preference posterior are evaluated as alternatives to greedy selection.

### 3.10 v0.2 — neural compatibility

A type-aware compatibility network (Vasileva et al. 2018) in PyTorch, using only inputs shared by Polyvore and ARANYA (hashed title text, CIELAB colour from ARANYA's own pipeline, slot). Trained with a triplet margin loss; evaluated with compatibility AUC and FITB; exposed as an optional 8th dimension with pairwise evidence (`ai/compat/`). The real Polyvore dataset was not available in the build environment: the pipeline is verified on a test fixture only, and no Polyvore numbers are claimed.

### 3.11 v0.2 — deeper vision

SegFormer human parsing turns a photo of the user wearing an outfit into per-garment masks, each analysed with the same colour pipeline and sent cropped to the perception model. CLIP zero-shot distributions are fused with LLM attributes as a product of experts, and per-attribute isotonic maps fitted on the correction log turn self-reported confidences into empirical ones (`ai/vision/parsing.py`, `verification.py`).

### 3.12 v0.2 — agentic stylist

Plan → act → critique → revise: a structured plan (intent, occasion, constraints, tool steps), the tool loop over ARANYA engines, a deterministic faithfulness checker (item, score, profile and evidence grounding plus a safety rule), and a single revision when the checker finds problems. A typed, expiring cross-session memory (events, preferences, feedback, wardrobe changes) is retrieved by BM25 relevance + recency (`ai/agent/`).

## 4. Evaluation design

Real taste data for a single person cannot be fabricated, so the offline study uses a **synthetic-user simulator** whose assumptions are explicit (`experiments/simulator.py`):

    U(o) = α · R_true(o) + (1 − α) · T(o) + ε

* R_true — body + colour rules evaluated on the user's **true** profile; the system only sees an **observed** profile with CIELAB noise (σ = 3), undertone flipped with p = 0.2 and body categories wrong with p = 0.2.
* T — idiosyncratic taste: an affinity for a hidden true aesthetic plus sparse random weights over colours, fit and subcategories that no rule encodes.
* α ~ U(0.2, 0.7) in the main study; α = 0 in the robustness study.

Each user has a random 20-piece wardrobe drawn from the catalogue. Per round the system ranks 30 random wardrobe outfits (progressive validation: metrics are computed *before* the round's feedback). The feedback arm shows its top 5 and receives love/like/dislike from noisy utility thresholds (85th/60th/40th percentiles of the user's own utility distribution). All arms see identical users, candidate sets and noise (paired design); p-values are one-sided paired bootstraps over users.

**Metrics.** NDCG@5 (graded relevance = utility rescaled within set); pairwise preference agreement; top-look percentile (percentile of the best generated look's true utility among 200 random outfits); intra-list diversity (ILD, 1 − mean structural similarity among the 5 looks); owned share and wardrobe utilisation (distinct owned items used / wardrobe size) of generated looks; consistency (Kendall τ of rankings under a small skin-colour perturbation); expected calibration error (ECE) of P(like).

## 5. Results

<!-- RESULTS:START (generated by scripts/render_results.py — do not edit by hand) -->
40 users · 12 rounds · 30 candidates per round · seed 7 · 566.5 s on 2 CPU cores. Mean ± 95 % CI over users; p-values are one-sided paired bootstraps against the row above.

### 5.1 Main ablation (α ∈ [0.2, 0.7])

| Exp | Arm | NDCG@5 | NDCG@5 (last 3 rounds) | Pref. agreement | Top-look percentile | p (vs previous row) |
|---|---|---|---|---|---|---|
| 000 | Baseline LLM recommendation (Claude, no structured profile) | — | — | — | — | needs API key |
| 001 | Generic stylist rules (no personal profile) | 0.468 ± 0.035 | 0.453 ± 0.038 | 0.495 ± 0.025 | 0.526 ± 0.068 | — |
| 002 | + colour profile | 0.503 ± 0.037 | 0.494 ± 0.044 | 0.517 ± 0.028 | 0.589 ± 0.078 | < 0.001 |
| 003 | + body compatibility | 0.560 ± 0.046 | 0.549 ± 0.054 | 0.548 ± 0.030 | 0.602 ± 0.065 | < 0.001 |
| 004 | + wardrobe-first retrieval | 0.560 ± 0.046 | 0.549 ± 0.054 | 0.548 ± 0.030 | 0.635 ± 0.062 | 1.000 |
| 005 | + personalised ranking (declared aesthetics + priors) | 0.626 ± 0.047 | 0.621 ± 0.050 | 0.585 ± 0.027 | 0.670 ± 0.063 | < 0.001 |
| 006 | + feedback-aware ranking (online Bayesian preference model) | 0.714 ± 0.035 | 0.763 ± 0.032 | 0.648 ± 0.022 | 0.841 ± 0.042 | < 0.001 |

![Ablation](experiments/results/ablation.png)

### 5.2 Generation quality and wardrobe use

| Exp | Arm | Diversity (ILD) | Owned share | Wardrobe utilisation | Consistency τ |
|---|---|---|---|---|---|
| 000 | Baseline LLM recommendation (Claude, no structured profile) | — | — | — | — |
| 001 | Generic stylist rules (no personal profile) | 0.943 ± 0.005 | 0.372 ± 0.019 | 0.371 ± 0.028 | 1.000 ± 0.000 |
| 002 | + colour profile | 0.916 ± 0.008 | 0.370 ± 0.017 | 0.362 ± 0.023 | 0.970 ± 0.016 |
| 003 | + body compatibility | 0.906 ± 0.008 | 0.375 ± 0.017 | 0.354 ± 0.023 | 0.974 ± 0.013 |
| 004 | + wardrobe-first retrieval | 0.838 ± 0.013 | 0.931 ± 0.016 | 0.689 ± 0.020 | 0.974 ± 0.013 |
| 005 | + personalised ranking (declared aesthetics + priors) | 0.815 ± 0.014 | 0.941 ± 0.016 | 0.693 ± 0.028 | 0.978 ± 0.011 |
| 006 | + feedback-aware ranking (online Bayesian preference model) | 0.713 ± 0.024 | 0.969 ± 0.013 | 0.609 ± 0.026 | 0.980 ± 0.010 |

Consistency is trivially 1.0 for exp 001, which has no colour profile to perturb.

### 5.3 Robustness: users who ignore stylist rules (α = 0)

| Exp | Arm | NDCG@5 | NDCG@5 (last 3 rounds) | Pref. agreement | p (vs previous row) |
|---|---|---|---|---|---|
| 000 | Baseline LLM recommendation (Claude, no structured profile) | — | — | — | needs API key |
| 001 | Generic stylist rules (no personal profile) | 0.454 ± 0.039 | 0.446 ± 0.046 | 0.473 ± 0.025 | — |
| 002 | + colour profile | 0.452 ± 0.040 | 0.456 ± 0.048 | 0.471 ± 0.028 | 0.609 |
| 003 | + body compatibility | 0.467 ± 0.045 | 0.464 ± 0.052 | 0.479 ± 0.029 | 0.089 |
| 004 | + wardrobe-first retrieval | 0.467 ± 0.045 | 0.464 ± 0.052 | 0.479 ± 0.029 | 1.000 |
| 005 | + personalised ranking (declared aesthetics + priors) | 0.541 ± 0.045 | 0.537 ± 0.047 | 0.520 ± 0.028 | < 0.001 |
| 006 | + feedback-aware ranking (online Bayesian preference model) | 0.667 ± 0.035 | 0.725 ± 0.032 | 0.605 ± 0.023 | < 0.001 |
| 007 | + learned dimension weights (pairwise LTR) | 0.731 ± 0.031 | 0.801 ± 0.048 | 0.660 ± 0.021 | < 0.001 |
| 008 | + probit calibration of P(like) (displayed probability) | 0.731 ± 0.031 | 0.801 ± 0.048 | 0.660 ± 0.021 | 1.000 |
| 009 | + Thompson-sampling exploration | 0.699 ± 0.033 | 0.735 ± 0.050 | 0.645 ± 0.022 | 0.989 |
| 010 | + UCB exploration (comparison) | 0.695 ± 0.035 | 0.731 ± 0.050 | 0.638 ± 0.021 | 0.593 |
| 011 | ablation: rank on calibrated P(like) (rejected) | 0.738 ± 0.028 | 0.827 ± 0.037 | 0.664 ± 0.020 | < 0.001 |

### 5.4 v0.2 — learned weights, calibration and exploration

| Exp | Arm | NDCG@5 | NDCG@5 (last 3) | ECE raw | ECE calibrated | Shown-look pct. | Diversity | p (vs previous row) |
|---|---|---|---|---|---|---|---|---|
| 006 | + feedback-aware ranking (online Bayesian preference model) | 0.714 ± 0.035 | 0.763 ± 0.032 | 0.198 ± 0.017 | 0.198 ± 0.017 | 0.686 ± 0.027 | 0.713 ± 0.024 | < 0.001 |
| 007 | + learned dimension weights (pairwise LTR) | 0.730 ± 0.038 | 0.785 ± 0.043 | 0.191 ± 0.016 | 0.191 ± 0.016 | 0.695 ± 0.028 | 0.617 ± 0.042 | 0.047 |
| 008 | + probit calibration of P(like) (displayed probability) | 0.730 ± 0.038 | 0.785 ± 0.043 | 0.191 ± 0.016 | 0.144 ± 0.012 | 0.695 ± 0.028 | 0.617 ± 0.042 | 1.000 |
| 009 | + Thompson-sampling exploration | 0.716 ± 0.036 | 0.737 ± 0.046 | 0.181 ± 0.014 | 0.149 ± 0.011 | 0.585 ± 0.028 | 0.636 ± 0.040 | 0.845 |
| 010 | + UCB exploration (comparison) | 0.721 ± 0.040 | 0.777 ± 0.045 | 0.189 ± 0.013 | 0.151 ± 0.010 | 0.612 ± 0.033 | 0.622 ± 0.041 | 0.354 |
| 011 | ablation: rank on calibrated P(like) (rejected) | 0.726 ± 0.040 | 0.773 ± 0.043 | 0.185 ± 0.014 | 0.139 ± 0.011 | 0.692 ± 0.029 | 0.608 ± 0.041 | 0.299 |

Learned relative importance in exp 007 (learned share ÷ default share, mean over users): body 1.11×, color 1.01×, style 0.62×, occasion 0.62×, weather 0.56×, preference 2.45×. Pooled ECE of P(like): 0.1499 (raw, exp 006) → 0.0896 (calibrated, exp 008).

![Calibration](experiments/results/calibration.png)

### 5.5 Agent evaluation

| Faithfulness check | Recall on injected defects (n = 60 each) |
|---|---|
| item grounding | 1.00 |
| numeric grounding | 1.00 |
| profile consistency | 1.00 |
| forbidden topic | 1.00 |
| evidence support | 1.00 |
| *false alarms on faithful replies* | 0.000 (n = 60) |

| Natural-language constraint | Generated looks complying |
|---|---|
| avoid oversized | 1.00 (n = 90) |
| never color | 1.00 (n = 90) |
| interview | 1.00 (n = 90) |
<!-- RESULTS:END -->

### 5.6 Findings

1. **H1 supported (in simulation).** Every component adds ranking quality. Personal colour and body representations improve NDCG@5 over generic rules even though the observed profile is noisy (20 % undertone and body-category errors).
2. **Feedback learning gives the largest gain, and it keeps growing.** NDCG@5 for exp 006 rises from 0.63 in round 1 to about 0.76–0.79 by rounds 11–12, while the non-learning arms stay flat.
3. **H2 supported.** With α = 0 the colour and body modules no longer help (see 5.3), while declared preferences and feedback still do. The stylist rules are useful exactly to the extent a person's taste agrees with them, and the learning layer covers the rest.
4. **Wardrobe-first works as intended.** Exp 004 leaves ranking unchanged (it only affects generation), raises the owned share of generated looks from 0.37 to 0.93 and nearly doubles wardrobe utilisation.
5. **v0.2: learned weights help.** Pairwise LTR over the explainable dimensions adds a further gain (NDCG@5 0.714 → 0.730, p ≈ 0.05; last three rounds 0.763 → 0.785). The learned weights shift toward the preference dimension (~2.5× its default share) and away from occasion/weather, which carry no signal in this simulator (no occasion is set). That is the behaviour a correct learner should show. The effect is much larger for users who ignore stylist rules (α = 0: 0.667 → 0.731, p < 0.001). There LTR learns to shrink the body/colour weights that do not apply to these users, which is the strongest evidence that per-user weights adapt the objective to the person.
6. **v0.2: calibration fixes the over-confidence at no ranking cost.** Pooled ECE of P(like) falls from 0.153 to 0.090. Ranking is *identical* to exp 007 because calibration is used for the displayed probability only. Ranking on calibrated values (exp 011) was slightly worse in the main population (0.726 vs 0.730, n.s.) and slightly better at α = 0 (0.738 vs 0.731). Because the evidence is mixed, the conservative choice (display-only) is the default.
7. **v0.2: exploration does not pay off within 12 rounds.** Thompson sampling and UCB do not improve NDCG, and they lower the utility of the looks actually shown (shown-look percentile 0.70 → 0.59 for Thompson). ARANYA therefore keeps greedy selection for the main looks and confines exploration to the single Experimental look.
8. **Costs.** Personalisation narrows the looks: ILD falls from 0.94 for generic rules to 0.71 with feedback and 0.62 with LTR, and wardrobe utilisation falls as preferences concentrate on favourite pieces. A diversity-aware objective (MMR λ tuned per user) is the obvious next step.

*Reproducibility note.* While building v0.2 we found a harness bug: candidate outfits were annotated in place, so later arms saw the aesthetic labels chosen by earlier arms. All arms now get fresh copies (`run_experiments.py`), a repeated arm reproduces its scores exactly, and every number in this document comes from the corrected harness. v0.1 figures changed by ≤ 0.005 NDCG.

### 5.7 Threats to validity

The simulator encodes our own body/colour rules in R_true, so 5.1 shows the system *exploits* profile signal under measurement noise — not that the rules match human taste. The neural compatibility model has not yet been trained on Polyvore here (dataset unavailable in the build environment). The faithfulness benchmark uses templated defects. The LLM baseline (exp 000) is implemented (`experiments/llm_baseline.py`) but was not run because it requires a paid API key. Synthetic wardrobes are drawn from the same catalogue used for suggestions. These are reasons for the user study below, not reasons to trust the numbers more.

## 6. Planned human evaluation

* **Single-subject longitudinal study (N = 1, the primary user).** 8 weeks; each week 10 recommendation sessions; feedback logged with model version; primary outcome: weekly NDCG@5 against end-of-week forced-choice rankings; secondary: wear-logging ("did you actually wear it?"), wardrobe utilisation, correction rate of vision attributes (calibration of LLM confidences via reliability diagrams on `garment_attributes.model_confidence` vs `corrected`).
* **Small between-subjects study (N ≈ 20).** Arms 001/003/006 in a blinded A/B/C order; outcome: pairwise preference on side-by-side looks; stylist panel rating (2 professional stylists, inter-rater κ).
* **Explanation study.** Explanation helpfulness and trust (Likert) for evidence-grounded vs. LLM-free-text explanations.

All logging fields required for these studies already exist in the schema (`recommendations.experiment_arm`, `recommendation_feedback.predicted_p`, `garment_attributes.model_value/corrected`, versioned `style_preferences`).

## 7. Limitations & ethics

Body analysis from photos is approximate and sensitive to pose, clothing and lens distortion; colour analysis depends on lighting and camera processing; undertone and seasonal palettes are stylist constructs, not science; compatibility is subjective and culturally situated; scores are decision support. ARANYA makes no health or medical judgements, never infers weight or attractiveness, stores photos privately with deletion controls, and lets users correct every inferred attribute. See MODEL_CARD.md and PRIVACY.md.

## 8. Reproducibility

```bash
pip install -r backend/requirements-dev.txt
scripts/run_experiments.sh        # writes experiments/results/**/summary.json and figures
pytest                            # 50 unit + integration tests
python -m experiments.agent_eval  # faithfulness + constraint benchmark
python scripts/render_results.py  # regenerate the tables in this document
```

## References

* Carbonell, J., Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. SIGIR.
* Chardon, A., Cretois, I., Hourseau, C. (1991). Skin colour typology and suntanning pathways. Int. J. Cosmetic Science.
* Del Bino, S., et al. (2006). Relationship between skin response to ultraviolet exposure and skin color type. Pigment Cell Research.
* Finlayson, G., Trezzi, E. (2004). Shades of Gray and Colour Constancy. CIC.
* Graepel, T., Quiñonero Candela, J., Borchert, T., Herbrich, R. (2010). Web-Scale Bayesian Click-Through Rate Prediction for Sponsored Search Advertising in Microsoft's Bing Search Engine. ICML.
* Han, X., Wu, Z., Jiang, Y.-G., Davis, L. (2017). Learning Fashion Compatibility with Bidirectional LSTMs. ACM MM.
* ISO 9920:2007. Ergonomics of the thermal environment — Estimation of thermal insulation and water vapour resistance of a clothing ensemble.
* ISO 11079:2007. Ergonomics of the thermal environment — Determination and interpretation of cold stress (IREQ).
* Lugaresi, C., et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. arXiv:1906.08172.
* Sharma, G., Wu, W., Dalal, E. (2005). The CIEDE2000 color-difference formula: Implementation notes, supplementary test data, and mathematical observations. Color Research & Application.
* Vasileva, M., et al. (2018). Learning Type-Aware Embeddings for Fashion Compatibility. ECCV.
