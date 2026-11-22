# Learning-to-rank, calibration and exploration (v0.2)

## Learned dimension weights — `ai/ranking/ltr.py`

The overall score keeps its explainable form, f(o) = Σ w_d S_d / Σ w_d, but w_d = softplus(θ_d) is learned per user with a pairwise logistic (RankNet) loss anchored to the documented defaults:

    L(θ) = Σ_{a≻b} log(1 + exp(−(f(a) − f(b))/τ)) + λ/2 ‖θ − θ₀‖²,   τ = 4 points, λ = 0.5

Pairs come from one recommendation set (love ≻ like ≻ unrated ≻ dislike ≻ never). Online SGD after every feedback event (`POST /feedback`). The learned weights are used only after ≥ 10 pairs and never when the request passes explicit weights. The UI shows the result as relative importance ("for you, colour matters 1.3× the default").

## P(like) calibration — `ai/personalization/calibration.py`

v0.1's preference model was over-confident (ECE 0.145). `ProbitCalibrator` refits P = Φ(a·z + b) on logged (z = s/√v before the update, y = liked) pairs with Fisher scoring, backtracking line search and a Gaussian prior toward the identity (a = 1, b = 0). This generalises temperature scaling (Guo et al. 2017) with a bias. Active after 30 ratings.

## Exploration — `PreferenceModel.thompson`, `.ucb`

Thompson sampling draws each active feature weight from its posterior N(μ, σ²); UCB adds κ·σ. In the simulation (RESEARCH.md §5.5) neither improved ranking within 12 rounds, and both lowered the utility of the shown looks. ARANYA therefore stays greedy for the four main looks and uses UCB only for the single Experimental look.

## Attribute-confidence calibration — `ai/vision/verification.py::AttributeCalibration`

Per-attribute isotonic regression (pool-adjacent-violators with ties pooled and Laplace smoothing) on (model confidence, not corrected) pairs from `garment_attributes`. Refit with `POST /learning/attribute-calibration/refit`; applied to Claude-reported confidences before the 0.60 confirmation threshold.
