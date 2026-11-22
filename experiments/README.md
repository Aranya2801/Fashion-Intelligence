# experiments/

| File | Purpose |
|---|---|
| `configs/exp_00X_*.json` | ablation arms (which components are enabled) |
| `simulator.py` | synthetic users with true vs. observed profiles and hidden taste — read its docstring before citing results |
| `metrics.py` | NDCG@k, pairwise agreement, Kendall τ, ILD, ECE, bootstrap p-values |
| `run_experiments.py` | runs all arms (paired design, multiprocessing), writes `results/*.json`, `ablation.png`, `calibration.png` |
| `llm_baseline.py` | Experiment 000 — Claude ranks outfits without a structured profile (requires API key) |
| `results/robustness_alpha0/` | users who ignore stylist rules (α = 0) |

Reproduce: `scripts/run_experiments.sh` (≈ 3 min on 2 cores).
