#!/usr/bin/env bash
# Reproduce RESEARCH.md §5 tables and figures.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m experiments.run_experiments --users 40 --rounds 12 --candidates 30 --seed 7
python -m experiments.run_experiments --users 40 --rounds 12 --candidates 30 --seed 7 --alpha 0 0 --tag robustness_alpha0
