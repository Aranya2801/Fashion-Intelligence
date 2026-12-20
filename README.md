<p align="center"><img src="frontend/public/logo.svg" width="96" alt="ARANYA"></p>

<h1 align="center">ARANYA</h1>
<p align="center"><b>Personalized Multimodal Fashion Intelligence &amp; Virtual Styling System</b><br>
<i>An explainable, body-aware, colour-aware, context-aware and preference-adaptive AI system for personalized fashion recommendation</i></p>

<p align="center"><a href="https://aranya2801.github.io/Fashion-Intelligence/"><b>Live demo</b></a> · <a href="#quick-start">Run it locally</a></p>

> **"The AI should know the person before recommending the clothes."**

ARANYA builds a persistent **Personal Fashion DNA** — proportions, colouring, declared style, wardrobe, context and a learned preference model, every field with confidence and a user override — and then, from **one photo of one garment**, returns several meaningfully different looks scored and explained *for that person*.

![Architecture](docs/diagrams/architecture.png)

The [live demo](https://aranya2801.github.io/Fashion-Intelligence/) runs in the browser with no server behind it. Every score, explanation and stylist reply in it was recorded from this backend for the seeded demo account (`scripts/seed_demo.py`, SQLite, no vision-model key, so the stylist is in offline mode). You can style any wardrobe item or one of six sample garments for any occasion, run Why not? on any pair, triple or one-piece-per-slot outfit, and open the four recorded stylist chats. Uploading your own photos and editing the profile need a local install.

## Interface

| Dashboard | A personalised look |
|---|---|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Look](docs/screenshots/look_card.png) |
| **Wardrobe & gap analysis** | **Research view** |
| ![Wardrobe](docs/screenshots/wardrobe.png) | ![Research](docs/screenshots/research.png) |
| **v0.2 agentic stylist (offline mode)** | |
| ![Stylist](docs/screenshots/stylist_agent.png) | |

<sub>Screenshots from a demo account seeded with `scripts/seed_demo.py` (synthetic flat-colour garment images; garment types entered as user hints, colours measured by the vision pipeline). The outfit visual is a stylised flat-lay drawn from measured colours — not a try-on.</sub>

## What is real here

| Capability | Status | How |
|---|---|---|
| Garment colour & pattern measurement | ✅ implemented | OpenCV: background model / GrabCut, white reference, CIELAB k-means, CIEDE2000 naming, gradient-orientation pattern evidence |
| Garment semantics (type, material, fit, collar…) | ✅ with API key | Claude vision, enum-constrained tool use, confidences, asks the user when < 0.60 |
| Body proportions | ✅ with pose model | MediaPipe Pose Landmarker + silhouette breadths, multi-view inverse-variance fusion, confidence & uncertainty notes |
| Personal colour analysis | ✅ implemented | Shades-of-Grey illuminant correction, skin/hair CIELAB, ITA°, undertone heuristic, contrast, 52-colour palette tiers |
| Explainable 7-dimension score | ✅ implemented | documented additive rules with grounded evidence; configurable weights; style vs comfort separated |
| 5 diverse looks per item | ✅ implemented | beam search + Maximal Marginal Relevance + wardrobe-first penalty; UCB "experimental" look |
| Why not? | ✅ implemented | counterfactual minimal-edit search |
| Wardrobe, similarity search, gap analysis | ✅ implemented | PostgreSQL + pgvector HNSW; marginal-coverage analysis |
| Preference learning | ✅ implemented | Bayesian online probit (AdPredictor/ADF), separate from physical profile |
| Live weather & comfort | ✅ implemented | Open-Meteo; ISO 9920/11079-style clo model |
| Natural-language stylist | ✅ with API key / offline mode | Claude tool-use agent calling ARANYA engines; labelled rule-based fallback |
| Experiments 001–006 | ✅ run, results below | synthetic-user simulator, paired ablation, bootstrap tests |
| Experiment 000 (LLM baseline) | ⏸ implemented, needs API key | `experiments/llm_baseline.py` |
| Virtual try-on | 🧪 interface only | contract + quality checks; returns 501 — never faked |
| **v0.2** Learned ranking weights | ✅ implemented | per-user pairwise LTR (RankNet loss, prior-anchored) over the explainable dimensions |
| **v0.2** Calibrated P(like) | ✅ implemented | probit recalibration (Fisher scoring + line search); ECE 0.153 → 0.090 |
| **v0.2** Neural compatibility | ✅ pipeline · ⏸ needs Polyvore | PyTorch type-aware embeddings, AUC/FITB eval, 8th dimension when `models/compat.pt` exists |
| **v0.2** Garments from worn photos | ✅ with weights | SegFormer human parsing → per-garment masks → colour + perception per region |
| **v0.2** CLIP verification + calibrated vision confidence | ✅ with weights / ✅ | product-of-experts fusion; isotonic maps fitted on user corrections |
| **v0.2** Agentic stylist | ✅ | plan → act → critique → revise; deterministic faithfulness checker; typed, expiring cross-session memory |

## Results (offline ablation, 40 synthetic users, 12 rounds)

| Arm | NDCG@5 | Pref. agreement | Top-look percentile |
|---|---|---|---|
| 001 Generic rules | 0.468 | 0.495 | 0.53 |
| 002 + colour profile | 0.503 | 0.517 | 0.59 |
| 003 + body | 0.560 | 0.548 | 0.60 |
| 005 + declared preferences | 0.626 | 0.585 | 0.67 |
| 006 + feedback learning | 0.714 | 0.648 | 0.84 |
| **007 + learned weights (v0.2)** | **0.730** (0.785 in last 3 rounds) | **0.664** | 0.84 |

v0.2 calibration cuts the ECE of P(like) from 0.153 to 0.090 with no ranking cost. Thompson/UCB exploration did **not** help within 12 rounds and was kept out of the main looks. When simulated users ignore stylist rules, the body and colour modules stop helping while learning still does. Full study, simulator assumptions and caveats: [RESEARCH.md](RESEARCH.md).

![Ablation](experiments/results/ablation.png)

## Quick start

```bash
cp .env.example .env              # add ANTHROPIC_API_KEY for garment semantics + stylist chat
./scripts/download_models.sh      # MediaPipe pose model (for body analysis)
docker compose up --build         # db (pgvector) · api :8000 · web :3000
```

Open http://localhost:3000, create your account, complete **Fashion DNA** onboarding, then **Style an item**. API docs: http://localhost:8000/api/docs.

### Local development

```bash
pip install -r backend/requirements-dev.txt
docker compose up -d db
cd backend && alembic upgrade head && uvicorn app.main:app --reload     # API
cd frontend && npm install && npm run dev                             # web
pytest                                                                # 50 tests (SQLite)
pip install -r backend/requirements-ml.txt                            # optional: torch, transformers, open_clip
TEST_DATABASE_URL=postgresql+psycopg2://aranya:aranya@localhost:5432/aranya_test pytest tests/integration
scripts/run_experiments.sh                                            # reproduce RESEARCH.md
```

## Repository

```
ai/                    the research core (framework-agnostic)
  core/types.py        Personal Fashion DNA, Inferred[T], Garment, Outfit, Evidence
  vision/              colour science, personal colour, body/pose, garment colour, garment vision
  knowledge/           taxonomy, colours, aesthetics, occasions, canonical catalogue
  ranking/             features, explainable scorers, ranker
  recommendation/      generator (beam + MMR), why-not, gap analysis
  personalization/     Bayesian preference model, NL preference parser
  embeddings/          attribute encoder (64-d), OpenCLIP adapter
  context/             Open-Meteo client, thermal comfort
  llm/                 Claude client (forced tool use)
  tryon/               virtual try-on contract (future)
  compat/              v0.2 neural compatibility (PyTorch, Polyvore)
  agent/               v0.2 faithfulness checker, cross-session memory
backend/               FastAPI app, SQLAlchemy models, Alembic migrations, services
frontend/              Next.js 15 editorial UI
experiments/           simulator, metrics, configs 000–006, results, figures
tests/                 unit + integration (SQLite & PostgreSQL)
docs/                  methodology specs, diagrams
database/ scripts/ models/ data/ notebooks/
ARCHITECTURE.md  API.md  MODEL_CARD.md  PRIVACY.md  RESEARCH.md
```

## Milestones

| # | Milestone | State |
|---|---|---|
| 1 | Architecture, repository, database, authentication | ✅ |
| 2 | Personal Fashion DNA onboarding | ✅ |
| 3 | Body and colour analysis | ✅ (pose model downloaded separately) |
| 4 | Garment Vision Engine | ✅ |
| 5 | Personalised outfit recommendation | ✅ |
| 6 | Explainable compatibility ranking | ✅ |
| 7 | Digital wardrobe | ✅ |
| 8 | Preference learning | ✅ |
| 9 | Weather + occasion intelligence | ✅ |
| 10 | Natural-language stylist | ✅ |
| 11 | Virtual try-on architecture | ✅ interface · model = future work |
| 12 | Evaluation, experiments | ✅ simulation · human study planned |
| 13 | Testing, security, documentation | ✅ |
| 14 | Production deployment | ✅ Docker + CI · hosting not configured |
| 15 | v0.2 learning-to-rank, calibration, exploration study | ✅ |
| 16 | v0.2 neural compatibility | ✅ pipeline · training on Polyvore pending |
| 17 | v0.2 human parsing, CLIP verification, confidence calibration | ✅ |
| 18 | v0.2 agentic stylist, memory, faithfulness evaluation | ✅ |

## Honest limitations

Body and colour estimates from photos are approximate; undertone and palettes are stylist heuristics; rules encode mainstream menswear conventions; scores are decision support. Experiment numbers come from a simulator, not real people. See [MODEL_CARD.md](MODEL_CARD.md) and [PRIVACY.md](PRIVACY.md).

## License

MIT — see [LICENSE](LICENSE). Third-party model weights are not distributed.
