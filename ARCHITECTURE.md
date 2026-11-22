# ARANYA — System Architecture

![Architecture](docs/diagrams/architecture.svg)

## 1. Design principles

1. **Know the person first.** A persistent Personal Fashion DNA is built once and used automatically everywhere (recommendations, Why-Not, stylist chat).
2. **Right model for the right task.** Deterministic computer vision measures what can be measured (colour, proportions, pattern evidence); a multimodal LLM handles open-vocabulary perception and language; a transparent rule model scores; a Bayesian model learns preferences. No single LLM does everything.
3. **Uncertainty is data.** Every inferred attribute carries confidence, provenance and an uncertainty note; low confidence triggers a question, never a guess.
4. **Explainability by construction.** Scores are sums of documented rule effects with grounded evidence text; the LLM writes *from* evidence, it does not invent it.
5. **Separation of concerns in the profile.** Feedback can only write the learned-preference model and "never" constraints. Physical and colour profiles change only through analysis or explicit user correction.
6. **No fakes.** No hard-coded outfits, random scores, simulated CV outputs or fake try-on. Missing capabilities are abstractions that report `available = False`.

## 2. Components

| Layer | Module | Responsibility | Technology |
|---|---|---|---|
| Perception | `ai/vision/pose.py`, `body.py` | landmarks, person mask, proportion ratios with confidence | MediaPipe Pose Landmarker, NumPy |
| | `ai/vision/personal_color.py` | face localisation, illuminant estimation, skin/hair/eye CIELAB, ITA°, undertone, contrast, palette | OpenCV, own colour science |
| | `ai/vision/garment_color.py` | garment mask, white reference, Lab k-means, named colours, pattern evidence | OpenCV (GrabCut, Sobel, Canny) |
| | `ai/vision/garment_vision.py` | merge CV measurements with Claude perception; confidences; confirmation flags | Claude (forced tool use) |
| Knowledge | `ai/knowledge/*` | taxonomy (formality, clo, structure, visual weight), 52 colours, 16 aesthetics, 14 occasions, canonical catalogue | Python data model |
| Context | `ai/context/weather.py`, `comfort.py` | live weather, thermal comfort model | Open-Meteo API, ISO 9920/11079 approximations |
| Ranking | `ai/ranking/scorers.py`, `ranker.py` | 7 explainable dimensions, confidence-aware weighted score, verdicts, explanations | rule model |
| Generation | `ai/recommendation/generator.py` | beam search, wardrobe-first, look roles, MMR diversity, modification directives | search |
| | `why_not.py`, `gap_analysis.py` | counterfactual minimal edits; marginal-coverage gap analysis | search / enumeration |
| Personalisation | `ai/personalization/preference_model.py` | online Bayesian probit (AdPredictor/ADF) | NumPy-free closed form |
| | `nl_preferences.py` | natural-language → structured preference deltas | rules + Claude |
| Embeddings | `ai/embeddings/encoders.py` | 64-d interpretable attribute embedding; optional OpenCLIP 512-d | pgvector HNSW |
| Try-on | `ai/tryon/interface.py` | contract for a future VTON model | abstraction only |
| API | `backend/app` | auth, DNA, onboarding, wardrobe, recommendations, feedback, stylist agent | FastAPI, SQLAlchemy 2, Alembic |
| Data | PostgreSQL 16 + pgvector | profiles (JSONB), wardrobe, attributes, embeddings, outfits, feedback, experiments | |
| UI | `frontend/` | editorial Next.js app | Next.js 15, TypeScript, Tailwind v4, shadcn-style primitives |
| Research | `experiments/` | simulator, ablations 000–006, metrics, figures | multiprocessing, matplotlib |

## 2b. v0.2 additions

| Layer | Module | Responsibility |
|---|---|---|
| Ranking | `ai/ranking/ltr.py` | per-user learned dimension weights (pairwise RankNet loss, prior-anchored) |
| Personalisation | `ai/personalization/calibration.py` | probit calibration of P(like); isotonic calibration utilities |
| Compatibility | `ai/compat/*` | PyTorch type-aware compatibility embeddings trained on Polyvore Outfits; 8th dimension `compat` when a checkpoint exists |
| Vision | `ai/vision/parsing.py` | SegFormer human parsing → garments from worn-outfit photos |
| | `ai/vision/verification.py` | CLIP zero-shot cross-check (product of experts) and per-attribute isotonic confidence calibration |
| Agent | `ai/agent/faithfulness.py` | deterministic grounding checker (items, scores, profile, evidence, safety) |
| | `ai/agent/memory.py` | typed, expiring cross-session memory with BM25 + recency retrieval |
| API | `services/stylist.py` | plan → act → critique → revise loop; sessions and memory persisted |
| | `services/learning.py` | online LTR + calibration updates on every feedback; global attribute-calibration refit |
| Data | migration `0002` | `ranking_models`, `stylist_sessions`, `stylist_messages`, `stylist_memories` |

## 3. Main request path — "style this one item"

```mermaid
sequenceDiagram
  participant U as User
  participant W as Web (Next.js)
  participant A as API (FastAPI)
  participant V as Garment Vision
  participant C as Claude
  participant R as Ranker/Generator
  participant DB as Postgres+pgvector
  U->>W: upload jacket.jpg
  W->>A: POST /garments/analyze
  A->>V: analyse(image)
  V->>V: mask · white ref · Lab k-means · pattern evidence
  V->>C: forced tool call (attributes + confidence)
  C-->>V: subcategory, material, fit… (confidence)
  V-->>A: Garment draft + needs_confirmation
  A-->>W: draft (low-confidence fields highlighted)
  U->>W: confirm / correct, choose occasion
  W->>A: POST /recommendations/style
  A->>DB: load DNA, wardrobe, preference model
  A->>A: Open-Meteo weather → season, comfort
  A->>R: generate(anchor, wardrobe, ctx)
  R->>R: beam search per aesthetic → candidate pool
  R->>R: MMR role assignment (5 looks)
  R-->>A: OutfitEvaluation × 5 (scores + evidence)
  A->>DB: persist recommendation + outfits
  A-->>W: looks with breakdown, why-it-works, trade-offs
  U->>W: ❤️ / 👍 / 👎 / ❌
  W->>A: POST /feedback → ADF update (preference model only)
```

## 4. Data model

```mermaid
erDiagram
  users ||--|| user_profiles : has
  users ||--|| body_profiles : has
  users ||--|| color_profiles : has
  users ||--|| style_profiles : has
  users ||--o{ style_preferences : "versioned models"
  users ||--o{ wardrobe_items : owns
  wardrobe_items ||--o{ garment_attributes : "value, confidence, model_value, corrected"
  users ||--o{ fashion_embeddings : "vector(64), vector(512)"
  users ||--o{ recommendations : requests
  recommendations ||--o{ outfits : contains
  outfits ||--o{ outfit_items : "wardrobe or catalogue"
  outfits ||--o{ recommendation_feedback : receives
  users ||--o{ stored_images : "private files"
  users ||--o{ garment_drafts : "pre-confirmation analyses"
  users ||--o{ weather_context : snapshots
```

`garment_attributes` keeps both the model's prediction and the final value, so the correction rate per attribute and confidence bin can be computed — the basis for calibrating LLM-reported confidences. `style_preferences` is append-only with `is_current`, so any past recommendation can be replayed with the model version that produced it (`recommendations.preference_model_version`).

## 5. Multi-user readiness

Everything is keyed by `user_id`; the AI layer is stateless and receives a `RecommendationContext`. Ownership checks return 404 for other users' resources (integration-tested). The initial product is personalised for Aranya; adding users requires no schema change.

## 6. Failure modes and degradation

| Dependency missing | Behaviour |
|---|---|
| `ANTHROPIC_API_KEY` | garment type requested from the user; other semantics left empty; stylist chat runs in labelled offline mode |
| Pose model file | body analysis returns diagnostics; manual measurements accepted |
| No face detected | 422 with capture guidance |
| Open-Meteo unreachable | weather dimension falls back to season only, status reported in the response |
| Try-on model | `501` with a pointer to the integration contract |

## 7. Deployment

`docker compose up --build` starts `db` (pgvector/pgvector:pg16), `api` (runs `alembic upgrade head` then uvicorn, non-root user, private photo volume) and `web` (Next.js standalone, proxies `/api/v1/*` to the API so the browser has a single origin). CI runs unit + integration tests on SQLite and PostgreSQL+pgvector, migration up/down/up, and the frontend type-check and production build.
