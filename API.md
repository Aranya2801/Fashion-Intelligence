# ARANYA API

Base URL: `/api/v1` · Interactive docs: `/api/docs` (Swagger) · Schema: `/api/openapi.json`

Authentication: `Authorization: Bearer <JWT>` obtained from `/auth/register` or `/auth/login` (OAuth2 password flow). Every resource is scoped to the authenticated user; requests for another user's resources return 404.

Conventions: every model-derived attribute is an `Inferred` object `{value, confidence, source, uncertainty_note, needs_confirmation}`; every score comes with `evidence` (rule id, signed effect, text). Errors use `{detail}` with HTTP 401/404/409/415/422/501/503.

## Endpoints

| Method | Path | Tag | Summary |
|---|---|---|---|
| POST | `/api/v1/auth/register` | auth | Register |
| POST | `/api/v1/auth/login` | auth | Login |
| GET | `/api/v1/auth/me` | auth | Me |
| GET | `/api/v1/dna` | personal-fashion-dna | Get Dna |
| GET | `/api/v1/dna/summary` | personal-fashion-dna | Summary — Dashboard metrics: how complete and how confident each profile section is. |
| POST | `/api/v1/dna/onboarding/body` | personal-fashion-dna | Onboard Body |
| POST | `/api/v1/dna/onboarding/color` | personal-fashion-dna | Onboard Color |
| PATCH | `/api/v1/dna/physical` | personal-fashion-dna | Correct Physical |
| PATCH | `/api/v1/dna/color` | personal-fashion-dna | Correct Color |
| PATCH | `/api/v1/dna/palette/{color_name}` | personal-fashion-dna | Override Palette |
| PUT | `/api/v1/dna/style` | personal-fashion-dna | Put Style |
| PUT | `/api/v1/dna/context` | personal-fashion-dna | Put Context |
| DELETE | `/api/v1/dna/constraints/{index}` | personal-fashion-dna | Delete Constraint |
| POST | `/api/v1/garments/analyze` | wardrobe | Analyze Garment — Analyse ONE clothing photo. Returns a draft with per-attribute confidence; nothing is saved to the wardrobe. |
| POST | `/api/v1/garments/drafts/{draft_id}/resolve` | wardrobe | Resolve Draft — Re-run analysis with user-provided attributes (e.g. the garment type). |
| GET | `/api/v1/wardrobe` | wardrobe | List Wardrobe |
| POST | `/api/v1/wardrobe` | wardrobe | Add To Wardrobe |
| PATCH | `/api/v1/wardrobe/{item_id}` | wardrobe | Patch Item |
| DELETE | `/api/v1/wardrobe/{item_id}` | wardrobe | Delete Item |
| GET | `/api/v1/wardrobe/{item_id}/similar` | wardrobe | Similar |
| GET | `/api/v1/wardrobe/gaps` | wardrobe | Gaps |
| GET | `/api/v1/images/{image_id}` | wardrobe | Get Image |
| DELETE | `/api/v1/images` | wardrobe | Delete All Photos — Privacy control: delete all stored photos of a kind (body | face | garment). |
| POST | `/api/v1/recommendations/style` | recommendations | Style Item — Upload ONE item → several personalised, meaningfully different looks. |
| POST | `/api/v1/recommendations/why-not` | recommendations | Why Not Endpoint |
| POST | `/api/v1/outfits/{outfit_id}/modify` | recommendations | Modify |
| POST | `/api/v1/feedback` | recommendations | Feedback — Writes ONLY to the learned preference model (+ 'never' constraints). Physical profile is untouched. |
| GET | `/api/v1/outfits` | recommendations | List Outfits |
| PATCH | `/api/v1/outfits/{outfit_id}` | recommendations | Patch Outfit |
| DELETE | `/api/v1/outfits/{outfit_id}` | recommendations | Delete Outfit |
| POST | `/api/v1/outfits/{outfit_id}/recreate` | recommendations | Recreate — Re-score a saved outfit with today's context and the current preference model. |
| GET | `/api/v1/aesthetics/compatibility` | recommendations | Aesthetics |
| POST | `/api/v1/stylist/chat` | recommendations | Chat |
| POST | `/api/v1/tryon` | recommendations | Tryon |
| GET | `/api/v1/health` | meta | Health |
| GET | `/api/v1/meta/knowledge` | meta | Knowledge |
| GET | `/api/v1/weather/current` | meta | Weather |
| GET | `/api/v1/weather/geocode` | meta | Geocode |
| GET | `/api/v1/experiments` | meta | Experiments |

## Core flow (example)

```bash
# 1. register
TOKEN=$(curl -s -X POST localhost:8000/api/v1/auth/register -H 'content-type: application/json' \
  -d '{"email":"aranya@example.com","password":"a long passphrase","display_name":"Aranya Ghosh","age":24,"gender":"male"}' | jq -r .access_token)
H="Authorization: Bearer $TOKEN"

# 2. onboarding (body photos optional if you enter measurements)
curl -s -H "$H" -F front=@front.jpg -F side=@side.jpg -F height_cm=178 localhost:8000/api/v1/dna/onboarding/body
curl -s -H "$H" -F photos=@face1.jpg -F photos=@face2.jpg localhost:8000/api/v1/dna/onboarding/color

# 3. upload ONE garment → draft with per-attribute confidence
DRAFT=$(curl -s -H "$H" -F image=@jacket.jpg localhost:8000/api/v1/garments/analyze | jq -r .draft_id)

# 4. personalised looks for that exact item
curl -s -H "$H" -H 'content-type: application/json' \
  -d "{\"anchor_draft_id\":\"$DRAFT\",\"occasion\":\"date\",\"use_weather\":true}" \
  localhost:8000/api/v1/recommendations/style | jq '.looks[] | {role, aesthetic, overall, breakdown, why_it_works}'
```

### Look object

```json
{
  "id": "…", "role": "best_overall", "aesthetic": "modern_minimal",
  "overall": 82.4, "style_score": 84.1, "comfort_score": 71.0,
  "breakdown": {"body": 88.2, "color": 83.0, "style": 86.5, "occasion": 85.0, "weather": 74.0, "preference": 61.3, "wardrobe": 100},
  "confidence": {"body": 0.73, "color": 0.8, "...": "…"},
  "weights": {"body": 0.25, "color": 0.2, "style": 0.2, "occasion": 0.15, "weather": 0.1, "preference": 0.1, "wardrobe": 0.0},
  "verdict": "Good match with minor trade-offs.",
  "why_it_works": ["Charcoal tailored trousers into black chelsea boots keeps an unbroken leg line, which lengthens the lower half for Aranya's longer-torso proportion.", "…"],
  "issues": [{"dimension": "color", "rule": "palette_low", "effect": -3.5, "text": "…"}],
  "items": [{"id": "…", "name": "black leather jacket", "slot": "outerwear", "hex": "#111111", "owned": true, "…": "…"}],
  "evidence": {"body": [{"rule": "leg_line_continuity", "effect": 6.5, "confidence": 0.72, "text": "…"}], "…": []},
  "framework_note": "Scores are an explainable decision-support framework, not an objective measure of style. Weights are configurable."
}
```

### Ranking weights

Pass `"weights": {"body": 0.4, "color": 0.2, ...}` to `/recommendations/style` to change the objective per request. Defaults are in `ai/ranking/ranker.py::DEFAULT_WEIGHTS` and documented in `docs/methodology/scoring.md`.
