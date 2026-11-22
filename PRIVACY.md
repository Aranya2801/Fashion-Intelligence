# Privacy & Data Handling

ARANYA processes some of the most personal data a person can share: photographs of their body and face. The defaults are conservative.

## What is collected

| Data | Purpose | Retention |
|---|---|---|
| Body photographs | proportion estimation at onboarding | **deleted immediately after analysis** unless the user ticks "keep my photos" (`retain_photos`) |
| Face photographs | colour analysis | same as above |
| Garment photographs | wardrobe display, re-analysis | until the item is deleted |
| Derived profile (ratios, CIELAB values, categories) | personalisation | until account deletion; editable at any time |
| Feedback & recommendations | preference learning, research metrics | until account deletion |

## Safeguards

* **Private storage**: photos are written to a per-user directory with `0700/0600` permissions, random file names, and are served only through an authenticated endpoint that checks ownership. No public bucket, no static serving.
* **Deletion controls**: `DELETE /api/v1/images?kind=body|face|garment` removes all stored photos of a kind; deleting a wardrobe item deletes its photo. Account deletion cascades to all rows (`ON DELETE CASCADE`).
* **Minimisation**: no ethnicity, health, weight, BMI or attractiveness is inferred or stored. Skin colour is stored as CIELAB numbers and a neutral depth term.
* **Third-party processing**: if an Anthropic API key is configured, garment photos (not body photos) are sent to the Claude API for attribute perception, and profile *summaries* (not photos) are sent for stylist chat. Without a key nothing leaves the server except weather requests (coordinates only) to Open-Meteo.
* **Authentication**: Argon2id password hashing; short-lived JWT access tokens; all resources scoped by user.
* **User control**: every inferred attribute can be corrected; corrections always override model estimates; "never recommend" rules are hard filters.
* **Research use**: experiment metrics in this repository come from synthetic users only. Any human study requires informed consent and uses pseudonymous IDs.

## Stylist memory (v0.2)

Conversation memory stores short, styling-relevant facts (upcoming events, preferences, reactions to outfits, wardrobe changes). A safety filter blocks health, weight, body-judgement and similar content before anything is stored. Events expire automatically; every item is listed under *What I remember* and can be deleted (`DELETE /api/v1/stylist/memories/{id}`). Worn-outfit photos are cropped per garment; only the crops are kept, as wardrobe images.

## Non-discrimination

The system avoids assumptions based on skin tone, body shape or gender expression: colour guidance is framed as harmony with measured colouring, body guidance as proportion balancing, and both are optional, explainable and overridable. Known performance gaps of the underlying detectors are documented in MODEL_CARD.md.
