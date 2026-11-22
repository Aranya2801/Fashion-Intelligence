# Agentic stylist, memory and faithfulness (v0.2)

## Loop

1. **Plan** — Claude (forced tool call) returns {intent, occasion, aesthetics, constraints, steps, clarifying_question}. Remembered events resolve relative requests ("tonight" + remembered dinner → occasion = dinner).
2. **Act** — tool loop over ARANYA engines (generate, evaluate, modify, search wardrobe, update preferences); ≤ 5 rounds.
3. **Critique** — deterministic faithfulness checker (`ai/agent/faithfulness.py`): item grounding, numeric grounding (headline vs. per-dimension scores), profile consistency (undertone, frame), evidence support for reasoning sentences, forbidden topics (weight, health, attractiveness).
4. **Revise** — if there are violations, or more than 2 findings, the critique is sent back once and the better-scoring reply is kept. The report is stored with the message and shown in the UI ("Grounding 100% · revised by critic").

Offline mode (no API key) uses a rule planner and the same engines and checker.

## Memory — `ai/agent/memory.py`

Typed items (event, preference, feedback, wardrobe) with expiry. They are extracted after each user message (by Claude when available, otherwise by rules) and filtered by the safety rule. They are retrieved by BM25-style relevance + recency + an event bonus, and injected into the planner and stylist prompts. Users can list and delete items (`GET/DELETE /stylist/memories`). Sessions and messages persist (`/stylist/sessions`).

## Evaluation — `experiments/agent_eval.py`

* **Checker benchmark** — faithful replies written from real engine outputs, plus one injected defect per variant; recall per defect type and false-alarm rate.
* **Constraint satisfaction** — "nothing oversized", "never <colour>", "interview tomorrow" parsed and enforced; share of generated looks that comply.

Limitation: defects are templated, so this measures the checker's coverage, not how often a real LLM hallucinates. Measuring that is a planned study: log `faithfulness` for live Claude replies and hand-label a sample.
