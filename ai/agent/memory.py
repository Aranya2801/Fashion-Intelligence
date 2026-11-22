"""
Cross-session stylist memory.

Memory items are small, typed facts extracted from conversations:

    event       "dinner with friends on Saturday"      (expires: event date + 1 day)
    preference  "wants nothing oversized"               (routed into the Style Profile too)
    feedback    "found the cream knit too warm"         (context for future looks)
    wardrobe    "is buying a navy overcoat"

Extraction: Claude (structured) when available, otherwise deterministic
patterns. Retrieval: active (non-expired) items ranked by BM25-style lexical
relevance to the new message plus recency. Health, weight, body-judgement and
other sensitive content is never stored (same filter as the faithfulness
checker's safety rule).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from ai.agent.faithfulness import _FORBIDDEN, _content

KINDS = ("event", "preference", "feedback", "wardrobe")
_DAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
_EVENT_WORDS = r"(date|dinner|party|wedding|interview|meeting|trip|flight|concert|club|office|presentation|lunch)"


@dataclass
class MemoryItem:
    kind: str
    text: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime | None = None
    id: str | None = None

    def active(self, now: datetime | None = None) -> bool:
        now = now or datetime.now(UTC)
        return self.expires_at is None or self.expires_at > now


def safe(text: str) -> bool:
    return not _FORBIDDEN.search(text)


def _when(text: str, now: datetime) -> datetime | None:
    t = text.lower()
    if re.search(r"\b(tonight|today|this evening)\b", t):
        return now.replace(hour=23, minute=59)
    if "tomorrow" in t:
        return (now + timedelta(days=1)).replace(hour=23, minute=59)
    for d, idx in _DAYS.items():
        if re.search(rf"\b(this |next |on )?{d}\b", t):
            ahead = (idx - now.weekday()) % 7 or 7
            return (now + timedelta(days=ahead)).replace(hour=23, minute=59)
    if re.search(r"\bthis weekend\b", t):
        ahead = (5 - now.weekday()) % 7
        return (now + timedelta(days=ahead + 1)).replace(hour=23, minute=59)
    if re.search(r"\bnext week\b", t):
        return now + timedelta(days=10)
    return None


def extract_rule_based(message: str, now: datetime | None = None) -> list[MemoryItem]:
    now = now or datetime.now(UTC)
    out: list[MemoryItem] = []
    for sent in re.split(r"(?<=[.!?])\s+", message.strip()):
        s = sent.strip()
        if not s or not safe(s):
            continue
        low = s.lower()
        if re.search(_EVENT_WORDS, low) and re.search(r"\b(i have|i've got|going to|got a|there's|attending|my)\b", low):
            when = _when(low, now)
            out.append(MemoryItem("event", s, expires_at=(when + timedelta(days=1)) if when else now + timedelta(days=14)))
        elif re.search(r"\b(i (?:don'?t|do not|never|always|prefer|love|hate|like)|no more|stop suggesting)\b", low):
            out.append(MemoryItem("preference", s))
        elif re.search(r"\b(too (?:warm|hot|tight|loose|formal|casual|loud)|didn'?t like|felt|wore it)\b", low):
            out.append(MemoryItem("feedback", s, expires_at=now + timedelta(days=120)))
        elif re.search(r"\b(bought|buying|ordered|picked up|got a new)\b", low):
            out.append(MemoryItem("wardrobe", s, expires_at=now + timedelta(days=30)))
    return out


MEMORY_SCHEMA = {
    "type": "object",
    "properties": {"memories": {"type": "array", "items": {"type": "object", "properties": {
        "kind": {"type": "string", "enum": list(KINDS)},
        "text": {"type": "string", "description": "third-person, one line, no sensitive personal data"},
        "valid_days": {"type": ["integer", "null"], "description": "days until irrelevant; null = durable"}},
        "required": ["kind", "text"]}}},
    "required": ["memories"],
}


def extract_with_claude(client, message: str, now: datetime | None = None) -> list[MemoryItem]:
    now = now or datetime.now(UTC)
    out = client.structured(
        system=("Extract only durable, styling-relevant facts the user stated about upcoming events, preferences, "
                "reactions to outfits, or wardrobe changes. Never store health, weight, body judgements, "
                "relationships or other sensitive data. Return an empty list if nothing qualifies."),
        content=message, tool_name="memories", schema=MEMORY_SCHEMA, max_tokens=500)
    items = []
    for m in out.get("memories", []):
        if m["kind"] in KINDS and safe(m["text"]):
            vd = m.get("valid_days")
            items.append(MemoryItem(m["kind"], m["text"][:300], expires_at=now + timedelta(days=vd) if vd else None))
    return items


def retrieve(items: list[MemoryItem], query: str, k: int = 6, now: datetime | None = None) -> list[MemoryItem]:
    now = now or datetime.now(UTC)
    active = [m for m in items if m.active(now)]
    if not active:
        return []
    docs = [_content(m.text) for m in active]
    q = _content(query)
    N = len(docs)
    df = {w: sum(1 for d in docs if w in d) for w in q}

    def score(i: int) -> float:
        d = docs[i]
        rel = sum(math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5)) for w in q if w in d)
        age_days = max(0.0, (now - active[i].created_at).total_seconds() / 86400)
        recency = math.exp(-age_days / 30)
        upcoming = 1.5 if active[i].kind == "event" else 0.0   # events are always worth surfacing
        return rel + recency + upcoming

    order = sorted(range(N), key=score, reverse=True)
    return [active[i] for i in order[:k]]


def render(items: list[MemoryItem]) -> str:
    if not items:
        return "(no remembered context)"
    return "\n".join(f"- [{m.kind}] {m.text}" + (f" (until {m.expires_at:%Y-%m-%d})" if m.expires_at else "")
                     for m in items)
