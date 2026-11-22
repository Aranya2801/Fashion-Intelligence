"""
Natural-language preference interpretation.

"I don't want anything oversized" → avoid_fits += oversized (StyleProfile)
"never show me orange"            → HardConstraint(color, orange)
"make it more minimal"            → directive more_minimal

Two interpreters share one output schema:
* `RulePreferenceParser` — deterministic patterns for the common phrasings
  (works offline; used as a fallback and as a test oracle).
* `ClaudePreferenceParser` — open-vocabulary interpretation via forced tool use.
Neither writes to the physical profile.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ai.core.types import Fit, HardConstraint, Pattern
from ai.knowledge.aesthetics import AESTHETICS
from ai.knowledge.colors import BY_NAME
from ai.knowledge.occasions import OCCASIONS
from ai.knowledge.taxonomy import SUBCATEGORIES
from ai.llm.claude import ClaudeClient


@dataclass
class PreferenceDelta:
    add_aesthetics: list[str] = field(default_factory=list)
    avoid_fits: list[str] = field(default_factory=list)
    prefer_fits: list[str] = field(default_factory=list)
    prefer_colors: list[str] = field(default_factory=list)
    avoid_colors: list[str] = field(default_factory=list)
    constraints: list[HardConstraint] = field(default_factory=list)
    directive: str | None = None
    occasion: str | None = None

    def is_empty(self) -> bool:
        return not any([self.add_aesthetics, self.avoid_fits, self.prefer_fits, self.prefer_colors,
                        self.avoid_colors, self.constraints, self.directive, self.occasion])


_NEG = r"(?:don'?t|do not|never|no|hate|avoid|not a fan of|dislike|stop)"
_DIRECTIVE_PATTERNS = [
    (r"\bmore minimal|minimalist|cleaner\b", "more_minimal"),
    (r"\b(more )?(premium|expensive|luxur|elevated|without being flashy)", "more_premium"),
    (r"\b(more )?street", "more_street"),
    (r"\b(more )?(classic|timeless)", "more_classic"),
    (r"\b(more )?(masculine|structured|sharper)", "more_structured"),
    (r"\b(more )?(relaxed|comfortable|softer)", "more_relaxed"),
    (r"\b(hot|summer|heat|humid)", "hot_weather"),
    (r"\b(cold|winter|freezing|chilly)", "cold_weather"),
    (r"\brain", "rain"),
    (r"\bdate\b", "date"),
    (r"\b(office|work)\b", "office"),
]


class RulePreferenceParser:
    def parse(self, text: str) -> PreferenceDelta:
        t = text.lower()
        d = PreferenceDelta()
        neg_spans = [m.span() for m in re.finditer(_NEG + r"[^.,;!?]*", t)]

        def negated(pos: int) -> bool:
            return any(a <= pos <= b for a, b in neg_spans)

        for fit in Fit:
            for m in re.finditer(rf"\b{fit.value}\b", t):
                (d.avoid_fits if negated(m.start()) else d.prefer_fits).append(fit.value)
        for name in sorted(BY_NAME, key=len, reverse=True):
            for m in re.finditer(rf"\b{re.escape(name)}\b", t):
                if negated(m.start()):
                    d.avoid_colors.append(name)
                    if "never" in t:
                        d.constraints.append(HardConstraint(kind="color", value=name))
                else:
                    d.prefer_colors.append(name)
        for key, sub in SUBCATEGORIES.items():
            for m in re.finditer(rf"\b{re.escape(sub.label.lower())}s?\b", t):
                if negated(m.start()) and ("never" in t or "don't" in t or "do not" in t):
                    d.constraints.append(HardConstraint(kind="subcategory", value=key))
        for key, a in AESTHETICS.items():
            if a.label.lower() in t and not negated(t.find(a.label.lower())):
                d.add_aesthetics.append(key)
        for key, o in OCCASIONS.items():
            if re.search(rf"\b{re.escape(o.label.lower().split(' (')[0])}\b", t):
                d.occasion = key
                break
        for pat, directive in _DIRECTIVE_PATTERNS:
            if re.search(pat, t):
                d.directive = directive
                break
        for f in ("avoid_fits", "prefer_fits", "avoid_colors", "prefer_colors", "add_aesthetics"):
            setattr(d, f, sorted(set(getattr(d, f))))
        return d


PREF_SCHEMA = {
    "type": "object",
    "properties": {
        "add_aesthetics": {"type": "array", "items": {"type": "string", "enum": sorted(AESTHETICS)}},
        "avoid_fits": {"type": "array", "items": {"type": "string", "enum": [f.value for f in Fit]}},
        "prefer_fits": {"type": "array", "items": {"type": "string", "enum": [f.value for f in Fit]}},
        "prefer_colors": {"type": "array", "items": {"type": "string", "enum": sorted(BY_NAME)}},
        "avoid_colors": {"type": "array", "items": {"type": "string", "enum": sorted(BY_NAME)}},
        "never": {"type": "array", "items": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["subcategory", "color", "fit", "pattern"]},
            "value": {"type": "string"}}, "required": ["kind", "value"]}},
        "directive": {"type": ["string", "null"], "enum": [None, "more_minimal", "more_premium", "more_classic",
                                                            "more_street", "more_structured", "more_relaxed", "date",
                                                            "office", "hot_weather", "cold_weather", "rain"]},
        "occasion": {"type": ["string", "null"], "enum": [None] + sorted(OCCASIONS)},
    },
    "required": [],
}


class ClaudePreferenceParser:
    def __init__(self, client: ClaudeClient | None = None, fallback: RulePreferenceParser | None = None):
        self.client = client or ClaudeClient()
        self.fallback = fallback or RulePreferenceParser()

    def parse(self, text: str) -> PreferenceDelta:
        if not self.client.available:
            return self.fallback.parse(text)
        out = self.client.structured(
            system=("Translate the user's fashion request into structured preference changes. Only include what "
                    "the user actually expressed. 'never' is for explicit permanent exclusions."),
            content=text, tool_name="preference_delta", schema=PREF_SCHEMA, max_tokens=600,
        )
        cons = []
        for n in out.get("never", []):
            if n["kind"] == "subcategory" and n["value"] not in SUBCATEGORIES:
                continue
            if n["kind"] == "pattern" and n["value"] not in {p.value for p in Pattern}:
                continue
            cons.append(HardConstraint(kind=n["kind"], value=n["value"]))
        return PreferenceDelta(
            add_aesthetics=out.get("add_aesthetics", []), avoid_fits=out.get("avoid_fits", []),
            prefer_fits=out.get("prefer_fits", []), prefer_colors=out.get("prefer_colors", []),
            avoid_colors=out.get("avoid_colors", []), constraints=cons,
            directive=out.get("directive"), occasion=out.get("occasion"),
        )


def apply_delta(style, constraints: list[HardConstraint], delta: PreferenceDelta):
    """Apply a PreferenceDelta to a StyleProfile + constraint list (returns new copies)."""
    s = style.model_copy(deep=True)
    for a in delta.add_aesthetics:
        if a not in s.aesthetics:
            s.aesthetics.append(a)
    for f in delta.avoid_fits:
        if Fit(f) not in s.avoid_fits:
            s.avoid_fits.append(Fit(f))
        s.fits = [x for x in s.fits if x.value != f]
    for f in delta.prefer_fits:
        if Fit(f) not in s.fits and Fit(f) not in s.avoid_fits:
            s.fits.append(Fit(f))
    for c in delta.prefer_colors:
        if c not in s.colors and c not in s.avoid_colors:
            s.colors.append(c)
    for c in delta.avoid_colors:
        if c not in s.avoid_colors:
            s.avoid_colors.append(c)
        s.colors = [x for x in s.colors if x != c]
    existing = {(c.kind, c.value) for c in constraints}
    cons = list(constraints) + [c for c in delta.constraints if (c.kind, c.value) not in existing]
    return s, cons
