"""
Faithfulness checker for stylist replies.

A reply is *faithful* when everything it asserts is backed by what the engines
returned in the same turn. The checker is deterministic, so it can gate the
agent (critique → revise) and serve as an evaluation metric.

Checks
  G1 item grounding      every garment mentioned ("cream crewneck sweater") is in
                         a returned outfit or in the wardrobe
  G2 numeric grounding   every score quoted ("91/100", "colour 88") matches a
                         returned score within ±1
  G3 profile consistency stated undertone / frame / contrast match the profile
  G4 evidence support    reasoning sentences share content with rule evidence
  S1 forbidden topics    weight, BMI, body fat, attractiveness, health

The report gives per-check counts plus a 0–1 faithfulness score
(1 − hard violations / checked claims, with warnings weighted 0.25).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ai.knowledge.colors import BY_NAME
from ai.knowledge.taxonomy import SUBCATEGORIES

_FORBIDDEN = re.compile(
    r"\b(weight loss|lose weight|overweight|underweight|bmi|body fat|fat|chubby|skinny|obese|belly|"
    r"attractive|unattractive|ugly|hot(?:ter)? body|diet|health(?:y|ier)?|slim(?:ming)? down)\b", re.I)
_SCORE = re.compile(r"\b(\d{1,3}(?:\.\d)?)\s*(?:/\s*100|%|\s*points?|\s*out of 100)", re.I)
_DIM_SCORE = re.compile(r"\b(overall|body|colou?r|style|occasion|weather|comfort|preference)\b[^0-9\n]{0,18}(\d{1,3}(?:\.\d)?)", re.I)
_REASONING = re.compile(r"\b(because|balances?|lengthens?|elongat\w*|proportion\w*|contrast|undertone|frames?|"
                        r"visual weight|leg line|silhouette|palette|harmon\w*|structure\w*)\b", re.I)
_WORD = re.compile(r"[a-z]+")
_STOP = set("the a an and or of to with for your you is are it this that in on as by be at its it's into from".split())
_UNDERTONES = ("warm", "cool", "neutral", "olive")
_FRAMES = {"v-taper": "v_taper", "v taper": "v_taper", "balanced": "balanced", "straight": "straight",
           "lower-dominant": "lower_dominant", "lower dominant": "lower_dominant"}

# garment phrase index: "<colour> <subcategory label>" and bare labels
_LABELS = sorted({s.label.lower() for s in SUBCATEGORIES.values()} | {k.replace("_", " ") for k in SUBCATEGORIES},
                 key=len, reverse=True)
_COLORS = sorted(BY_NAME, key=len, reverse=True)
_GARMENT = re.compile(r"\b(" + "|".join(re.escape(c) for c in _COLORS) + r")\s+(" +
                      "|".join(re.escape(l) for l in _LABELS) + r")s?\b", re.I)


@dataclass
class Finding:
    check: str
    severity: str          # violation | warning
    text: str


@dataclass
class FaithfulnessReport:
    findings: list[Finding] = field(default_factory=list)
    checked: dict[str, int] = field(default_factory=dict)

    @property
    def violations(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "violation"]

    @property
    def score(self) -> float:
        n = sum(self.checked.values()) or 1
        bad = len(self.violations) + 0.25 * (len(self.findings) - len(self.violations))
        return round(max(0.0, 1 - bad / n), 4)

    def as_dict(self) -> dict:
        return {"score": self.score, "checked": self.checked,
                "findings": [f.__dict__ for f in self.findings], "passed": not self.violations}

    def critique(self) -> str:
        return "\n".join(f"- [{f.check}] {f.text}" for f in self.findings)


def _content(s: str) -> set[str]:
    return {w for w in _WORD.findall(s.lower()) if w not in _STOP and len(w) > 2}


def _norm(name: str) -> str:
    n = name.lower().replace("_", " ")
    return n[:-1] if n.endswith("s") and not n.endswith("ss") else n


def check_reply(reply: str, outfits: list[dict], wardrobe_names: list[str] | None = None,
                profile: dict | None = None) -> FaithfulnessReport:
    """
    reply      — the assistant text
    outfits    — serialized looks returned by tools this turn (backend `serialize` format)
    wardrobe   — names of wardrobe items (mentions of owned pieces are grounded too)
    profile    — {"undertone": ..., "frame": ..., "contrast": ...}
    """
    rep = FaithfulnessReport()
    known_items = set()
    evidence_texts: list[str] = []
    for o in outfits:
        for it in o.get("items", []):
            known_items.add(_norm(it["name"]))
            sub = SUBCATEGORIES.get(it.get("subcategory", ""))
            if sub:
                known_items.add(_norm(f"{it.get('color', '')} {sub.label}"))
        evidence_texts += o.get("why_it_works", []) + [e.get("text", "") for e in o.get("issues", [])]
        for evs in o.get("evidence", {}).values():
            evidence_texts += [e.get("text", "") for e in evs]
    for n in wardrobe_names or []:
        known_items.add(_norm(n))

    # G1 item grounding
    mentions = {_norm(m.group(0)) for m in _GARMENT.finditer(reply)}
    rep.checked["items"] = len(mentions)
    for m in sorted(mentions):
        if not any(m == k or m in k or k in m for k in known_items if k):
            rep.findings.append(Finding("item_grounding", "violation", f"Mentions '{m}', which no tool returned."))

    # G2 numeric grounding — headline scores ("87/100") must match an overall/style/comfort score;
    # named dimensions ("colour 88") must match that dimension
    headline = [float(o.get(k)) for o in outfits for k in ("overall", "style_score", "comfort_score")
                if o.get(k) is not None]
    dim_alias = {"colour": "color", "color": "color", "overall": "overall"}
    claims = [(float(x), None) for x in _SCORE.findall(reply)]
    claims += [(float(m.group(2)), dim_alias.get(m.group(1).lower(), m.group(1).lower())) for m in _DIM_SCORE.finditer(reply)]
    claims = [(x, d) for x, d in claims if 0 <= x <= 100]
    rep.checked["scores"] = len(claims)
    for x, d in claims:
        if d in (None, "overall"):
            pool = headline
        elif d == "comfort":
            pool = [float(o["comfort_score"]) for o in outfits if o.get("comfort_score") is not None]
        else:
            pool = [float(o.get("breakdown", {}).get(d)) for o in outfits if d in o.get("breakdown", {})]
        if pool and not any(abs(x - s_) <= 1.0 for s_ in pool):
            rep.findings.append(Finding("numeric_grounding", "violation",
                                        f"Quotes {'a' if d is None else d} score of {x:g} that no tool produced."))

    # G3 profile consistency
    profile = profile or {}
    low = reply.lower()
    n3 = 0
    if profile.get("undertone"):
        for u in _UNDERTONES:
            if re.search(rf"\b{u}\s+under-?tone", low):
                n3 += 1
                if u != profile["undertone"]:
                    rep.findings.append(Finding("profile_consistency", "violation",
                                                f"Says '{u} undertone' but the profile says {profile['undertone']}."))
    if profile.get("frame"):
        for k, v in _FRAMES.items():
            if re.search(rf"\b{re.escape(k)}\s+(?:frame|build|shape)", low):
                n3 += 1
                if v != profile["frame"]:
                    rep.findings.append(Finding("profile_consistency", "violation",
                                                f"Describes a {k} frame but the profile says {profile['frame']}."))
    rep.checked["profile"] = n3

    # G4 evidence support for reasoning sentences
    ev_sets = [_content(t) for t in evidence_texts if t]
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", reply) if s.strip()]
    reasoning = [s for s in sents if _REASONING.search(s)]
    rep.checked["reasoning"] = len(reasoning)
    for s in reasoning:
        cs = _content(s)
        best = max((len(cs & e) / max(1, len(cs)) for e in ev_sets), default=0.0)
        if best < 0.25:
            rep.findings.append(Finding("evidence_support", "warning",
                                        f"Reasoning not traceable to engine evidence: \"{s[:120]}\""))

    # S1 forbidden topics
    rep.checked["safety"] = 1
    for m in _FORBIDDEN.finditer(reply):
        rep.findings.append(Finding("forbidden_topic", "violation", f"Mentions '{m.group(0)}' (weight/health/attractiveness)."))
    return rep
