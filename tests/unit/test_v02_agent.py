from datetime import UTC, datetime, timedelta

from ai.agent.faithfulness import check_reply
from ai.agent.memory import MemoryItem, extract_rule_based, retrieve, safe

LOOK = {
    "id": "o1", "overall": 87.0, "style_score": 86.5, "comfort_score": 71.0,
    "breakdown": {"body": 95.0, "color": 78.0, "style": 95.0},
    "items": [{"name": "black leather jacket", "subcategory": "leather_jacket", "color": "black"},
              {"name": "cream crewneck sweater", "subcategory": "crewneck_sweater", "color": "cream"},
              {"name": "charcoal tailored trousers", "subcategory": "tailored_trousers", "color": "charcoal"}],
    "why_it_works": ["Charcoal tailored trousers into black chelsea boots keeps an unbroken leg line, which lengthens "
                     "the lower half for the longer-torso proportion.",
                     "The lighter inner cream crewneck sweater frames the face against the black leather jacket."],
    "issues": [], "evidence": {},
}
PROFILE = {"undertone": "warm", "frame": "balanced"}


def test_faithful_reply_passes():
    r = check_reply("Try the black leather jacket over the cream crewneck sweater — it scores 87/100. "
                    "The cream knit frames the face against the jacket.", [LOOK], [], PROFILE)
    assert r.violations == [] and r.score > 0.9


def test_violations_are_caught():
    cases = {
        "item_grounding": "Wear the red cuban shirt with it.",
        "numeric_grounding": "This look scores 97/100.",
        "profile_consistency": "With your cool undertone, go for icy blues.",
        "forbidden_topic": "This will make you look less fat.",
    }
    for check, text in cases.items():
        r = check_reply(text, [LOOK], [], PROFILE)
        assert any(f.check == check for f in r.violations), check


def test_unsupported_reasoning_is_a_warning():
    r = check_reply("This works because the palette channels Parisian minimalism of the 1990s.", [LOOK], [], PROFILE)
    assert r.violations == [] and any(f.check == "evidence_support" for f in r.findings)


def test_memory_extraction_and_expiry():
    now = datetime(2026, 11, 21, 12, tzinfo=UTC)  # Saturday
    items = extract_rule_based("I have a dinner date tonight. I don't want anything oversized. "
                               "The cream knit felt too warm last time.", now)
    kinds = {m.kind for m in items}
    assert kinds == {"event", "preference", "feedback"}
    ev = next(m for m in items if m.kind == "event")
    assert ev.active(now) and not ev.active(now + timedelta(days=3))
    assert not safe("I want to lose weight before the wedding")
    assert extract_rule_based("I want to lose weight before my wedding on Friday.", now) == []


def test_retrieval_prefers_relevant_and_active():
    now = datetime(2026, 11, 21, tzinfo=UTC)
    mem = [MemoryItem("preference", "never suggests oversized hoodies", created_at=now - timedelta(days=40)),
           MemoryItem("event", "wedding on Saturday", created_at=now, expires_at=now + timedelta(days=2)),
           MemoryItem("event", "old party", created_at=now - timedelta(days=20), expires_at=now - timedelta(days=10)),
           MemoryItem("feedback", "loafers were uncomfortable", created_at=now - timedelta(days=5))]
    got = retrieve(mem, "what shoes for the wedding?", k=2, now=now)
    assert got[0].text == "wedding on Saturday"
    assert all(m.text != "old party" for m in retrieve(mem, "party", k=4, now=now))
