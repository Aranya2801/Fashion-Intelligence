"""
Natural-language AI stylist (Claude tool-use agent).

Claude never invents outfits or scores: it calls ARANYA's engines as tools
(generation, evaluation, modification, wardrobe search, weather, preference
updates) and writes the reply from the tool results. The Personal Fashion DNA
summary is injected as system context so the user never repeats themselves.

Without an API key the endpoint runs an explicit *offline mode*: the rule-based
preference parser maps the message to a directive/occasion, the same engines
run, and the reply is assembled from their evidence (and labelled as such).
"""
from __future__ import annotations

import json
import logging
from datetime import UTC

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.core.types import Outfit, OutfitEvaluation, PersonalFashionDNA
from ai.knowledge.aesthetics import AESTHETICS
from ai.knowledge.occasions import OCCASIONS
from ai.llm.claude import ClaudeClient, to_json
from ai.personalization.nl_preferences import ClaudePreferenceParser, RulePreferenceParser, apply_delta
from ai.ranking.ranker import RecommendationContext, evaluate
from ai.recommendation.generator import OutfitGenerator
from app.models.entities import OutfitRow, User
from app.services import dna as dna_svc
from app.services import recommend as rec_svc
from app.services import wardrobe as wd_svc

log = logging.getLogger("aranya.stylist")
MAX_TOOL_ROUNDS = 5

TOOLS = [
    {"name": "generate_looks", "description": "Generate personalised outfits, optionally around one wardrobe item.",
     "input_schema": {"type": "object", "properties": {
         "anchor_item_id": {"type": "string"}, "occasion": {"type": "string", "enum": sorted(OCCASIONS)},
         "aesthetics": {"type": "array", "items": {"type": "string", "enum": sorted(AESTHETICS)}},
         "wardrobe_only": {"type": "boolean"}, "n": {"type": "integer", "minimum": 1, "maximum": 5}}}},
    {"name": "evaluate_outfit", "description": "Score an outfit made of wardrobe item ids (the WHY NOT? analysis).",
     "input_schema": {"type": "object", "properties": {"item_ids": {"type": "array", "items": {"type": "string"}},
                                                       "aesthetic": {"type": "string", "enum": sorted(AESTHETICS)}},
                      "required": ["item_ids"]}},
    {"name": "modify_outfit", "description": "Re-optimise a previously returned outfit under a directive.",
     "input_schema": {"type": "object", "properties": {
         "outfit_id": {"type": "string"},
         "directive": {"type": "string", "enum": sorted(OutfitGenerator.DIRECTIVES)}}, "required": ["outfit_id", "directive"]}},
    {"name": "search_wardrobe", "description": "List wardrobe items, optionally filtered.",
     "input_schema": {"type": "object", "properties": {"slot": {"type": "string"}, "color": {"type": "string"},
                                                       "text": {"type": "string"}}}},
    {"name": "update_preferences", "description": "Persist a preference the USER explicitly stated (e.g. 'no oversized').",
     "input_schema": {"type": "object", "properties": {"statement": {"type": "string"}}, "required": ["statement"]}},
]


def dna_summary(dna: PersonalFashionDNA, wardrobe_size: int) -> str:
    p, c, s = dna.physical, dna.color, dna.style

    def v(x):
        return f"{x.value} (conf {x.confidence:.2f})" if x.is_known else "unknown"

    high = [x.name for x in c.palette if x.tier == "high"][:10]
    low = [x.name for x in c.palette if x.tier == "low"][:8]
    return (
        f"USER: {dna.display_name}, age {dna.age or '?'}.\n"
        f"PHYSICAL: frame {v(p.frame)}; torso {v(p.torso_length)}; shoulders {v(p.shoulder_structure)}; "
        f"height {v(p.height_cm)}.\n"
        f"COLOUR: undertone {v(c.undertone)}; depth {v(c.depth)}; contrast {v(c.contrast_label)}; "
        f"high-compatibility: {', '.join(high) or 'n/a'}; lower: {', '.join(low) or 'n/a'}.\n"
        f"STYLE: aesthetics {s.aesthetics}; fits {[f.value for f in s.fits]}; avoid fits {[f.value for f in s.avoid_fits]}; "
        f"avoid colours {s.avoid_colors}; formality {s.formality_range}.\n"
        f"CONTEXT: {dna.context.city or 'unknown city'}; occasions {dna.context.occasions}. Wardrobe items: {wardrobe_size}.\n"
        f"NEVER: {[f'{x.kind}:{x.value}' for x in dna.constraints]}"
    )


SYSTEM = """You are ARANYA, a senior personal stylist for one specific person whose profile is below.
Rules:
- Use tools for every outfit or score. Never invent garments, scores or analysis results.
- Ground every explanation in the tool evidence and the profile (proportions, colouring, preferences).
- Prefer the user's own wardrobe; clearly mark suggested pieces they do not own.
- Scores are decision support, not objective truth; say so if the user treats them as absolute.
- Do not comment on weight, health or attractiveness. Be concise, specific and warm.

PROFILE
{profile}"""


class Stylist:
    def __init__(self, db: Session, user: User, client: ClaudeClient | None = None):
        self.db, self.user = db, user
        self.client = client or ClaudeClient()
        self.produced: list[dict] = []

    async def _ctx(self, occasion=None) -> RecommendationContext:
        ctx, self.meta = await rec_svc.build_context(self.db, self.user, occasion=occasion, use_weather=True)
        return ctx

    # ----------------------------------------------------------------- tools
    async def tool(self, name: str, args: dict) -> dict:
        wardrobe = wd_svc.wardrobe_garments(self.db, self.user.id)
        by_id = {g.id: g for g in wardrobe}
        if name == "generate_looks":
            ctx = await self._ctx(args.get("occasion"))
            anchor = by_id.get(args.get("anchor_item_id") or "")
            looks = OutfitGenerator(ctx).generate(anchor, wardrobe, wardrobe_only=bool(args.get("wardrobe_only")),
                                                  aesthetics=args.get("aesthetics") or None)
            looks = looks[: int(args.get("n") or 3)]
            return self._persist("chat", looks)
        if name == "evaluate_outfit":
            ctx = await self._ctx()
            items = [by_id[i] for i in args["item_ids"] if i in by_id]
            if not items:
                return {"error": "none of these ids are in the wardrobe"}
            ev = evaluate(Outfit(items=items, target_aesthetic=args.get("aesthetic")), ctx, args.get("aesthetic"))
            return self._persist("why_not", [ev])
        if name == "modify_outfit":
            row = self.db.get(OutfitRow, args["outfit_id"])
            if row is None or row.user_id != self.user.id:
                return {"error": "unknown outfit_id"}
            ctx = await self._ctx()
            base = OutfitEvaluation.model_validate(row.evaluation).outfit
            ev = OutfitGenerator(ctx).modify(base, args["directive"], wardrobe)
            return self._persist("modify", [ev])
        if name == "search_wardrobe":
            out = []
            for g in wardrobe:
                if args.get("slot") and g.slot.value != args["slot"]:
                    continue
                if args.get("color") and args["color"].lower() not in g.dominant_color.name:
                    continue
                if args.get("text") and args["text"].lower() not in g.label().lower():
                    continue
                out.append({"id": g.id, "name": g.label(), "slot": g.slot.value, "fit": g.fit.value})
            return {"items": out[:40]}
        if name == "update_preferences":
            dna = dna_svc.load_dna(self.db, self.user)
            parser = ClaudePreferenceParser(self.client) if self.client.available else RulePreferenceParser()
            delta = parser.parse(args["statement"])
            style, cons = apply_delta(dna.style, dna.constraints, delta)
            dna_svc.save_style(self.db, self.user.id, style)
            dna_svc.save_constraints(self.db, self.user.id, cons)
            return {"applied": {"avoid_fits": delta.avoid_fits, "avoid_colors": delta.avoid_colors,
                                "add_aesthetics": delta.add_aesthetics,
                                "never": [f"{c.kind}:{c.value}" for c in delta.constraints]}}
        return {"error": f"unknown tool {name}"}

    def _persist(self, kind: str, evals: list[OutfitEvaluation]) -> dict:
        _, rows = rec_svc.persist(self.db, self.user, kind, evals, getattr(self, "meta", {}))
        ser = [rec_svc.serialize(r) for r in rows]
        self.produced += ser
        # compact view for the model (keeps tokens low, keeps evidence)
        return {"outfits": [{"outfit_id": s["id"], "role": s["role"], "aesthetic": s["aesthetic"],
                             "overall": s["overall"], "comfort": s["comfort_score"], "breakdown": s["breakdown"],
                             "items": [f"{i['name']}{'' if i['owned'] else ' (not owned)'}" for i in s["items"]],
                             "why": s["why_it_works"][:5], "issues": [x["text"] for x in s["issues"][:4]],
                             "verdict": s["verdict"]} for s in ser]}

    # ------------------------------------------------------------------ memory
    def _memories(self) -> list:
        from ai.agent.memory import MemoryItem
        from app.models.entities import StylistMemory

        rows = self.db.scalars(select(StylistMemory).where(StylistMemory.user_id == self.user.id)).all()
        return [MemoryItem(r.kind, r.text, created_at=_aware(r.created_at), expires_at=_aware(r.expires_at), id=r.id)
                for r in rows]

    def _remember(self, message: str, session_id: str) -> list:
        from ai.agent.memory import extract_rule_based, extract_with_claude
        from app.models.entities import StylistMemory

        try:
            items = extract_with_claude(self.client, message) if self.client.available else extract_rule_based(message)
        except Exception:
            log.exception("memory extraction failed; falling back to rules")
            items = extract_rule_based(message)
        existing = {m.text.lower() for m in self._memories()}
        for m in items:
            if m.text.lower() not in existing:
                self.db.add(StylistMemory(user_id=self.user.id, kind=m.kind, text=m.text, expires_at=m.expires_at,
                                          source_session_id=session_id))
        return items

    def _session(self, session_id: str | None, message: str):
        from app.models.entities import StylistSession

        sess = self.db.get(StylistSession, session_id) if session_id else None
        if sess is None or sess.user_id != self.user.id:
            sess = StylistSession(user_id=self.user.id, title=message[:80])
            self.db.add(sess)
            self.db.flush()
        return sess

    # ------------------------------------------------------------------ chat
    async def chat(self, message: str, history: list[dict], anchor_item_id: str | None = None,
                   session_id: str | None = None) -> dict:
        from ai.agent.faithfulness import check_reply
        from ai.agent.memory import render, retrieve
        from app.models.entities import StylistMessage

        wardrobe = wd_svc.wardrobe_garments(self.db, self.user.id)
        dna = dna_svc.load_dna(self.db, self.user)
        sess = self._session(session_id, message)
        if not history:
            history = [{"role": m.role, "content": m.content} for m in sess.messages[-12:]]
        recalled = retrieve(self._memories(), message)
        new_mem = self._remember(message, sess.id)
        self.db.add(StylistMessage(session_id=sess.id, role="user", content=message))

        if self.client.available:
            out = await self._agentic(message, history, anchor_item_id, dna, wardrobe, render(recalled))
        else:
            out = await self._offline(message, anchor_item_id)
        profile = {"undertone": dna.color.undertone.value, "frame": dna.physical.frame.value}
        report = check_reply(out["reply"], self.produced, [g.label() for g in wardrobe], profile)
        out["faithfulness"] = out.get("faithfulness") or report.as_dict()
        self.db.add(StylistMessage(session_id=sess.id, role="assistant", content=out["reply"],
                                   outfit_ids=[o["id"] for o in self.produced], plan=out.get("plan"),
                                   faithfulness=out["faithfulness"]))
        out.update({"session_id": sess.id, "memories_used": [m.text for m in recalled],
                    "memories_saved": [f"[{m.kind}] {m.text}" for m in new_mem]})
        return out

    async def _agentic(self, message, history, anchor_item_id, dna, wardrobe, memory_text) -> dict:
        """PLAN → ACT (tool loop) → CRITIQUE (faithfulness) → REVISE (once if needed)."""
        from ai.agent.faithfulness import check_reply

        profile_txt = dna_summary(dna, len(wardrobe))
        plan = self.client.structured(
            system=PLANNER_SYSTEM.format(profile=profile_txt, memory=memory_text),
            content=message + (f"\n[User is looking at wardrobe item {anchor_item_id}]" if anchor_item_id else ""),
            tool_name="plan", schema=PLAN_SCHEMA, max_tokens=700)
        if plan.get("clarifying_question"):
            return {"reply": plan["clarifying_question"], "outfits": [], "mode": "claude", "plan": plan}
        system = SYSTEM.format(profile=profile_txt) + f"\n\nREMEMBERED CONTEXT\n{memory_text}\n\nPLAN\n{to_json(plan)}"
        msgs = [*history[-12:], {"role": "user", "content": message + (
            f"\n\n[Context: the user is looking at wardrobe item {anchor_item_id}]" if anchor_item_id else "")}]
        reply = await self._tool_loop(system, msgs)
        profile = {"undertone": dna.color.undertone.value, "frame": dna.physical.frame.value}
        rep = check_reply(reply, self.produced, [g.label() for g in wardrobe], profile)
        revised = False
        if rep.violations or len(rep.findings) > 2:
            msgs2 = [*msgs, {"role": "assistant", "content": reply},
                     {"role": "user", "content": "[Automated critic] Your reply has grounding problems:\n"
                      + rep.critique() + "\nRewrite the reply using ONLY garments, scores and reasons that appear in "
                      "the tool results above. Do not call tools again."}]
            resp = self.client.chat(system=system, messages=msgs2, max_tokens=1200)
            candidate = "".join(getattr(b, "text", "") for b in resp.content)
            rep2 = check_reply(candidate, self.produced, [g.label() for g in wardrobe], profile)
            if rep2.score >= rep.score:
                reply, rep, revised = candidate, rep2, True
        f = rep.as_dict()
        f["revised"] = revised
        return {"reply": reply, "outfits": self.produced, "mode": "claude", "plan": plan, "faithfulness": f}

    async def _tool_loop(self, system: str, msgs: list[dict]) -> str:
        for _ in range(MAX_TOOL_ROUNDS):
            resp = self.client.chat(system=system, messages=msgs, tools=TOOLS, max_tokens=1500)
            uses = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
            if not uses:
                return "".join(getattr(b, "text", "") for b in resp.content)
            msgs.append({"role": "assistant", "content": [b.model_dump() for b in resp.content]})
            results = []
            for u in uses:
                try:
                    out = await self.tool(u.name, dict(u.input))
                except Exception as exc:
                    log.exception("tool %s failed", u.name)
                    out = {"error": f"{type(exc).__name__}: {exc}"}
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": json.dumps(out, default=str)})
            msgs.append({"role": "user", "content": results})
        return "I couldn't finish that request within the tool budget."

    async def _offline(self, message: str, anchor_item_id: str | None) -> dict:
        delta = RulePreferenceParser().parse(message)
        notes = []
        if delta.avoid_fits or delta.avoid_colors or delta.constraints:
            r = await self.tool("update_preferences", {"statement": message})
            a = r["applied"]
            parts = [f"avoid {', '.join(a['avoid_fits'])} fits" if a["avoid_fits"] else "",
                     f"avoid {', '.join(a['avoid_colors'])}" if a["avoid_colors"] else "",
                     f"never: {', '.join(a['never'])}" if a["never"] else ""]
            notes.append("Saved to your style profile: " + "; ".join(p for p in parts if p) + ".")
        aes = None
        directive_map = OutfitGenerator.DIRECTIVES
        if delta.directive and "aesthetic" in directive_map[delta.directive]:
            aes = [directive_map[delta.directive]["aesthetic"]]
        occasion = delta.occasion or directive_map.get(delta.directive or "", {}).get("occasion")
        res = await self.tool("generate_looks", {"anchor_item_id": anchor_item_id, "occasion": occasion,
                                                 "aesthetics": aes, "n": 3})
        lines = ["Offline mode (no language model configured) — results come directly from the ARANYA engines."]
        lines += notes
        for o in res["outfits"]:
            lines.append(f"• {o['aesthetic'].replace('_', ' ').title()} — {o['overall']}/100: {', '.join(o['items'])}.")
            if o["why"]:
                lines.append(f"  Why: {o['why'][0]}")
        plan = {"intent": "generate", "occasion": occasion, "aesthetics": aes, "steps": ["generate_looks"],
                "planner": "rules"}
        return {"reply": "\n".join(lines), "outfits": self.produced, "mode": "offline", "plan": plan}


def _aware(dt):

    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["generate", "evaluate", "modify", "preference_update", "advice", "wardrobe_query"]},
        "occasion": {"type": ["string", "null"], "enum": [None] + sorted(OCCASIONS)},
        "aesthetics": {"type": "array", "items": {"type": "string", "enum": sorted(AESTHETICS)}},
        "constraints": {"type": "array", "items": {"type": "string"}},
        "steps": {"type": "array", "items": {"type": "object", "properties": {
            "tool": {"type": "string", "enum": [t["name"] for t in TOOLS]}, "purpose": {"type": "string"}},
            "required": ["tool", "purpose"]}},
        "clarifying_question": {"type": ["string", "null"],
                                "description": "Only if the request cannot be served without it"},
    },
    "required": ["intent", "steps"],
}

PLANNER_SYSTEM = """You plan, you do not answer. Given the user's message, their profile and remembered context,
decide the intent, the occasion (use remembered events: 'tonight' + a remembered dinner → dinner), aesthetic
targets, explicit constraints, and the minimal sequence of tool calls. Ask a clarifying question only when
no reasonable default exists.

PROFILE
{profile}

REMEMBERED CONTEXT
{memory}"""
