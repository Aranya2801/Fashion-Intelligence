"use client";

import { useState } from "react";
import { api, type Look } from "@/lib/api";
import { titleCase } from "@/lib/utils";
import { FlatLay } from "./flatlay";
import { BigScore, ScoreBar } from "./score";
import { Button } from "./ui/button";

const ROLE_LABEL: Record<string, string> = {
  best_overall: "Best Overall", minimal: "Aesthetic / Minimal", smart_casual: "Smart Casual",
  street: "Street / Trend", experimental: "Experimental",
};
const DIMS = ["body", "color", "style", "occasion", "weather", "preference"];
const FEEDBACK = [
  { k: "love", label: "♥ Love" }, { k: "like", label: "Like" },
  { k: "dislike", label: "Don't like" }, { k: "never", label: "Never" },
];
const DIRECTIVES = [
  ["more_minimal", "More minimal"], ["more_premium", "More premium"], ["date", "For a date"],
  ["hot_weather", "Hot weather"], ["more_structured", "Sharper"], ["office", "Office"],
];

export function OutfitCard({ look: initial, index, onWhyNot, onReplace }: {
  look: Look; index: number; onWhyNot?: (l: Look) => void; onReplace?: (l: Look) => void;
}) {
  const [look, setLook] = useState(initial);
  const [fb, setFb] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [showModify, setShowModify] = useState(false);
  const [showEvidence, setShowEvidence] = useState(false);

  const send = async (k: string) => { setFb(k); await api.feedback(look.id, k); };
  const save = async () => setLook(await api.patchOutfit(look.id, { saved: !look.saved }));
  const modify = async (d: string) => {
    setBusy(true);
    try { const l = await api.modify(look.id, d); setLook(l); onReplace?.(l); setFb(null); } finally { setBusy(false); setShowModify(false); }
  };

  return (
    <article className="fade-in grid gap-8 border-t rule pt-8 md:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <div>
        <div className="eyebrow">Look #{String(index + 1).padStart(2, "0")} · {ROLE_LABEL[look.role ?? ""] ?? "Look"}</div>
        <h3 className="display mt-2 text-4xl">{titleCase(look.aesthetic)}</h3>
        <FlatLay items={look.items} className="mt-6 w-full max-w-sm" />
        <ul className="mt-6 divide-y divide-rule border-y rule">
          {look.items.map((i) => (
            <li key={i.id} className="flex items-center gap-3 py-2 text-sm">
              <span className="h-4 w-4 shrink-0 border rule" style={{ background: i.hex }} />
              <span className="flex-1">{titleCase(i.name)}</span>
              {!i.owned && <span className="eyebrow !text-accent">Suggested</span>}
            </li>
          ))}
        </ul>
      </div>
      <div className="flex flex-col gap-7">
        <div className="flex items-end justify-between gap-6">
          <BigScore value={look.overall} />
          <div className="text-right text-sm">
            <div className="eyebrow">Style · Comfort</div>
            <div className="tabular-nums">{Math.round(look.style_score)} · {look.comfort_score === null ? "—" : Math.round(look.comfort_score)}</div>
          </div>
        </div>
        <p className="display text-xl italic text-ink-2">{look.verdict}</p>
        <div className="grid gap-2.5">
          {DIMS.map((d) => <ScoreBar key={d} label={d === "color" ? "Colour" : titleCase(d)} value={look.breakdown[d] ?? 0} confidence={look.confidence[d]} />)}
        </div>
        <section>
          <div className="eyebrow mb-3">Why it works</div>
          <ul className="space-y-2 text-[0.95rem] leading-relaxed">
            {look.why_it_works.slice(0, 6).map((t, i) => <li key={i} className="pl-4 -indent-4">— {t}</li>)}
          </ul>
          {look.issues.length > 0 && (
            <>
              <div className="eyebrow mb-2 mt-5">Trade-offs</div>
              <ul className="space-y-1 text-sm text-ink-2">
                {look.issues.slice(0, 3).map((e, i) => <li key={i}>· {e.text}</li>)}
              </ul>
            </>
          )}
          <button className="eyebrow mt-4 underline-offset-4 hover:underline" onClick={() => setShowEvidence(!showEvidence)}>
            {showEvidence ? "Hide" : "Show"} full evidence
          </button>
          {showEvidence && (
            <div className="mt-3 grid gap-3 font-mono text-[0.7rem] text-ink-2">
              {Object.entries(look.evidence).map(([dim, ev]) => (
                <div key={dim}>
                  <div className="uppercase">{dim} · weight {look.weights[dim]}</div>
                  {ev.map((e, i) => <div key={i}>{e.effect > 0 ? "+" : ""}{e.effect.toFixed(1)}  {e.rule} — {e.text}</div>)}
                </div>
              ))}
              <p className="text-mute">{look.framework_note}</p>
            </div>
          )}
        </section>
        <div className="flex flex-wrap gap-2">
          {FEEDBACK.map((f) => (
            <Button key={f.k} size="sm" variant={fb === f.k ? "primary" : "outline"} onClick={() => send(f.k)}>{f.label}</Button>
          ))}
        </div>
        <div className="flex flex-wrap gap-2 border-t rule pt-5">
          <Button size="sm" onClick={save}>{look.saved ? "Saved ✓" : "Save look"}</Button>
          <Button size="sm" variant="outline" onClick={() => setShowModify(!showModify)} disabled={busy}>{busy ? "Re-styling…" : "Modify"}</Button>
          {onWhyNot && <Button size="sm" variant="outline" onClick={() => onWhyNot(look)}>Why not?</Button>}
        </div>
        {showModify && (
          <div className="flex flex-wrap gap-2">
            {DIRECTIVES.map(([k, l]) => <Button key={k} size="sm" variant="ghost" onClick={() => modify(k)}>{l}</Button>)}
          </div>
        )}
      </div>
    </article>
  );
}
