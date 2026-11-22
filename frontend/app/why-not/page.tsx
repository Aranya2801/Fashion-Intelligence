"use client";

import { useEffect, useState } from "react";
import { OutfitCard } from "@/components/outfit-card";
import { ErrorNote, PageTitle } from "@/components/shell";
import { BigScore } from "@/components/score";
import { Button } from "@/components/ui/button";
import { Chip } from "@/components/ui/field";
import { api, type EvidenceT, type Look } from "@/lib/api";
import { titleCase } from "@/lib/utils";

export default function WhyNot() {
  const [w, setW] = useState<any>(null);
  const [sel, setSel] = useState<string[]>([]);
  const [res, setRes] = useState<{ original: Look; alternative: Look | null; main_issues: EvidenceT[]; swaps: any[] } | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.wardrobe().then(setW);
    const p = new URLSearchParams(window.location.search).get("items");
    if (p) setSel(p.split(",").filter(Boolean));
  }, []);
  const toggle = (id: string) => setSel((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));
  const run = async () => {
    setBusy(true); setErr(null);
    try { setRes(await api.whyNot({ item_ids: sel })); } catch (e) { setErr(e); } finally { setBusy(false); }
  };

  return (
    <div>
      <PageTitle eyebrow="Why not?" title="Propose an outfit. Get an honest verdict.">
        Select pieces from your wardrobe. ARANYA scores the combination, names the main issues, and searches for the smallest change that fixes them.
      </PageTitle>
      <div className="space-y-6">
        {w && Object.entries(w.categories as Record<string, any[]>).filter(([, xs]) => xs.length).map(([cat, xs]) => (
          <div key={cat}>
            <div className="eyebrow mb-2">{cat}</div>
            <div className="flex flex-wrap gap-2">
              {xs.map((x) => (
                <Chip key={x.id} active={sel.includes(x.id)} onClick={() => toggle(x.id)}>
                  <span className="mr-2 inline-block h-2.5 w-2.5 align-middle" style={{ background: x.garment.dominant_color.hex }} />{x.name}
                </Chip>
              ))}
            </div>
          </div>
        ))}
      </div>
      <Button size="lg" className="mt-8" disabled={sel.length < 2 || busy} onClick={run}>{busy ? "Evaluating…" : "Evaluate"}</Button>
      <ErrorNote error={err} />

      {res && (
        <div className="fade-in mt-16 space-y-14">
          <section className="grid gap-10 border-y rule py-10 md:grid-cols-3">
            <BigScore value={res.original.overall} label="Your outfit" />
            <div className="md:col-span-2">
              <div className="eyebrow mb-3">Main issues</div>
              <ol className="list-decimal space-y-2 pl-5">
                {res.main_issues.map((e, i) => <li key={i}>{e.text} <span className="text-xs text-mute">({e.dimension}, {e.effect.toFixed(1)})</span></li>)}
                {res.main_issues.length === 0 && <li>No significant issues found — this combination already works for you.</li>}
              </ol>
            </div>
          </section>
          {res.alternative && (
            <section>
              <div className="eyebrow mb-2">Better alternative · {res.original.overall} → {res.alternative.overall}</div>
              <ul className="mb-8 text-lg">
                {res.swaps.map((s, i) => (
                  <li key={i} className="display">Swap {titleCase(s.removed)} → {titleCase(s.added)}{!s.added_owned && " (not owned)"} <span className="text-mute">+{s.gain}</span></li>
                ))}
              </ul>
              <OutfitCard look={res.alternative} index={0} />
            </section>
          )}
        </div>
      )}
    </div>
  );
}
