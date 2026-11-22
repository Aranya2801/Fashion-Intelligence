"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { ErrorNote, PageTitle } from "@/components/shell";
import { Confidence } from "@/components/score";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { titleCase } from "@/lib/utils";

export default function Wardrobe() {
  const [w, setW] = useState<Awaited<ReturnType<typeof api.wardrobe>> | null>(null);
  const [gaps, setGaps] = useState<any>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<unknown>(null);

  const load = () => api.wardrobe().then(setW).catch(setErr);
  useEffect(() => { load(); }, []);

  const upload = async (files: FileList) => {
    setErr(null);
    for (const f of Array.from(files)) {
      setBusy(`Analysing ${f.name}…`);
      try {
        const d = await api.analyze(f);
        if (d.garment) await api.addToWardrobe(d.garment, d.draft_id);
        else setErr(`${f.name}: garment type unclear — add it via “Style an item” to choose the type.`);
      } catch (e) { setErr(e); }
    }
    setBusy(null); load();
  };

  const uploadWorn = async (f: File) => {
    setErr(null); setBusy("Parsing the outfit into garments…");
    try {
      const r = await api.analyzeWorn(f);
      let added = 0;
      for (const g of r.garments) if (g.garment) { await api.addToWardrobe(g.garment, g.draft_id); added++; }
      const unclear = r.garments.length - added;
      if (unclear) setErr(`${unclear} region(s) need a garment type — open them from “Style an item”.`);
    } catch (e) { setErr(e); }
    setBusy(null); load();
  };

  const runGaps = async () => { setBusy("Computing marginal outfit coverage…"); try { setGaps(await api.gaps()); } finally { setBusy(null); } };

  return (
    <div>
      <PageTitle eyebrow={`Digital wardrobe · ${w?.count ?? 0} pieces`} title="Everything you own, understood.">
        Each item is analysed once and stored with per-attribute confidence and provenance. Corrections you make are logged to calibrate the vision models.
      </PageTitle>
      <div className="mb-10 flex flex-wrap gap-3">
        <label className="inline-flex h-11 cursor-pointer items-center bg-ink px-6 text-[0.7rem] uppercase tracking-[0.2em] text-paper hover:bg-ink-2">
          + Add clothing
          <input type="file" accept="image/*" multiple className="hidden" onChange={(e) => e.target.files && upload(e.target.files)} />
        </label>
        <label className="inline-flex h-11 cursor-pointer items-center border border-ink px-6 text-[0.7rem] uppercase tracking-[0.2em] hover:bg-ink hover:text-paper">
          + From a photo of me wearing it
          <input type="file" accept="image/*" className="hidden" onChange={(e) => e.target.files?.[0] && uploadWorn(e.target.files[0])} />
        </label>
        <Link href="/style?wardrobe_only=1"><Button variant="outline">Create outfit from my wardrobe</Button></Link>
        <Button variant="outline" onClick={runGaps}>Wardrobe gap analysis</Button>
      </div>
      {busy && <p className="eyebrow mb-6 animate-pulse">{busy}</p>}
      <ErrorNote error={err} />

      {gaps && (
        <section className="fade-in mb-16 grid gap-10 border-y rule py-10 md:grid-cols-2">
          <div>
            <div className="eyebrow mb-4">Wardrobe analysis · {gaps.current_high_compatibility_outfits} outfits ≥ {gaps.threshold}</div>
            <ul className="grid grid-cols-2 gap-y-2 text-sm">
              {Object.entries(gaps.category_strength as Record<string, any>).map(([cat, s]) => (
                <li key={cat} className={s.status === "missing" ? "text-warn" : s.status === "strong" ? "" : "text-ink-2"}>
                  {s.status === "strong" ? "✓" : "⚠"} {cat} <span className="text-mute">({s.count}/{s.reference})</span>
                </li>
              ))}
            </ul>
          </div>
          <div>
            <div className="eyebrow mb-4">Highest-impact additions</div>
            <ol className="space-y-3">
              {gaps.recommendations.map((r: any) => (
                <li key={r.item} className="text-sm">
                  <span className="display text-xl">{titleCase(r.item)}</span><br />
                  <span className="text-ink-2">Would unlock {r.unlocks} additional high-compatibility outfits (mean {r.mean_score_unlocked}).</span>
                </li>
              ))}
            </ol>
          </div>
        </section>
      )}

      <div className="space-y-14">
        {w && Object.entries(w.categories).filter(([, xs]) => xs.length).map(([cat, xs]) => (
          <section key={cat}>
            <h2 className="display mb-5 text-3xl">{cat}</h2>
            <div className="grid grid-cols-2 gap-6 md:grid-cols-4 lg:grid-cols-5">
              {xs.map((x) => (
                <div key={x.id} className="group">
                  <div className="relative aspect-[4/5] border rule" style={{ background: x.garment.dominant_color.hex }}>
                    {x.image_id && <AuthImage id={x.image_id} />}
                    <div className="absolute inset-x-0 bottom-0 flex translate-y-2 gap-2 bg-paper/95 p-2 opacity-0 transition group-hover:translate-y-0 group-hover:opacity-100">
                      <Link href={`/style?item=${x.id}`} className="eyebrow !text-ink hover:underline">Style</Link>
                      <button className="eyebrow ml-auto hover:!text-warn" onClick={async () => { await api.deleteItem(x.id); load(); }}>Remove</button>
                    </div>
                  </div>
                  <div className="mt-2 text-sm">{titleCase(x.name)}</div>
                  <div className="flex items-center justify-between text-xs text-mute">
                    <span>{x.garment.fit} · {x.garment.pattern}</span><Confidence value={x.garment.confidence?.subcategory} />
                  </div>
                </div>
              ))}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}

function AuthImage({ id }: { id: string }) {
  const [src, setSrc] = useState<string | null>(null);
  useEffect(() => {
    let url: string | null = null;
    const t = window.localStorage.getItem("aranya.token");
    fetch(api.imageUrl(id), { headers: t ? { Authorization: `Bearer ${t}` } : {} })
      .then((r) => (r.ok ? r.blob() : null)).then((b) => { if (b) { url = URL.createObjectURL(b); setSrc(url); } });
    return () => { if (url) URL.revokeObjectURL(url); };
  }, [id]);
  return src ? <img src={src} alt="" className="absolute inset-0 h-full w-full object-cover" /> : null;
}
