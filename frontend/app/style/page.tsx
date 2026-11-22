"use client";

import { useEffect, useMemo, useState } from "react";
import { OutfitCard } from "@/components/outfit-card";
import { ErrorNote, PageTitle } from "@/components/shell";
import { Confidence } from "@/components/score";
import { Button } from "@/components/ui/button";
import { Chip, Label, Select } from "@/components/ui/field";
import { api, type Garment, type Look } from "@/lib/api";
import { titleCase } from "@/lib/utils";

const PATTERNS = ["solid", "stripe", "check", "graphic", "textured", "floral", "camo", "other"];
const FITS = ["slim", "regular", "relaxed", "oversized"];

export default function StylePage() {
  const [k, setK] = useState<any>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [draft, setDraft] = useState<any>(null);
  const [anchorItem, setAnchorItem] = useState<string | null>(null);
  const [hints, setHints] = useState<Record<string, string>>({});
  const [occasion, setOccasion] = useState<string | null>(null);
  const [wardrobeOnly, setWardrobeOnly] = useState(false);
  const [useWeather, setUseWeather] = useState(true);
  const [looks, setLooks] = useState<Look[] | null>(null);
  const [ctx, setCtx] = useState<any>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<unknown>(null);

  useEffect(() => {
    api.knowledge().then(setK);
    const p = new URLSearchParams(window.location.search);
    if (p.get("item")) setAnchorItem(p.get("item"));
    if (p.get("wardrobe_only")) setWardrobeOnly(true);
  }, []);

  const g: Garment | null = draft?.garment ?? null;
  const subs = useMemo(() => (k ? Object.entries(k.subcategories as Record<string, any>) : []), [k]);

  const analyze = async (f: File) => {
    setFile(f); setPreview(URL.createObjectURL(f)); setLooks(null); setErr(null); setBusy("Analysing garment…");
    try { setDraft(await api.analyze(f)); } catch (e) { setErr(e); } finally { setBusy(null); }
  };
  const resolve = async () => {
    setBusy("Re-analysing with your corrections…");
    try { setDraft(await api.resolveDraft(draft.draft_id, hints)); setHints({}); } catch (e) { setErr(e); } finally { setBusy(null); }
  };
  const addToWardrobe = async () => {
    if (!g) return;
    const r = await api.addToWardrobe(g, draft.draft_id);
    setAnchorItem(r.id);
  };
  const generate = async () => {
    setBusy("Composing looks for your profile…"); setErr(null);
    try {
      const r = await api.style({
        anchor_item_id: anchorItem ?? undefined, anchor_draft_id: anchorItem ? undefined : draft?.draft_id,
        occasion, wardrobe_only: wardrobeOnly, use_weather: useWeather,
      });
      setLooks(r.looks); setCtx(r.context);
    } catch (e) { setErr(e); } finally { setBusy(null); }
  };

  return (
    <div>
      <PageTitle eyebrow="Style an item" title="One piece. Several ways — for you.">
        Upload a single garment. ARANYA measures its colours, asks a vision model for the rest (with confidence), then builds
        meaningfully different looks scored against your Fashion DNA.
      </PageTitle>

      <section className="grid gap-10 md:grid-cols-[1fr_1.4fr]">
        <label className="flex aspect-[4/5] cursor-pointer items-center justify-center overflow-hidden border border-dashed border-ink-2 bg-paper-2 transition hover:bg-paper">
          {preview ? <img src={preview} alt="Uploaded garment" className="h-full w-full object-contain" /> : (
            <div className="text-center"><div className="display text-3xl">Upload clothing</div><div className="eyebrow mt-2">JPG · PNG · WEBP</div></div>
          )}
          <input type="file" accept="image/*" className="hidden" onChange={(e) => e.target.files?.[0] && analyze(e.target.files[0])} />
        </label>

        <div className="flex flex-col gap-6">
          {anchorItem && !draft && <p className="text-sm">Styling an item from your wardrobe.</p>}
          {draft?.status === "needs_user_input" && (
            <div className="space-y-4">
              <p className="text-sm">{draft.message}</p>
              <div className="flex gap-1.5">{draft.measurements.colors.map((c: any) => <span key={c.hex} className="h-6 w-6 border rule" style={{ background: c.hex }} title={c.name} />)}</div>
              <Label>Garment type</Label>
              <Select value={hints.subcategory ?? ""} onChange={(e) => setHints({ ...hints, subcategory: e.target.value })}>
                <option value="">Select…</option>
                {subs.map(([key, s]) => <option key={key} value={key}>{titleCase(s.label)}</option>)}
              </Select>
              <Button onClick={resolve} disabled={!hints.subcategory}>Continue</Button>
            </div>
          )}
          {g && (
            <div className="fade-in">
              <div className="eyebrow">Garment analysis</div>
              <h2 className="display mt-1 text-4xl">{titleCase(g.name)}</h2>
              <table className="mt-5 w-full text-sm">
                <tbody className="divide-y divide-rule">
                  <Row label="Colour" conf={g.confidence.color} needs={g.needs_confirmation.includes("color")}>
                    <span className="inline-flex items-center gap-2"><span className="h-4 w-4 border rule" style={{ background: g.dominant_color.hex }} />{g.dominant_color.name}</span>
                    {g.secondary_colors.length > 0 && <span className="ml-3 text-mute">+ {g.secondary_colors.map((c) => c.name).join(", ")}</span>}
                  </Row>
                  <Row label="Type" conf={g.confidence.subcategory} needs={g.needs_confirmation.includes("subcategory")}>
                    <Select value={hints.subcategory ?? g.subcategory} onChange={(e) => setHints({ ...hints, subcategory: e.target.value })} className="h-8 w-auto">
                      {subs.map(([key, s]) => <option key={key} value={key}>{titleCase(s.label)}</option>)}
                    </Select>
                  </Row>
                  <Row label="Pattern" conf={g.confidence.pattern} needs={g.needs_confirmation.includes("pattern")}>
                    <Select value={hints.pattern ?? g.pattern} onChange={(e) => setHints({ ...hints, pattern: e.target.value })} className="h-8 w-auto">
                      {PATTERNS.map((p) => <option key={p}>{p}</option>)}
                    </Select>
                  </Row>
                  <Row label="Fit" conf={g.confidence.fit} needs={g.needs_confirmation.includes("fit")}>
                    <Select value={hints.fit ?? g.fit} onChange={(e) => setHints({ ...hints, fit: e.target.value })} className="h-8 w-auto">
                      {FITS.map((p) => <option key={p}>{p}</option>)}
                    </Select>
                  </Row>
                  <Row label="Material" conf={g.confidence.material} needs={g.needs_confirmation.includes("material")}>
                    <input className="bg-transparent outline-none" placeholder="uncertain" defaultValue={g.material ?? ""} onBlur={(e) => e.target.value && setHints({ ...hints, material: e.target.value })} />
                  </Row>
                  <Row label="Formality"><span>{g.formality.toFixed(1)} / 5</span></Row>
                  <Row label="Visual weight"><span>{Math.round(g.visual_weight * 100)}%</span></Row>
                </tbody>
              </table>
              {draft.diagnostics?.perception_error && (
                <p className="mt-3 text-xs text-warn">Vision model unavailable — only measured attributes are shown; please confirm the rest. ({draft.diagnostics.perception_error})</p>
              )}
              <div className="mt-5 flex flex-wrap gap-2">
                {Object.keys(hints).length > 0 && <Button size="sm" variant="outline" onClick={resolve}>Apply corrections</Button>}
                {!anchorItem && <Button size="sm" variant="outline" onClick={addToWardrobe}>Add to wardrobe</Button>}
                {anchorItem && <span className="eyebrow self-center !text-good">In wardrobe ✓</span>}
              </div>
            </div>
          )}

          {(g || anchorItem) && (
            <div className="border-t rule pt-6">
              <Label>Occasion</Label>
              <div className="mt-2 flex flex-wrap gap-2">
                <Chip active={!occasion} onClick={() => setOccasion(null)}>Any</Chip>
                {k && Object.entries(k.occasions as Record<string, any>).map(([key, o]) => (
                  <Chip key={key} active={occasion === key} onClick={() => setOccasion(key)}>{o.label}</Chip>
                ))}
              </div>
              <div className="mt-5 flex flex-wrap gap-2">
                <Chip active={wardrobeOnly} onClick={() => setWardrobeOnly(!wardrobeOnly)}>Use only my wardrobe</Chip>
                <Chip active={useWeather} onClick={() => setUseWeather(!useWeather)}>Today&apos;s weather</Chip>
              </div>
              <Button size="lg" className="mt-6" onClick={generate} disabled={!!busy}>Style it for me</Button>
            </div>
          )}
          {busy && <p className="eyebrow animate-pulse">{busy}</p>}
          <ErrorNote error={err} />
        </div>
      </section>

      {looks && (
        <section className="mt-20 space-y-16">
          <div className="flex flex-wrap items-baseline justify-between gap-4">
            <h2 className="display text-4xl">Your looks</h2>
            <p className="eyebrow">Season {ctx?.season} · weather {ctx?.weather_status} · preference model v{ctx?.preference_model_version}</p>
          </div>
          {looks.map((l, i) => (
            <OutfitCard key={l.id} look={l} index={i}
              onWhyNot={(lk) => { window.location.href = `/why-not?items=${lk.items.filter((x) => x.owned && !x.id.startsWith("anchor:")).map((x) => x.id).join(",")}`; }} />
          ))}
          <Button variant="outline" onClick={generate}>Show another set</Button>
        </section>
      )}
    </div>
  );
}

function Row({ label, conf, needs, children }: { label: string; conf?: number; needs?: boolean; children: React.ReactNode }) {
  return (
    <tr className={needs ? "bg-[#f3e6da]" : ""}>
      <td className="eyebrow w-32 py-2.5">{label}</td>
      <td className="py-2.5">{children}</td>
      <td className="w-24 py-2.5 text-right">{needs && <span className="eyebrow mr-2 !text-warn">confirm</span>}<Confidence value={conf} /></td>
    </tr>
  );
}
