"use client";

import { useEffect, useState } from "react";
import { ErrorNote, PageTitle } from "@/components/shell";
import { Confidence } from "@/components/score";
import { Button } from "@/components/ui/button";
import { Chip, Input, Label, Select } from "@/components/ui/field";
import { api, type InferredT } from "@/lib/api";
import { titleCase } from "@/lib/utils";

const PHYS: [string, string, string[] | null][] = [
  ["frame", "Frame", ["v_taper", "balanced", "straight", "lower_dominant"]],
  ["torso_length", "Torso (vs legs)", ["long", "average", "short"]],
  ["shoulder_structure", "Shoulders", ["narrow", "average", "broad"]],
  ["shoulder_waist_ratio", "Shoulder : waist", null], ["shoulder_hip_ratio", "Shoulder : hip", null],
  ["leg_torso_ratio", "Leg : torso", null], ["height_cm", "Height (cm)", null],
];
const FITS = ["slim", "regular", "relaxed", "oversized"];
const FOOTWEAR = ["white_sneakers", "loafers", "chelsea_boots", "derby_shoes", "chunky_sneakers", "suede_loafers"];

export default function Onboarding() {
  const [k, setK] = useState<any>(null);
  const [dna, setDna] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [bodyDiag, setBodyDiag] = useState<any>(null);
  const [style, setStyle] = useState<any>(null);
  const [city, setCity] = useState("");

  const load = () => api.dna().then((r) => { setDna(r.dna); setStyle(r.dna.style); setCity(r.dna.context.city ?? ""); });
  useEffect(() => { api.knowledge().then(setK); load(); }, []);

  const body = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault(); setBusy("Estimating proportions…"); setErr(null);
    const fd = new FormData(e.currentTarget);
    for (const key of ["side", "back"]) { const f = fd.get(key) as File; if (!f || !f.size) fd.delete(key); }
    for (const key of ["height_cm", "shoulder_cm", "waist_cm", "hip_cm"]) if (!fd.get(key)) fd.delete(key);
    try { const r = await api.onboardBody(fd); setBodyDiag(r.diagnostics); await load(); } catch (x) { setErr(x); } finally { setBusy(null); }
  };
  const color = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault(); setBusy("Analysing colouring under estimated illuminant…"); setErr(null);
    try { await api.onboardColor(new FormData(e.currentTarget)); await load(); } catch (x) { setErr(x); } finally { setBusy(null); }
  };
  const saveStyle = async () => { await api.putStyle(style); await load(); };
  const saveContext = async () => {
    setErr(null);
    try {
      const g = await api.geocode(city);
      await api.putContext({ ...dna.context, city: g.label, latitude: g.latitude, longitude: g.longitude });
      await load();
    } catch (x) { setErr(x); }
  };
  const toggle = (key: string, v: string) =>
    setStyle((s: any) => ({ ...s, [key]: s[key].includes(v) ? s[key].filter((x: string) => x !== v) : [...s[key], v] }));

  if (!dna || !k) return <p className="eyebrow animate-pulse">Loading your Fashion DNA…</p>;
  const p = dna.physical, c = dna.color;
  return (
    <div className="space-y-24">
      <PageTitle eyebrow="Personal Fashion DNA" title="Let ARANYA get to know you.">
        Physical, colour, style and context profiles are kept separate. Every estimate shows its confidence and can be corrected — your corrections always win. Photos are discarded after analysis unless you choose to keep them.
      </PageTitle>
      {busy && <p className="eyebrow animate-pulse">{busy}</p>}
      <ErrorNote error={err} />

      <section className="grid gap-12 md:grid-cols-2">
        <form onSubmit={body} className="space-y-5">
          <div className="eyebrow">01 · Body proportions</div>
          <h2 className="display text-4xl">Full-length photographs</h2>
          <p className="text-sm text-ink-2">Stand straight, arms slightly away from the body, fitted clothing, plain background, camera at waist height.</p>
          {[["front", "Front (required)"], ["side", "Side"], ["back", "Back"]].map(([n, l]) => (
            <div key={n}><Label>{l}</Label><input name={n} type="file" accept="image/*" required={n === "front"} className="text-sm" /></div>
          ))}
          <div className="grid grid-cols-4 gap-4">
            {[["height_cm", "Height"], ["shoulder_cm", "Shoulder"], ["waist_cm", "Waist"], ["hip_cm", "Hip"]].map(([n, l]) => (
              <div key={n}><Label>{l} cm</Label><Input name={n} inputMode="decimal" /></div>
            ))}
          </div>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" name="retain_photos" value="true" /> Keep my photos (otherwise deleted after analysis)</label>
          <Button>Analyse body</Button>
        </form>
        <div>
          <table className="w-full text-sm">
            <tbody className="divide-y divide-rule">
              {PHYS.map(([f, l, opts]) => <AttrRow key={f} label={l} a={p[f]} options={opts}
                onSave={async (v) => { await api.correctPhysical(f, opts ? v : Number(v)); load(); }} />)}
            </tbody>
          </table>
          {bodyDiag && Object.entries(bodyDiag.views).map(([v, d]: any) => (
            <p key={v} className="mt-3 text-xs text-mute">{v}: {d.error ?? d.notes?.join(" ")}</p>
          ))}
          <p className="mt-4 text-xs text-mute">Visual estimates are approximate and never used for health or medical judgements.</p>
        </div>
      </section>

      <section className="grid gap-12 md:grid-cols-2">
        <form onSubmit={color} className="space-y-5">
          <div className="eyebrow">02 · Colour intelligence</div>
          <h2 className="display text-4xl">Face in daylight</h2>
          <p className="text-sm text-ink-2">Diffuse daylight, no filters, no strong coloured walls. Up to four photos improve reliability.</p>
          <input name="photos" type="file" accept="image/*" multiple required className="text-sm" />
          <Button>Analyse colouring</Button>
          <table className="mt-6 w-full text-sm"><tbody className="divide-y divide-rule">
            <AttrRow label="Undertone" a={c.undertone} options={["warm", "neutral", "cool", "olive"]} onSave={async (v) => { await api.correctColor("undertone", v); load(); }} />
            <AttrRow label="Depth (ITA°)" a={c.depth} />
            <AttrRow label="Contrast" a={c.contrast_label} />
            <AttrRow label="Hair" a={c.hair_color} />
            <AttrRow label="Eyes" a={c.eye_color} />
          </tbody></table>
        </form>
        <div>
          {["high", "medium", "low"].map((tier) => (
            <div key={tier} className="mb-6">
              <div className="eyebrow mb-2">{tier} compatibility</div>
              <div className="flex flex-wrap gap-2">
                {c.palette.filter((x: any) => x.tier === tier).map((x: any) => (
                  <button key={x.name} title={`${x.name} · ${x.score}\n${x.reasons.join("; ")}\nClick to cycle tier`}
                    onClick={async () => { const nxt = { high: "medium", medium: "low", low: "high" }[tier]!; await api.overridePalette(x.name, nxt); load(); }}
                    className="group text-left">
                    <span className="block h-10 w-10 border rule" style={{ background: x.hex }} />
                    <span className="mt-1 block w-10 truncate text-[0.6rem] text-mute">{x.name}</span>
                  </button>
                ))}
              </div>
            </div>
          ))}
          <p className="text-xs text-mute">Colour analysis is a stylist heuristic, not scientific certainty. Click a swatch to move it between tiers.</p>
        </div>
      </section>

      {style && (
        <section className="space-y-6">
          <div className="eyebrow">03 · Style preferences</div>
          <h2 className="display text-4xl">What you like</h2>
          <Label>Aesthetics</Label>
          <div className="flex flex-wrap gap-2">{Object.entries(k.aesthetics as Record<string, any>).map(([key, a]) => <Chip key={key} active={style.aesthetics.includes(key)} onClick={() => toggle("aesthetics", key)}>{a.label}</Chip>)}</div>
          <div className="grid gap-6 md:grid-cols-2">
            <div><Label>Preferred fits</Label><div className="flex flex-wrap gap-2">{FITS.map((f) => <Chip key={f} active={style.fits.includes(f)} onClick={() => toggle("fits", f)}>{f}</Chip>)}</div></div>
            <div><Label>Never these fits</Label><div className="flex flex-wrap gap-2">{FITS.map((f) => <Chip key={f} active={style.avoid_fits.includes(f)} onClick={() => toggle("avoid_fits", f)}>{f}</Chip>)}</div></div>
          </div>
          <Label>Footwear you reach for</Label>
          <div className="flex flex-wrap gap-2">{FOOTWEAR.map((f) => <Chip key={f} active={style.footwear.includes(f)} onClick={() => toggle("footwear", f)}>{titleCase(f)}</Chip>)}</div>
          <Label>Colours to avoid</Label>
          <div className="flex flex-wrap gap-1.5">{k.colors.map((x: any) => (
            <button key={x.name} title={x.name} onClick={() => toggle("avoid_colors", x.name)}
              className={`h-7 w-7 border ${style.avoid_colors.includes(x.name) ? "border-warn ring-2 ring-warn" : "rule"}`} style={{ background: x.hex }} />
          ))}</div>
          <Button onClick={saveStyle}>Save style profile</Button>
        </section>
      )}

      <section className="space-y-5">
        <div className="eyebrow">04 · Context</div>
        <h2 className="display text-4xl">Where you live and dress</h2>
        <div className="flex max-w-md items-end gap-4">
          <div className="flex-1"><Label>City (for live weather)</Label><Input value={city} onChange={(e) => setCity(e.target.value)} placeholder="Kolkata" /></div>
          <Button onClick={saveContext}>Save</Button>
        </div>
        {dna.context.latitude && <p className="text-xs text-mute">{dna.context.city} · {dna.context.latitude.toFixed(2)}, {dna.context.longitude.toFixed(2)}</p>}
      </section>
    </div>
  );
}

function AttrRow({ label, a, options, onSave }: { label: string; a: InferredT<any>; options?: string[] | null; onSave?: (v: string) => void }) {
  const [edit, setEdit] = useState(false);
  const [v, setV] = useState<string>(a?.value != null ? String(a.value) : "");
  const shown = a?.value == null ? "—" : typeof a.value === "number" ? a.value.toFixed(2) : titleCase(String(a.value));
  return (
    <tr className={a?.needs_confirmation ? "bg-[#f3e6da]" : ""} title={a?.uncertainty_note}>
      <td className="eyebrow w-40 py-2.5">{label}</td>
      <td className="py-2.5">
        {edit && onSave ? (
          options ? <Select value={v} onChange={(e) => setV(e.target.value)} className="h-8">{options.map((o) => <option key={o} value={o}>{titleCase(o)}</option>)}</Select>
            : <Input value={v} onChange={(e) => setV(e.target.value)} className="h-8" />
        ) : shown}
      </td>
      <td className="py-2.5 text-right text-xs">
        {a?.source === "user" ? <span className="eyebrow">you</span> : <Confidence value={a?.value != null ? a.confidence : undefined} />}
        {onSave && (edit
          ? <button className="eyebrow ml-3 !text-ink" onClick={() => { onSave(v); setEdit(false); }}>Save</button>
          : <button className="eyebrow ml-3 hover:!text-ink" onClick={() => setEdit(true)}>Edit</button>)}
      </td>
    </tr>
  );
}
