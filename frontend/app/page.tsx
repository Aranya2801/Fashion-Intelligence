"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { ScoreBar } from "@/components/score";
import { api } from "@/lib/api";
import { titleCase } from "@/lib/utils";

const TILES = [
  ["/style", "+ Upload clothing", "One photo. Several ways to wear it — for you."],
  ["/wardrobe", "My wardrobe", "Your pieces, analysed and searchable."],
  ["/style?wardrobe_only=1", "Generate outfit", "Only from what you already own."],
  ["/explorer", "Style explorer", "Which aesthetics suit you, and why."],
  ["/looks", "Saved looks", "Recreate, re-score, refine."],
  ["/why-not", "Why not?", "Test an outfit you have in mind."],
];

export default function Dashboard() {
  const [s, setS] = useState<any>(null);
  const [dna, setDna] = useState<any>(null);
  const [weather, setWeather] = useState<any>(null);
  const [learn, setLearn] = useState<any>(null);
  useEffect(() => {
    api.summary().then(setS).catch(() => {});
    api.dna().then(setDna).catch(() => {});
    api.weather().then(setWeather).catch(() => {});
    api.learning().then(setLearn).catch(() => {});
  }, []);
  const d = dna?.dna;
  const high = d?.color?.palette?.filter((p: any) => p.tier === "high").slice(0, 8) ?? [];
  return (
    <div className="fade-in">
      <div className="grid gap-12 md:grid-cols-[1.3fr_1fr]">
        <div>
          <div className="eyebrow">Personal AI Stylist</div>
          <h1 className="display mt-3 text-6xl leading-[1] md:text-8xl">{(s?.name ?? "").toUpperCase()}</h1>
          <p className="mt-6 max-w-lg text-ink-2">I know your profile. Upload a single piece and I will show you the best ways to style it — specifically for you.</p>
          {weather && (
            <p className="eyebrow mt-6">Today · {Math.round(weather.temperature_c)}°C, feels {Math.round(weather.apparent_temperature_c)}° · {Math.round(weather.relative_humidity)}% humidity</p>
          )}
        </div>
        <div className="border-l rule pl-8">
          <div className="eyebrow mb-5">Your Fashion DNA</div>
          {s && (
            <div className="grid gap-3">
              <ScoreBar label="Body profile" value={s.body.completeness} confidence={s.body.confidence / 100} />
              <ScoreBar label="Colour profile" value={s.color.completeness} confidence={s.color.confidence / 100} />
              <ScoreBar label="Style profile" value={s.style.completeness} />
              <p className="mt-2 text-xs text-mute">Completeness of each profile section; * marks low average confidence.</p>
            </div>
          )}
          {d && (
            <dl className="mt-6 grid grid-cols-2 gap-x-6 gap-y-3 text-sm">
              <dt className="eyebrow">Frame</dt><dd>{titleCase(d.physical.frame.value) || "—"}</dd>
              <dt className="eyebrow">Torso</dt><dd>{titleCase(d.physical.torso_length.value) || "—"}</dd>
              <dt className="eyebrow">Undertone</dt><dd>{titleCase(d.color.undertone.value) || "—"}</dd>
              <dt className="eyebrow">Contrast</dt><dd>{titleCase(d.color.contrast_label.value) || "—"}</dd>
              <dt className="eyebrow">Aesthetics</dt><dd>{d.style.aesthetics.map(titleCase).join(", ") || "—"}</dd>
            </dl>
          )}
          {high.length > 0 && (
            <div className="mt-6 flex gap-1.5">{high.map((p: any) => <span key={p.name} title={p.name} className="h-7 w-7 border rule" style={{ background: p.hex }} />)}</div>
          )}
          {learn?.ltr?.active && (
            <div className="mt-6">
              <div className="eyebrow mb-2">What matters to you (learned)</div>
              <p className="text-sm text-ink-2">{Object.entries(learn.ltr.relative_importance as Record<string, number>)
                .sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, v]) => `${k === "color" ? "colour" : k} ${v.toFixed(1)}×`).join(" · ")}</p>
            </div>
          )}
          {s?.needs_confirmation?.length > 0 && (
            <Link href="/onboarding" className="eyebrow mt-6 block !text-warn">{s.needs_confirmation.length} attribute(s) need your confirmation →</Link>
          )}
        </div>
      </div>
      <div className="mt-20 grid border-t rule sm:grid-cols-2 lg:grid-cols-3">
        {TILES.map(([href, t, sub]) => (
          <Link key={t} href={href} className="group border-b rule p-8 transition-colors hover:bg-ink hover:text-paper sm:[&:nth-child(odd)]:border-r lg:[&:not(:nth-child(3n))]:border-r">
            <div className="display text-3xl">{t}</div>
            <p className="mt-3 text-sm text-ink-2 group-hover:text-paper/70">{sub}</p>
          </Link>
        ))}
      </div>
    </div>
  );
}
