"use client";

import { useEffect, useState } from "react";
import { PageTitle } from "@/components/shell";
import { api } from "@/lib/api";
import { titleCase } from "@/lib/utils";

const RANK: [string, string][] = [
  ["ndcg@5", "NDCG@5"], ["ndcg@5_last3", "NDCG@5 last 3"], ["pairwise_agreement", "Pref. agreement"],
  ["top_look_percentile", "Top-look pct."], ["ild", "Diversity"], ["owned_fraction", "Owned share"],
];
const LEARN: [string, string][] = [["ece_raw", "ECE raw"], ["ece_cal", "ECE calibrated"], ["shown_utility_pct", "Shown-look pct."]];

const cell = (v: any) => (v && typeof v.mean === "number" ? <>{v.mean.toFixed(3)}<span className="text-mute"> ±{v.ci95.toFixed(3)}</span></> : "—");
const pv = (p?: number) => (p === undefined ? "—" : p < 0.001 ? "<0.001" : p.toFixed(3));

export default function Research() {
  const [d, setD] = useState<any>(null);
  const [dna, setDna] = useState<any>(null);
  const [learn, setLearn] = useState<any>(null);
  useEffect(() => { api.experiments().then(setD); api.dna().then(setDna); api.learning().then(setLearn).catch(() => {}); }, []);
  const ex = d?.experiments ?? [];
  const learned = dna?.learned_preferences;
  return (
    <div className="space-y-20">
      <PageTitle eyebrow="Research" title="Ablations, learning & agent evaluation.">
        Offline studies on synthetic users with noisy observed profiles (assumptions and limits in RESEARCH.md). Means over 40 users with 95% CIs; p-values are one-sided paired bootstraps.
      </PageTitle>
      <section className="overflow-x-auto">
        <div className="eyebrow mb-3">Ranking quality</div>
        <table className="w-full min-w-[60rem] text-sm">
          <thead><tr className="border-b border-ink text-left">
            <th className="eyebrow py-3">Experiment</th>{RANK.map(([, l]) => <th key={l} className="eyebrow py-3 text-right">{l}</th>)}
            <th className="eyebrow py-3 text-right">p vs prev.</th>
          </tr></thead>
          <tbody className="divide-y divide-rule">
            {ex.map((e: any) => (
              <tr key={e.id}>
                <td className="py-3"><div className="font-mono text-xs text-mute">{e.id}</div>{e.title}</td>
                {e.status !== "done" ? <td colSpan={RANK.length + 1} className="py-3 text-right text-mute">{e.reason}</td> : <>
                  {RANK.map(([m]) => <td key={m} className="py-3 text-right tabular-nums">{cell(e[m])}</td>)}
                  <td className="py-3 text-right tabular-nums">{pv(e.p_vs_previous_ndcg)}</td>
                </>}
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <section className="overflow-x-auto">
        <div className="eyebrow mb-3">Learning, calibration & exploration</div>
        <table className="w-full min-w-[48rem] text-sm">
          <thead><tr className="border-b border-ink text-left"><th className="eyebrow py-3">Experiment</th>
            {LEARN.map(([, l]) => <th key={l} className="eyebrow py-3 text-right">{l}</th>)}<th className="eyebrow py-3 text-right">Learned importance (× default)</th></tr></thead>
          <tbody className="divide-y divide-rule">
            {ex.filter((e: any) => e.ece_raw).map((e: any) => (
              <tr key={e.id}>
                <td className="py-3">{e.title}</td>
                {LEARN.map(([m]) => <td key={m} className="py-3 text-right tabular-nums">{cell(e[m])}</td>)}
                <td className="py-3 text-right font-mono text-xs">{e.learned_importance_mean ? Object.entries(e.learned_importance_mean).map(([k, v]: any) => `${k} ${v.toFixed(2)}`).join(" · ") : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      {d?.agent_eval && (
        <section className="grid gap-12 md:grid-cols-2">
          <div>
            <div className="eyebrow mb-3">Faithfulness checker · recall per injected defect</div>
            <ul className="space-y-1.5 text-sm">
              {Object.entries(d.agent_eval.checker.recall_by_defect).map(([k, v]: any) => (
                <li key={k} className="flex justify-between"><span>{titleCase(k)}</span><span className="tabular-nums">{(v * 100).toFixed(0)}%</span></li>
              ))}
              <li className="flex justify-between border-t rule pt-1.5"><span>False alarms on faithful replies</span><span className="tabular-nums">{(d.agent_eval.checker.false_alarm_rate * 100).toFixed(1)}%</span></li>
            </ul>
            <p className="mt-2 text-xs text-mute">{d.agent_eval.note}</p>
          </div>
          <div>
            <div className="eyebrow mb-3">Natural-language constraint satisfaction</div>
            <ul className="space-y-1.5 text-sm">
              {Object.entries(d.agent_eval.constraint_satisfaction).map(([k, v]: any) => (
                <li key={k} className="flex justify-between"><span>{titleCase(k)}</span><span className="tabular-nums">{(v * 100).toFixed(0)}% <span className="text-mute">(n={d.agent_eval.constraint_n[k]})</span></span></li>
              ))}
            </ul>
          </div>
        </section>
      )}
      <section className="grid gap-12 md:grid-cols-3">
        {learn && (
          <div>
            <div className="eyebrow mb-4">Your ranking model</div>
            <p className="mb-3 text-sm text-ink-2">{learn.ltr.active ? "Learned from your feedback" : `Using default weights (${learn.ltr.pairs}/10 preference pairs so far)`}</p>
            <ul className="space-y-1.5 text-sm">
              {Object.entries(learn.ltr.relative_importance).map(([k, v]: any) => (
                <li key={k} className="flex justify-between"><span>{k === "color" ? "Colour" : titleCase(k)}</span><span className="tabular-nums">{v.toFixed(2)}×</span></li>
              ))}
            </ul>
            <p className="mt-3 text-xs text-mute">P(like) calibration: {learn.calibration.active ? `active (a=${learn.calibration.a.toFixed(2)}, b=${learn.calibration.b.toFixed(2)})` : `needs ${30 - learn.calibration.n} more ratings`}</p>
          </div>
        )}
        {learned && (["likes", "dislikes"] as const).map((k) => (
          <div key={k}>
            <div className="eyebrow mb-4">Your learned {k}</div>
            {learned[k].length === 0 && <p className="text-sm text-mute">Give feedback on a few looks to train your preference model.</p>}
            <ul className="space-y-2 text-sm">
              {learned[k].map(([f, mu, cert]: [string, number, number]) => (
                <li key={f} className="flex justify-between gap-4"><span className="font-mono text-xs">{f}</span><span className="tabular-nums text-ink-2">μ {mu.toFixed(2)} · {Math.round(cert * 100)}%</span></li>
              ))}
            </ul>
          </div>
        ))}
      </section>
    </div>
  );
}
