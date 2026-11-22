"use client";

import { useEffect, useState } from "react";
import { PageTitle } from "@/components/shell";
import { api } from "@/lib/api";

export default function Explorer() {
  const [rows, setRows] = useState<any[] | null>(null);
  useEffect(() => { api.aesthetics().then((r) => setRows(r.aesthetics)); }, []);
  return (
    <div>
      <PageTitle eyebrow="Aesthetic engine" title="Not every aesthetic suits everyone.">
        For each aesthetic, ARANYA builds the best outfit it can from your wardrobe and the canonical catalogue, then combines body, colour and style compatibility with your declared and learned affinity.
      </PageTitle>
      {!rows && <p className="eyebrow animate-pulse">Searching sixteen aesthetics…</p>}
      <div className="divide-y divide-rule border-y rule">
        {rows?.map((r, i) => (
          <div key={r.aesthetic} className="fade-in grid grid-cols-[3rem_1fr_4rem] items-center gap-6 py-4 md:grid-cols-[3rem_16rem_1fr_4rem]" style={{ animationDelay: `${i * 30}ms` }}>
            <span className="font-mono text-xs text-mute">{String(i + 1).padStart(2, "0")}</span>
            <span className="display text-2xl">{r.label}{r.declared && <span className="eyebrow ml-2 align-middle">declared</span>}</span>
            <div className="relative hidden h-[3px] bg-rule md:block"><div className="absolute inset-y-0 left-0 bg-ink" style={{ width: `${r.compatibility}%` }} /></div>
            <span className="text-right tabular-nums">{Math.round(r.compatibility)}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}
