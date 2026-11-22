"use client";

import { useEffect, useState } from "react";
import { OutfitCard } from "@/components/outfit-card";
import { ErrorNote, PageTitle } from "@/components/shell";
import { Button } from "@/components/ui/button";
import { api, type Look } from "@/lib/api";
import { cn } from "@/lib/utils";

type Msg = { role: "user" | "assistant"; content: string; looks?: Look[]; mode?: string; plan?: any; faithfulness?: any; recalled?: string[] };
const PROMPTS = ["I have a dinner date tonight.", "Give me three outfits using my black jacket.", "I want something that looks expensive without being flashy.", "I don't want anything oversized."];

export default function Stylist() {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<unknown>(null);
  const [sid, setSid] = useState<string | undefined>();
  const [sessions, setSessions] = useState<any[]>([]);
  const [mems, setMems] = useState<any[]>([]);

  const refresh = () => { api.sessions().then((r) => setSessions(r.sessions)); api.memories().then((r) => setMems(r.memories)); };
  useEffect(refresh, []);

  const open = async (id: string) => {
    const s = await api.session(id);
    setSid(id);
    setMsgs(s.messages.map((m: any) => ({ role: m.role, content: m.content, looks: m.outfits, plan: m.plan, faithfulness: m.faithfulness })));
  };
  const send = async (m: string) => {
    if (!m.trim()) return;
    setMsgs((x) => [...x, { role: "user", content: m }]); setText(""); setBusy(true); setErr(null);
    try {
      const r = await api.chat(m, [], undefined, sid);
      setSid(r.session_id);
      setMsgs((x) => [...x, { role: "assistant", content: r.reply, looks: r.outfits, mode: r.mode, plan: r.plan, faithfulness: r.faithfulness, recalled: r.memories_used }]);
      refresh();
    } catch (e) { setErr(e); } finally { setBusy(false); }
  };

  return (
    <div className="grid gap-12 lg:grid-cols-[16rem_1fr]">
      <aside className="space-y-10 lg:sticky lg:top-28 lg:self-start">
        <div>
          <div className="eyebrow mb-3">Conversations</div>
          <button className="eyebrow mb-2 block hover:!text-ink" onClick={() => { setSid(undefined); setMsgs([]); }}>+ New</button>
          <ul className="space-y-1.5 text-sm">
            {sessions.map((s) => (
              <li key={s.id}><button onClick={() => open(s.id)} className={cn("text-left hover:underline", s.id === sid && "font-semibold")}>{s.title}</button></li>
            ))}
          </ul>
        </div>
        <div>
          <div className="eyebrow mb-3">What I remember</div>
          {mems.length === 0 && <p className="text-xs text-mute">Nothing yet. Mention plans or preferences and I&apos;ll keep them.</p>}
          <ul className="space-y-2 text-xs">
            {mems.map((m) => (
              <li key={m.id} className="group flex gap-2">
                <span className="eyebrow shrink-0">{m.kind}</span><span className="flex-1">{m.text}</span>
                <button title="Forget" className="text-mute opacity-0 group-hover:opacity-100" onClick={async () => { await api.forget(m.id); refresh(); }}>×</button>
              </li>
            ))}
          </ul>
        </div>
      </aside>
      <div className="max-w-4xl">
        <PageTitle eyebrow="AI stylist" title="Ask in your own words.">
          Your Fashion DNA and remembered context are loaded automatically. The stylist plans, calls ARANYA&apos;s engines, then an automated critic checks every garment, score and reason in the reply against the engine output.
        </PageTitle>
        <div className="space-y-10">
          {msgs.map((m, i) => (
            <div key={i} className={m.role === "user" ? "text-right" : ""}>
              <div className="eyebrow mb-1">{m.role === "user" ? "You" : `ARANYA${m.mode === "offline" ? " · offline mode" : ""}`}</div>
              <p className={m.role === "user" ? "display text-2xl" : "whitespace-pre-line leading-relaxed"}>{m.content}</p>
              {m.role === "assistant" && (
                <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[0.7rem] text-mute">
                  {m.faithfulness && (
                    <span className={m.faithfulness.passed ? "text-good" : "text-warn"} title={m.faithfulness.findings?.map((f: any) => f.text).join("\n")}>
                      Grounding {Math.round(m.faithfulness.score * 100)}%{m.faithfulness.revised ? " · revised by critic" : ""}{m.faithfulness.findings?.length ? ` · ${m.faithfulness.findings.length} note(s)` : ""}
                    </span>
                  )}
                  {m.plan && <span>Plan: {m.plan.intent}{m.plan.occasion ? ` · ${m.plan.occasion}` : ""}{m.plan.steps ? ` · ${m.plan.steps.length} step(s)` : ""}</span>}
                  {m.recalled && m.recalled.length > 0 && <span title={m.recalled.join("\n")}>Used {m.recalled.length} memory item(s)</span>}
                </div>
              )}
              {m.looks && m.looks.length > 0 && <div className="mt-8 space-y-12 text-left">{m.looks.map((l, j) => <OutfitCard key={l.id} look={l} index={j} />)}</div>}
            </div>
          ))}
          {busy && <p className="eyebrow animate-pulse">Planning with your profile…</p>}
          <ErrorNote error={err} />
        </div>
        {msgs.length === 0 && (
          <div className="mb-6 flex flex-wrap gap-2">{PROMPTS.map((p) => <Button key={p} size="sm" variant="outline" onClick={() => send(p)}>{p}</Button>)}</div>
        )}
        <form onSubmit={(e) => { e.preventDefault(); send(text); }} className="sticky bottom-4 mt-10 flex gap-3 border border-ink bg-paper p-2">
          <input className="flex-1 bg-transparent px-3 outline-none" placeholder="Make it more masculine and minimal…" value={text} onChange={(e) => setText(e.target.value)} />
          <Button disabled={busy}>Send</Button>
        </form>
      </div>
    </div>
  );
}
