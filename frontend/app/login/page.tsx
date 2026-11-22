"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { ErrorNote } from "@/components/shell";
import { Button } from "@/components/ui/button";
import { Input, Label } from "@/components/ui/field";
import { api, token } from "@/lib/api";

export default function Login() {
  const router = useRouter();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [f, setF] = useState({ email: "", password: "", display_name: "Aranya Ghosh", age: "24" });
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault(); setBusy(true); setErr(null);
    try {
      const r = mode === "login"
        ? await api.login(f.email, f.password)
        : await api.register({ email: f.email, password: f.password, display_name: f.display_name, age: Number(f.age) || undefined, gender: "male" });
      token.set(r.access_token);
      router.replace(mode === "register" ? "/onboarding" : "/");
    } catch (x) { setErr(x); } finally { setBusy(false); }
  };

  return (
    <div className="grid min-h-screen md:grid-cols-2">
      <div className="flex flex-col justify-between bg-ink p-10 text-paper">
        <div className="display text-3xl tracking-[0.2em]">ARANYA</div>
        <div>
          <p className="display text-5xl leading-tight md:text-6xl">The AI should know the person before recommending the clothes.</p>
          <p className="mt-6 max-w-md text-sm text-paper/70">Personalized Multimodal Fashion Intelligence — explainable, body-aware, colour-aware, context-aware and preference-adaptive.</p>
        </div>
        <div className="eyebrow !text-paper/50">Research system · v0.1</div>
      </div>
      <form onSubmit={submit} className="flex flex-col justify-center gap-6 p-10 md:p-20">
        <div className="eyebrow">{mode === "login" ? "Welcome back" : "Create your profile"}</div>
        <h1 className="display text-5xl">{mode === "login" ? "Sign in" : "Begin"}</h1>
        {mode === "register" && (
          <div className="grid grid-cols-[1fr_6rem] gap-6">
            <div><Label>Name</Label><Input value={f.display_name} onChange={(e) => setF({ ...f, display_name: e.target.value })} /></div>
            <div><Label>Age</Label><Input value={f.age} onChange={(e) => setF({ ...f, age: e.target.value })} /></div>
          </div>
        )}
        <div><Label>Email</Label><Input type="email" required value={f.email} onChange={(e) => setF({ ...f, email: e.target.value })} /></div>
        <div><Label>Password</Label><Input type="password" required minLength={10} value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} /></div>
        <ErrorNote error={err} />
        <Button size="lg" disabled={busy}>{busy ? "…" : mode === "login" ? "Enter" : "Create account"}</Button>
        <button type="button" className="eyebrow self-start hover:!text-ink" onClick={() => setMode(mode === "login" ? "register" : "login")}>
          {mode === "login" ? "New here? Create an account" : "Have an account? Sign in"}
        </button>
      </form>
    </div>
  );
}
