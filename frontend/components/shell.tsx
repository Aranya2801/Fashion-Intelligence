"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { api, token } from "@/lib/api";
import { cn } from "@/lib/utils";

const NAV = [
  ["/", "Atelier"], ["/style", "Style an item"], ["/wardrobe", "Wardrobe"], ["/why-not", "Why not?"],
  ["/explorer", "Style explorer"], ["/looks", "Saved looks"], ["/stylist", "Stylist"], ["/onboarding", "Fashion DNA"],
  ["/research", "Research"],
];

export function Shell({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  const router = useRouter();
  const [name, setName] = useState<string | null>(null);

  useEffect(() => {
    if (path === "/login") return;
    if (!token.get()) { router.replace("/login"); return; }
    api.me().then((u) => setName(u.display_name)).catch(() => router.replace("/login"));
  }, [path, router]);

  if (path === "/login") return <>{children}</>;
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b rule bg-paper/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center gap-8 px-6 py-4">
          <Link href="/" className="display text-2xl tracking-[0.18em]">ARANYA</Link>
          <nav className="hidden flex-1 gap-5 xl:flex">
            {NAV.map(([href, label]) => (
              <Link key={href} href={href}
                className={cn("eyebrow whitespace-nowrap transition-colors hover:!text-ink", path === href && "!text-ink")}>{label}</Link>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-4">
            <span className="eyebrow hidden whitespace-nowrap 2xl:inline">{name}</span>
            <button className="eyebrow whitespace-nowrap hover:!text-ink" onClick={() => { token.clear(); router.replace("/login"); }}>Sign out</button>
          </div>
        </div>
        <nav className="flex gap-4 overflow-x-auto px-6 pb-3 xl:hidden">
          {NAV.map(([href, label]) => <Link key={href} href={href} className={cn("eyebrow shrink-0", path === href && "!text-ink")}>{label}</Link>)}
        </nav>
      </header>
      <main className="mx-auto max-w-7xl px-6 py-12">{children}</main>
      <footer className="mx-auto max-w-7xl border-t rule px-6 py-8 text-xs text-mute">
        ARANYA — Personalized Multimodal Fashion Intelligence. Scores are an explainable decision-support framework, not objective truths.
      </footer>
    </div>
  );
}

export function PageTitle({ eyebrow, title, children }: { eyebrow: string; title: string; children?: React.ReactNode }) {
  return (
    <div className="mb-12 max-w-3xl">
      <div className="eyebrow">{eyebrow}</div>
      <h1 className="display mt-3 text-5xl leading-[1.05] md:text-6xl">{title}</h1>
      {children && <div className="mt-5 text-ink-2 leading-relaxed">{children}</div>}
    </div>
  );
}

export function ErrorNote({ error }: { error: unknown }) {
  if (!error) return null;
  return <p className="border-l-2 border-warn pl-3 text-sm text-warn">{error instanceof Error ? error.message : String(error)}</p>;
}
