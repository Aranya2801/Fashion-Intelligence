"use client";

import { useEffect, useState } from "react";
import { OutfitCard } from "@/components/outfit-card";
import { PageTitle } from "@/components/shell";
import { Button } from "@/components/ui/button";
import { api, type Look } from "@/lib/api";

export default function Looks() {
  const [looks, setLooks] = useState<Look[] | null>(null);
  const load = () => api.outfits().then((r) => setLooks(r.outfits));
  useEffect(() => { load(); }, []);
  return (
    <div>
      <PageTitle eyebrow="Outfit memory" title="Saved looks." />
      {looks?.length === 0 && <p className="text-ink-2">No saved looks yet. Save one from any recommendation.</p>}
      <div className="space-y-16">
        {looks?.map((l, i) => (
          <div key={l.id}>
            <OutfitCard look={l} index={i} />
            <div className="mt-4 flex gap-2">
              <Button size="sm" variant="ghost" onClick={async () => { const r = await api.recreate(l.id); await api.patchOutfit(r.id, { saved: true }); load(); }}>Recreate with today&apos;s context</Button>
              <Button size="sm" variant="ghost" onClick={async () => { await api.patchOutfit(l.id, { favorite: !l.favorite }); load(); }}>{l.favorite ? "★ Favourite" : "☆ Favourite"}</Button>
              {[1, 2, 3, 4, 5].map((n) => (
                <button key={n} className={n <= (l.rating ?? 0) ? "text-ink" : "text-rule"} onClick={async () => { await api.patchOutfit(l.id, { rating: n }); load(); }}>●</button>
              ))}
              <Button size="sm" variant="ghost" className="ml-auto hover:!text-warn" onClick={async () => { await api.deleteOutfit(l.id); load(); }}>Delete</Button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
