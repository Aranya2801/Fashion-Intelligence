import { cn } from "@/lib/utils";

export function ScoreBar({ label, value, confidence, className }: { label: string; value: number; confidence?: number; className?: string }) {
  return (
    <div className={cn("grid grid-cols-[8.5rem_1fr_2.5rem] items-center gap-3", className)}>
      <span className="eyebrow !text-ink-2">{label}</span>
      <div className="relative h-[3px] bg-rule">
        <div className="absolute inset-y-0 left-0 bg-ink transition-[width] duration-700" style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
      </div>
      <span className="text-right text-sm tabular-nums">
        {Math.round(value)}
        {confidence !== undefined && confidence < 0.5 && <sup title="Low confidence — profile data incomplete" className="text-mute">*</sup>}
      </span>
    </div>
  );
}

export function Confidence({ value }: { value?: number }) {
  if (value === undefined) return null;
  const pct = Math.round(value * 100);
  const tone = value >= 0.75 ? "text-good" : value >= 0.6 ? "text-ink-2" : "text-warn";
  return <span className={cn("font-mono text-[0.68rem]", tone)} title="Model confidence">{pct}%</span>;
}

export function BigScore({ value, label = "Overall" }: { value: number; label?: string }) {
  return (
    <div>
      <div className="eyebrow">{label}</div>
      <div className="display text-6xl leading-none tabular-nums">{Math.round(value)}<span className="text-2xl text-mute">/100</span></div>
    </div>
  );
}
