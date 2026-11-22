import * as React from "react";
import { cn } from "@/lib/utils";

export const Input = React.forwardRef<HTMLInputElement, React.InputHTMLAttributes<HTMLInputElement>>(
  ({ className, ...p }, ref) => (
    <input ref={ref} className={cn("h-11 w-full border-b border-rule bg-transparent px-0 text-sm outline-none placeholder:text-mute focus:border-ink transition-colors", className)} {...p} />
  ),
);
Input.displayName = "Input";

export function Label({ children, className }: { children: React.ReactNode; className?: string }) {
  return <label className={cn("eyebrow block mb-1", className)}>{children}</label>;
}

export function Select({ className, ...p }: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return <select className={cn("h-11 w-full border-b border-rule bg-transparent text-sm outline-none focus:border-ink", className)} {...p} />;
}

export function Chip({ active, onClick, children }: { active?: boolean; onClick?: () => void; children: React.ReactNode }) {
  return (
    <button type="button" onClick={onClick}
      className={cn("h-8 px-3 border text-[0.68rem] uppercase tracking-[0.16em] transition-colors",
        active ? "bg-ink text-paper border-ink" : "border-rule text-ink-2 hover:border-ink")}>
      {children}
    </button>
  );
}
