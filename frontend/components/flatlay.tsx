import type { Item } from "@/lib/api";

// An honest outfit visual: a stylised flat-lay drawn from the measured garment
// colours. It is NOT a photo or a try-on render (see Virtual Try-On, future work).

const stroke = "rgba(20,20,20,0.35)";

function Top({ c, sub }: { c: string; sub: string }) {
  const long = !/t_shirt|tee|polo|tank|cuban/.test(sub);
  const collar = /shirt/.test(sub) && !/t_shirt|sweat/.test(sub);
  const neck = /turtle|mock/.test(sub);
  return (
    <g>
      <path d={`M80 40 L105 30 Q120 42 135 30 L160 40 L${long ? 190 : 182} ${long ? 120 : 78} L${long ? 175 : 168} ${long ? 126 : 86} L160 70 L160 150 L80 150 L80 70 L${long ? 65 : 72} ${long ? 126 : 86} L${long ? 50 : 58} ${long ? 120 : 78} Z`}
        fill={c} stroke={stroke} strokeWidth="0.8" />
      {collar && <path d="M105 30 L120 48 L135 30 L128 28 L120 38 L112 28 Z" fill={c} stroke={stroke} strokeWidth="0.8" />}
      {neck && <rect x="106" y="22" width="28" height="12" rx="3" fill={c} stroke={stroke} strokeWidth="0.8" />}
    </g>
  );
}

function Outer({ c, sub }: { c: string; sub: string }) {
  const long = /coat|trench/.test(sub);
  const bottom = long ? 205 : 158;
  return (
    <g>
      <path d={`M78 38 L104 26 L114 60 L110 ${bottom} L74 ${bottom} L74 72 L58 140 L44 136 L56 62 Z`} fill={c} stroke={stroke} strokeWidth="0.8" />
      <path d={`M162 38 L136 26 L126 60 L130 ${bottom} L166 ${bottom} L166 72 L182 140 L196 136 L184 62 Z`} fill={c} stroke={stroke} strokeWidth="0.8" />
      <path d="M104 26 L114 60 L108 44 Z M136 26 L126 60 L132 44 Z" fill="rgba(0,0,0,0.15)" />
    </g>
  );
}

function Bottom({ c, sub }: { c: string; sub: string }) {
  const short = /short/.test(sub);
  const wide = /wide|cargo|pleated|jogger/.test(sub);
  const len = short ? 205 : 285;
  const hem = wide ? 6 : 14;
  return (
    <path d={`M84 150 L156 150 L${158 + (wide ? 6 : 0)} ${len} L${124 + hem / 2} ${len} L120 178 L${116 - hem / 2} ${len} L${82 - (wide ? 6 : 0)} ${len} Z`}
      fill={c} stroke={stroke} strokeWidth="0.8" />
  );
}

function Shoes({ c }: { c: string }) {
  return (
    <g>
      <path d="M78 292 Q78 284 92 284 L110 286 Q116 288 116 296 L116 300 L72 300 Q70 296 78 292 Z" fill={c} stroke={stroke} strokeWidth="0.8" />
      <path d="M162 292 Q162 284 148 284 L130 286 Q124 288 124 296 L124 300 L168 300 Q170 296 162 292 Z" fill={c} stroke={stroke} strokeWidth="0.8" />
    </g>
  );
}

export function FlatLay({ items, className }: { items: Item[]; className?: string }) {
  const by = (s: string) => items.find((i) => i.slot === s);
  const top = by("top"), outer = by("outerwear"), bottom = by("bottom"), shoes = by("footwear"), acc = by("accessory");
  return (
    <svg viewBox="0 0 240 310" className={className} role="img" aria-label={`Flat-lay of ${items.map((i) => i.name).join(", ")}`}>
      <rect width="240" height="310" fill="#ebe6dc" />
      {bottom && <Bottom c={bottom.hex} sub={bottom.subcategory} />}
      {top && <Top c={top.hex} sub={top.subcategory} />}
      {outer && <Outer c={outer.hex} sub={outer.subcategory} />}
      {shoes && <Shoes c={shoes.hex} />}
      {acc && (
        <g transform="translate(206 60)">
          <circle r="11" fill="none" stroke={acc.hex === "#f7f8fa" ? "#999" : acc.hex} strokeWidth="3" />
          <circle r="6" fill="#f4f1ea" stroke={stroke} strokeWidth="0.6" />
        </g>
      )}
    </svg>
  );
}
