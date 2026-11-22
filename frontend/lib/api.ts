// Typed client for the ARANYA FastAPI backend (proxied through Next at /api/v1).

export type Item = {
  id: string; name: string; slot: string; subcategory: string; color: string; hex: string; owned: boolean; fit: string;
};
export type EvidenceT = { dimension: string; rule: string; effect: number; text: string; confidence: number };
export type Look = {
  id: string; role: string | null; aesthetic: string | null; rank: number | null;
  saved: boolean; favorite: boolean; rating: number | null;
  overall: number; style_score: number; comfort_score: number | null;
  breakdown: Record<string, number>; confidence: Record<string, number>; weights: Record<string, number>;
  verdict: string; why_it_works: string[]; issues: EvidenceT[]; owned_fraction: number; items: Item[];
  evidence: Record<string, EvidenceT[]>; framework_note: string;
};
export type InferredT<T> = { value: T | null; confidence: number; source: string; uncertainty_note: string; needs_confirmation: boolean };
export type Garment = {
  id: string; name: string; slot: string; subcategory: string;
  dominant_color: { hex: string; name: string; family: string; proportion: number };
  secondary_colors: { hex: string; name: string; proportion: number }[];
  pattern: string; material: string | null; fit: string; formality: number; visual_weight: number;
  confidence: Record<string, number>; needs_confirmation: string[]; provenance: Record<string, string>;
};

const TOKEN_KEY = "aranya.token";
export const token = {
  get: () => (typeof window === "undefined" ? null : window.localStorage.getItem(TOKEN_KEY)),
  set: (t: string) => window.localStorage.setItem(TOKEN_KEY, t),
  clear: () => window.localStorage.removeItem(TOKEN_KEY),
};

export class ApiError extends Error {
  constructor(public status: number, public detail: unknown) {
    super(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
}

async function req<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const t = token.get();
  if (t) headers.set("Authorization", `Bearer ${t}`);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type"))
    headers.set("Content-Type", "application/json");
  const r = await fetch(`/api/v1${path}`, { ...init, headers });
  if (r.status === 401 && typeof window !== "undefined" && !path.startsWith("/auth")) {
    token.clear();
    window.location.href = "/login";
  }
  if (!r.ok) {
    let d: unknown = r.statusText;
    try { d = (await r.json()).detail; } catch { /* non-JSON */ }
    throw new ApiError(r.status, d);
  }
  return r.status === 204 ? (undefined as T) : r.json();
}

const json = (b: unknown) => JSON.stringify(b);

export const api = {
  register: (b: { email: string; password: string; display_name: string; age?: number; gender?: string }) =>
    req<{ access_token: string }>("/auth/register", { method: "POST", body: json(b) }),
  login: (email: string, password: string) => {
    const f = new URLSearchParams({ username: email, password });
    return req<{ access_token: string }>("/auth/login", {
      method: "POST", body: f, headers: { "Content-Type": "application/x-www-form-urlencoded" },
    });
  },
  me: () => req<{ id: string; display_name: string; email: string }>("/auth/me"),
  health: () => req<{ capabilities: Record<string, unknown> }>("/health"),
  knowledge: () => req<any>("/meta/knowledge"),
  dna: () => req<any>("/dna"),
  summary: () => req<any>("/dna/summary"),
  putStyle: (b: unknown) => req("/dna/style", { method: "PUT", body: json(b) }),
  putContext: (b: unknown) => req("/dna/context", { method: "PUT", body: json(b) }),
  correctPhysical: (field: string, value: string | number) =>
    req("/dna/physical", { method: "PATCH", body: json({ field, value }) }),
  correctColor: (field: string, value: string | number) =>
    req("/dna/color", { method: "PATCH", body: json({ field, value }) }),
  overridePalette: (color: string, tier: string) =>
    req(`/dna/palette/${encodeURIComponent(color)}`, { method: "PATCH", body: json({ tier }) }),
  onboardBody: (fd: FormData) => req<any>("/dna/onboarding/body", { method: "POST", body: fd }),
  onboardColor: (fd: FormData) => req<any>("/dna/onboarding/color", { method: "POST", body: fd }),
  geocode: (city: string) => req<{ latitude: number; longitude: number; label: string }>(`/weather/geocode?city=${encodeURIComponent(city)}`),
  weather: () => req<any>("/weather/current"),
  analyze: (file: File, hints?: Record<string, unknown>) => {
    const fd = new FormData();
    fd.append("image", file);
    if (hints) fd.append("hints", json(hints));
    return req<any>("/garments/analyze", { method: "POST", body: fd });
  },
  resolveDraft: (id: string, hints: Record<string, unknown>) =>
    req<any>(`/garments/drafts/${id}/resolve`, { method: "POST", body: json(hints) }),
  wardrobe: () => req<{ count: number; categories: Record<string, { id: string; name: string; garment: Garment; image_id: string | null }[]> }>("/wardrobe"),
  addToWardrobe: (garment: Garment, draft_id?: string) =>
    req<{ id: string }>("/wardrobe", { method: "POST", body: json({ garment, draft_id }) }),
  patchItem: (id: string, b: unknown) => req(`/wardrobe/${id}`, { method: "PATCH", body: json(b) }),
  deleteItem: (id: string) => req(`/wardrobe/${id}`, { method: "DELETE" }),
  gaps: () => req<any>("/wardrobe/gaps"),
  style: (b: Record<string, unknown>) => req<{ recommendation_id: string; context: any; looks: Look[] }>("/recommendations/style", { method: "POST", body: json(b) }),
  whyNot: (b: Record<string, unknown>) => req<{ original: Look; alternative: Look | null; main_issues: EvidenceT[]; swaps: any[] }>("/recommendations/why-not", { method: "POST", body: json(b) }),
  modify: (id: string, directive: string) => req<Look>(`/outfits/${id}/modify`, { method: "POST", body: json({ directive }) }),
  feedback: (outfit_id: string, kind: string) => req<any>("/feedback", { method: "POST", body: json({ outfit_id, kind }) }),
  outfits: () => req<{ outfits: Look[] }>("/outfits"),
  patchOutfit: (id: string, b: unknown) => req<Look>(`/outfits/${id}`, { method: "PATCH", body: json(b) }),
  deleteOutfit: (id: string) => req(`/outfits/${id}`, { method: "DELETE" }),
  recreate: (id: string) => req<Look>(`/outfits/${id}/recreate`, { method: "POST" }),
  aesthetics: () => req<{ aesthetics: any[] }>("/aesthetics/compatibility"),
  chat: (message: string, history: unknown[], anchor_item_id?: string, session_id?: string) =>
    req<{ reply: string; outfits: Look[]; mode: string; session_id: string; plan: any; faithfulness: any;
          memories_used: string[]; memories_saved: string[] }>("/stylist/chat", { method: "POST", body: json({ message, history, anchor_item_id, session_id }) }),
  sessions: () => req<{ sessions: { id: string; title: string; created_at: string; n: number }[] }>("/stylist/sessions"),
  session: (id: string) => req<any>(`/stylist/sessions/${id}`),
  memories: () => req<{ memories: { id: string; kind: string; text: string; expires_at: string | null }[] }>("/stylist/memories"),
  forget: (id: string) => req(`/stylist/memories/${id}`, { method: "DELETE" }),
  learning: () => req<any>("/learning/state"),
  analyzeWorn: (file: File) => { const fd = new FormData(); fd.append("image", file); return req<any>("/garments/analyze-worn", { method: "POST", body: fd }); },
  experiments: () => req<{ experiments: any[]; agent_eval: any; robustness_alpha0: any }>("/experiments"),
  imageUrl: (id: string) => `/api/v1/images/${id}`,
};
