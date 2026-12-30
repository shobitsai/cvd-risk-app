export const FIELDS = ["age_years", "gender", "height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"] as const;
export type Field = (typeof FIELDS)[number];
export type Inputs = Record<Field, number>;

export interface Factor {
  feature: string; label: string; display: string; contribution: number; share: number;
  direction: "raises" | "lowers"; reliable: boolean; note: string | null;
}
export interface Result {
  probability: number; threshold: number; above_threshold: boolean; bmi: number; pulse_pressure: number;
  factors: Factor[]; warnings: { field: string; text: string }[];
}
export interface Report {
  summary: string; drivers: { text: string }[]; recommendations: { text: string }[];
  closing: string; source: "gemini" | "built-in"; checks: string[]; edited?: boolean;
}
export interface Assessment {
  id: number; patient_id: number; code: string; created_at: string; input_mode: string;
  inputs: Inputs; result: Result; report: Report; approved_at: string | null;
}
export interface Extraction {
  values: Record<Field, number | null>; evidence: Partial<Record<Field, string>>;
  notes: Partial<Record<Field, string>>; missing: Field[]; source: string; fallback?: string; alert?: string | null;
}
export interface PatientRow {
  id: number; code: string; visits: number; last_id: number; last_at: string; probability: number;
  above_threshold: boolean; approved: boolean; warnings: number;
}
export interface Info { gemini: boolean; threshold: number; learned: Record<string, [number, number]>; unreliable: Record<string, string> }
export interface BatchRow {
  row: number; code: string; error?: string; probability?: number; above_threshold?: boolean;
  inputs?: Inputs; warnings?: string[];
}
export interface Batch { rows: BatchRow[]; scored: number; failed: number; threshold: number }

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch("/api" + path, init);
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new Error("Cannot reach the server. Check that the backend is running.");
  }
  const body = await r.json().catch(() => null);
  if (!r.ok) throw new Error(typeof body?.detail === "string" ? body.detail : `The server had a problem (${r.status}).`);
  return body as T;
}
const json = (method: string, body: unknown, signal?: AbortSignal): RequestInit => ({
  method, body: JSON.stringify(body), headers: { "Content-Type": "application/json" }, signal,
});
const upload = (file: File): RequestInit => {
  const body = new FormData();
  body.append("file", file);
  return { method: "POST", body };
};

export const api = {
  info: () => call<Info>("/info"),
  readText: (text: string) => call<Extraction>("/extract/text", json("POST", { text })),
  readFile: (f: File) => call<Extraction>("/extract/file", upload(f)),
  assess: (code: string, input_mode: string, inputs: Inputs) =>
    call<Assessment>("/assess", json("POST", { code, input_mode, inputs, confirmed: true })),
  simulate: (inputs: Inputs, changes: Partial<Inputs>, signal: AbortSignal) =>
    call<{ before: number; after: number; warnings: { text: string }[] }>("/simulate", json("POST", { inputs, changes }, signal)),
  assessment: (id: string) => call<Assessment>(`/assessments/${id}`),
  saveReport: (id: number, r: { summary: string; drivers: string[]; recommendations: string[]; approve: boolean }) =>
    call<Assessment>(`/assessments/${id}/report`, json("PUT", r)),
  patients: () => call<PatientRow[]>("/patients"),
  patient: (id: string) => call<Assessment[]>(`/patients/${id}`),
  batch: (f: File) => call<Batch>("/batch", upload(f)),
};

export const pct = (p: number) => `${(p * 100).toFixed(1)}%`;
export const when = (iso: string) => new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
