import { useEffect, useRef, useState } from "react";
import { api, FIELDS, type Extraction, type Field, type Info, type Inputs } from "./api";

type Source = "Note" | "Voice" | "Report" | "Typed";
interface Tag { from: Source; quote?: string; note?: string; other?: { value: string; from: Source; quote?: string; note?: string } }

const NUMBERS: Partial<Record<Field, { label: string; unit: string; min: number; max: number }>> = {
  age_years: { label: "Age", unit: "years", min: 18, max: 100 },
  height: { label: "Height", unit: "cm", min: 100, max: 220 },
  weight: { label: "Weight", unit: "kg", min: 30, max: 250 },
  ap_hi: { label: "Systolic BP", unit: "mmHg", min: 80, max: 250 },
  ap_lo: { label: "Diastolic BP", unit: "mmHg", min: 40, max: 200 },
};
const LEVEL: [string, string][] = [["1", "Normal"], ["2", "Above normal"], ["3", "Well above"]];
const YESNO: [string, string][] = [["0", "No"], ["1", "Yes"]];
const CHOICES: Partial<Record<Field, { label: string; options: [string, string][] }>> = {
  gender: { label: "Sex", options: [["1", "Female"], ["2", "Male"]] },
  cholesterol: { label: "Cholesterol", options: LEVEL },
  gluc: { label: "Glucose", options: LEVEL },
  smoke: { label: "Smokes", options: YESNO },
  alco: { label: "Drinks alcohol", options: YESNO },
  active: { label: "Physically active", options: YESNO },
};
const GROUPS: [string, Field[]][] = [
  ["Patient", ["age_years", "gender", "height", "weight"]],
  ["Clinical", ["ap_hi", "ap_lo", "cholesterol", "gluc"]],
  ["Lifestyle", ["smoke", "alco", "active"]],
];
const EMPTY = Object.fromEntries(FIELDS.map((f) => [f, ""])) as Record<Field, string>;
const SAMPLE = "58 year old male, smoker, occasional drinker, blood pressure 150/95, cholesterol well above normal, glucose normal, not very active, 88 kg, 172 cm.";

const shown = (f: Field, v: string) => CHOICES[f]?.options.find(([k]) => k === v)?.[1] ?? `${v} ${NUMBERS[f]?.unit ?? ""}`;

function problem(f: Field, values: Record<Field, string>): string {
  const n = NUMBERS[f], v = values[f].trim();
  if (!v || !n) return "";
  const x = Number(v);
  if (!Number.isFinite(x) || x < n.min || x > n.max) return `Enter ${n.min} to ${n.max}`;
  if (f === "ap_lo" && values.ap_hi && x >= Number(values.ap_hi)) return "Must be lower than systolic";
  return "";
}

/** Browser speech recognition, where the browser offers it. */
function useDictation(onText: (t: string) => void) {
  const Ctor = (window as any).SpeechRecognition ?? (window as any).webkitSpeechRecognition;
  const rec = useRef<any>(null);
  const [on, setOn] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => () => rec.current?.abort(), []);
  const toggle = () => {
    if (on) return rec.current?.stop();
    setError("");
    const r = new Ctor();
    r.lang = "en-IN";
    r.continuous = true;
    r.onresult = (e: any) => {
      for (let i = e.resultIndex; i < e.results.length; i++) if (e.results[i].isFinal) onText(e.results[i][0].transcript.trim());
    };
    r.onerror = (e: any) => setError(e.error === "not-allowed" ? "Microphone access was blocked. Allow it in the browser and try again."
      : e.error === "no-speech" ? "No speech was heard. Try again." : "Dictation stopped working. You can type instead.");
    r.onend = () => setOn(false);
    rec.current = r;
    r.start();
    setOn(true);
  };
  return { supported: !!Ctor, on, error, toggle };
}

export default function NewAssessment({ info }: { info: Info | null }) {
  const [values, setValues] = useState(EMPTY);
  const [tags, setTags] = useState<Partial<Record<Field, Tag>>>({});
  const [used, setUsed] = useState<Set<string>>(new Set());
  const [code, setCode] = useState("");
  const [note, setNote] = useState("");
  const [spoke, setSpoke] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [drag, setDrag] = useState(false);
  const mic = useDictation((t) => { setSpoke(true); setNote((n) => (n ? n.trimEnd() + " " : "") + t); });

  const missing = FIELDS.filter((f) => !values[f].trim());
  const invalid = FIELDS.filter((f) => problem(f, values));
  const conflicts = FIELDS.filter((f) => tags[f]?.other);

  function set(f: Field, v: string, tag: Tag = { from: "Typed" }) {
    setValues((s) => ({ ...s, [f]: v }));
    setTags((s) => ({ ...s, [f]: v ? tag : undefined }));
    setConfirmed(false);
  }

  /** Fill blanks. Where a value already exists and differs, keep it and let the doctor choose. */
  function merge(r: Extraction, from: Source) {
    const v = { ...values }, t = { ...tags };
    let filled = 0, differ = 0;
    for (const f of FIELDS) {
      const got = r.values[f], quote = r.evidence[f], n = r.notes[f];
      if (got === null) {
        if (n && !v[f]) t[f] = { from, note: n };
      } else if (!v[f].trim() || t[f]?.from === from) {
        v[f] = String(got); t[f] = { from, quote, note: n }; filled++;
      } else if (Number(v[f]) !== got) {
        t[f] = { ...t[f]!, other: { value: String(got), from, quote, note: n } }; differ++;
      }
    }
    setValues(v); setTags(t); setConfirmed(false);
    if (filled || differ) setUsed((u) => new Set(u).add({ Note: "note", Voice: "voice", Report: "file", Typed: "form" }[from]));
    if (r.alert) setError(`This document contains text that looks like instructions to the AI: “${r.alert}”. Check every value against the patient's record.`);
    const left = FIELDS.filter((f) => !v[f].trim()).length;
    setMessage([r.fallback && `${r.fallback} The built-in reader was used instead.`,
      filled ? `Filled ${filled} of 11 values.` : "No new values were found.",
      differ && `${differ} differ from what was already entered.`,
      left ? `${left} still needed.` : "Please check them all."].filter(Boolean).join(" "));
  }

  async function run(label: string, work: () => Promise<void>) {
    setBusy(label); setError(""); setMessage("");
    try { await work(); } catch (e) { setError((e as Error).message); } finally { setBusy(""); }
  }
  const readNote = () => run("note", async () => merge(await api.readText(note), spoke ? "Voice" : "Note"));
  const readFile = (file?: File) => { if (file && !busy) run("file", async () => merge(await api.readFile(file), "Report")); };
  const score = () => run("score", async () => {
    const modes = new Set(used);
    if (FIELDS.some((f) => tags[f]?.from === "Typed")) modes.add("form");
    const inputs = Object.fromEntries(FIELDS.map((f) => [f, Number(values[f])])) as Inputs;
    const a = await api.assess(code.trim(), modes.size > 1 ? "mixed" : [...modes][0] ?? "form", inputs);
    location.hash = `#/result/${a.id}`;
  });

  const blocked = !code.trim() ? "Enter a patient code."
    : missing.length ? `${missing.length} value${missing.length > 1 ? "s" : ""} still needed.`
    : invalid.length ? "Some values are out of range."
    : conflicts.length ? "Choose between the differing values."
    : !confirmed ? "Tick the box to confirm the values." : "";

  return (
    <>
      <h1>New assessment</h1>
      <p className="lede">Use any mix of note, voice, report or form. Everything fills the same sheet, and nothing is scored until you confirm it.</p>
      <div className="intake">
        <div className="sources">
          <section className="panel">
            <div className="row between">
              <h2><label htmlFor="note">Write or dictate</label></h2>
              {mic.supported && (
                <button type="button" className={mic.on ? "small live" : "small"} onClick={mic.toggle} aria-pressed={mic.on}>
                  {mic.on ? "Stop dictating" : "Dictate"}
                </button>
              )}
            </div>
            <textarea id="note" rows={6} maxLength={20000} value={note} placeholder={`For example: ${SAMPLE}`}
              onChange={(e) => { setNote(e.target.value); if (!e.target.value) setSpoke(false); }} />
            {mic.error && <p className="hint bad" role="alert">{mic.error}</p>}
            {mic.on && <p className="hint">Listening. Your browser may send audio to its speech service.</p>}
            <div className="row">
              <button type="button" onClick={readNote} disabled={!!busy || note.trim().length < 3}>{busy === "note" ? "Reading…" : "Fill the sheet"}</button>
              {!note && <button type="button" className="link" onClick={() => setNote(SAMPLE)}>Try a sample note</button>}
            </div>
          </section>
          <section className="panel">
            <h2>Upload a report</h2>
            <label className={drag ? "drop over" : "drop"} onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
              onDragLeave={() => setDrag(false)} onDrop={(e) => { e.preventDefault(); setDrag(false); readFile(e.dataTransfer.files[0]); }}>
              <input type="file" disabled={!!busy} accept=".pdf,.png,.jpg,.jpeg,.webp,.txt"
                onChange={(e) => { readFile(e.target.files?.[0]); e.target.value = ""; }} />
              <b>{busy === "file" ? "Reading the report…" : "Choose a file or drop it here"}</b>
              <span>PDF, photo or text, up to 10 MB</span>
            </label>
            <p className="hint">{info && !info.gemini
              ? "Gemini is not set up, so notes and text PDFs use the built-in reader. Photos and scans need a Gemini key."
              : "Notes and reports are sent to Google Gemini for reading. Do not include real patient details."}</p>
          </section>
        </div>

        <section className="panel sheet">
          <div className="row between">
            <h2>Patient values</h2>
            <span className="count">{11 - missing.length} of 11</span>
          </div>
          <div role="status">{message && <p className="alert">{message}</p>}</div>
          {error && <p className="alert error" role="alert">{error}</p>}
          <label className="field code">
            <span className="name">Patient code</span>
            <input value={code} maxLength={40} placeholder="e.g. DEMO-01" onChange={(e) => setCode(e.target.value)} />
            <span className="hint">Use a code, not a name. The same code adds a visit.</span>
          </label>
          {GROUPS.map(([title, fields]) => (
            <fieldset key={title}>
              <legend>{title}</legend>
              <div className="grid">
                {fields.map((f) => {
                  const n = NUMBERS[f], c = CHOICES[f], tag = tags[f], bad = problem(f, values), id = `f-${f}`;
                  return (
                    <div key={f} className={`field${values[f] ? "" : " empty"}${bad ? " invalid" : ""}${c && c.options.length > 2 ? " wide" : ""}`}>
                      <span className="name" id={id}>{(n ?? c)!.label}{tag && values[f] && tag.from !== "Typed" && <em>{tag.from}</em>}</span>
                      {n ? (
                        <span className="num"><input aria-labelledby={id} aria-invalid={!!bad} inputMode="decimal" value={values[f]}
                          onChange={(e) => set(f, e.target.value)} /><i>{n.unit}</i></span>
                      ) : (
                        <span className="seg" role="radiogroup" aria-labelledby={id}>
                          {c!.options.map(([k, label]) => (
                            <label key={k}><input type="radio" name={f} checked={Number(values[f] || NaN) === Number(k)} onChange={() => set(f, k)} /><span>{label}</span></label>
                          ))}
                        </span>
                      )}
                      {bad && <span className="hint bad">{bad}</span>}
                      {tag?.quote && values[f] && <span className="hint quote">“{tag.quote}”</span>}
                      {tag?.note && <span className="hint bad">{tag.note}</span>}
                      {tag?.other && (
                        <span className="hint conflict">{tag.other.from} says {shown(f, tag.other.value)}.
                          <button type="button" className="link" onClick={() => set(f, tag.other!.value, tag.other!)}>Use it</button>
                          <button type="button" className="link" onClick={() => { setTags({ ...tags, [f]: { ...tag, other: undefined } }); setConfirmed(false); }}>Keep mine</button>
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            </fieldset>
          ))}
          <div className="confirm">
            <label><input type="checkbox" checked={confirmed} disabled={!!(missing.length || invalid.length || conflicts.length)}
              onChange={(e) => setConfirmed(e.target.checked)} />I have checked these values against the patient's record.</label>
            <div className="row">
              <button type="button" className="primary" disabled={!!blocked || !!busy} onClick={score}>{busy === "score" ? "Scoring…" : "Assess risk"}</button>
              <span className="hint">{blocked}</span>
            </div>
          </div>
        </section>
      </div>
    </>
  );
}
