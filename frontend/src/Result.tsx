import { useEffect, useState } from "react";
import { api, pct, when, type Assessment, type Inputs } from "./api";
import { FactorChart } from "./charts";

export default function ResultPage({ id }: { id: string }) {
  const [a, setA] = useState<Assessment | null>(null);
  const [error, setError] = useState("");
  useEffect(() => { api.assessment(id).then(setA, (e) => setError(e.message)); }, [id]);
  if (error) return <p className="alert error" role="alert">{error}</p>;
  if (!a) return <p className="loading">Loading…</p>;
  const { result: r } = a;
  return (
    <div className="result">
      <div className="row between top">
        <div>
          <h1>{a.code}</h1>
          <p className="lede">{when(a.created_at)} <span className="noprint">· <a href={`#/patient/${a.patient_id}`}>All visits</a></span></p>
        </div>
        <div className="row noprint">
          <a className="button" href="#/new">New assessment</a>
          <button type="button" onClick={() => print()}>Print or save as PDF</button>
        </div>
      </div>
      <p className="printonly stamp">{a.approved_at ? `Report approved ${when(a.approved_at)}` : "DRAFT. Not approved by a doctor."}</p>

      <section className="panel verdict">
        <div>
          <h2>Estimated likelihood of cardiovascular disease</h2>
          <p className="hero">{pct(r.probability)}</p>
          <p className={r.above_threshold ? "status above" : "status below"}>
            <span aria-hidden="true">{r.above_threshold ? "▲" : "▼"}</span>
            {r.above_threshold ? "Above" : "Below"} the model's screening threshold
          </p>
        </div>
        <div>
          <div className="meter" aria-hidden="true"><i style={{ width: `${r.probability * 100}%` }} /><b style={{ left: `${r.threshold * 100}%` }} /></div>
          <div className="scale" aria-hidden="true"><span>0%</span><span style={{ left: `${r.threshold * 100}%` }}>Threshold {pct(r.threshold)}</span><span>100%</span></div>
          <p className="hint">Likelihood that disease is present now, compared with the study data the model learned from. It does not predict future events.</p>
        </div>
      </section>

      {r.warnings.length > 0 && (
        <section className="alert warn"><b>Use extra caution with this score</b><ul>{r.warnings.map((w) => <li key={w.field}>{w.text}</li>)}</ul></section>
      )}

      <div className="two">
        <section className="panel"><h2>What shaped this estimate</h2><FactorChart factors={r.factors} /></section>
        <WhatIf inputs={a.inputs} base={r.probability} />
      </div>
      <ReportCard key={a.id} a={a} onChange={setA} />
    </div>
  );
}

function WhatIf({ inputs, base }: { inputs: Inputs; base: number }) {
  const start = { ap_hi: inputs.ap_hi, ap_lo: inputs.ap_lo, weight: inputs.weight, cholesterol: inputs.cholesterol, active: inputs.active };
  const [v, setV] = useState(start);
  const [after, setAfter] = useState(base);
  const [error, setError] = useState("");
  const keys = Object.keys(start) as (keyof typeof start)[];
  const dirty = keys.some((k) => v[k] !== start[k]);

  useEffect(() => {
    if (!dirty) { setAfter(base); setError(""); return; }
    const stop = new AbortController();
    const t = setTimeout(() => api.simulate(inputs, v, stop.signal).then(
      (r) => { setAfter(r.after); setError(""); },
      (e) => { if (e.name !== "AbortError") setError(e.message); }), 150);
    return () => { clearTimeout(t); stop.abort(); };
  }, [v]);

  const healthier = dirty && keys.every((k) => (k === "active" ? v[k] >= start[k] : v[k] <= start[k]));
  const diff = (after - base) * 100;
  const slider = (k: "ap_hi" | "ap_lo" | "weight", label: string, unit: string, min: number, max: number) => (
    <label className="slide"><span>{label}<b>{v[k]} {unit}</b></span>
      <input type="range" min={Math.min(min, start[k])} max={Math.max(max, start[k])} step={k === "weight" ? 0.1 : 1} value={v[k]} onChange={(e) => setV({ ...v, [k]: Number(e.target.value) })} /></label>
  );
  return (
    <section className="panel whatif noprint">
      <div className="row between"><h2>What if?</h2>{dirty && <button type="button" className="link" onClick={() => setV(start)}>Reset</button>}</div>
      <p className="shift" aria-live="polite">{pct(base)} <span aria-hidden="true">→</span> <b>{error ? "–" : pct(after)}</b>
        {dirty && !error && <small>{Math.abs(diff) < 0.05 ? "no change" : `${diff > 0 ? "+" : "−"}${Math.abs(diff).toFixed(1)} points`}</small>}</p>
      {error && <p className="hint bad">{error}</p>}
      {healthier && !error && diff > 0.05 && <p className="hint">The estimate rose because lowering diastolic more than systolic widens the gap between them, which the model links to higher risk.</p>}
      {slider("ap_hi", "Systolic BP", "mmHg", 95, 200)}
      {slider("ap_lo", "Diastolic BP", "mmHg", 55, 120)}
      {slider("weight", "Weight", "kg", 45, 125)}
      <label className="slide"><span>Cholesterol</span>
        <select value={v.cholesterol} onChange={(e) => setV({ ...v, cholesterol: Number(e.target.value) })}>
          <option value={1}>Normal</option><option value={2}>Above normal</option><option value={3}>Well above normal</option>
        </select></label>
      <label className="check"><input type="checkbox" checked={!!v.active} onChange={(e) => setV({ ...v, active: Number(e.target.checked) })} />Physically active</label>
      <p className="hint">Shows how the model responds, not what treatment would achieve. Smoking, alcohol and glucose are left out: the model gives them almost no weight, which does not mean they are harmless.</p>
    </section>
  );
}

const lines = (s: string) => s.split("\n").map((l) => l.trim()).filter(Boolean);

function ReportCard({ a, onChange }: { a: Assessment; onChange: (a: Assessment) => void }) {
  const p = a.report;
  const [edit, setEdit] = useState<{ summary: string; drivers: string; recs: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const now = { summary: p.summary, drivers: p.drivers.map((d) => d.text).join("\n"), recs: p.recommendations.map((r) => r.text).join("\n") };

  async function save(approve: boolean) {
    const e = edit ?? now;
    if (!e.summary.trim()) return setError("The summary cannot be empty.");
    setBusy(true); setError("");
    try {
      onChange(await api.saveReport(a.id, { summary: e.summary.trim(), drivers: lines(e.drivers), recommendations: lines(e.recs), approve }));
      setEdit(null);
    } catch (x) { setError((x as Error).message); } finally { setBusy(false); }
  }
  const area = (k: "summary" | "drivers" | "recs", label: string, hint = "") => (
    <label className="field"><span className="name">{label}</span><textarea rows={k === "summary" ? 3 : 5} value={edit![k]} onChange={(e) => setEdit({ ...edit!, [k]: e.target.value })} />{hint && <span className="hint">{hint}</span>}</label>
  );
  return (
    <section className="panel report">
      <div className="row between">
        <h2>Report</h2>
        <span className={a.approved_at ? "badge ok" : "badge"}>{a.approved_at ? `Approved ${when(a.approved_at)}` : "Draft"}</span>
      </div>
      {edit ? <>{area("summary", "Summary")}{area("drivers", "Main factors", "One per line")}{area("recs", "Suggestions", "One per line")}</> : (
        <>
          <p>{p.summary}</p>
          <h3>Main factors</h3><ul>{p.drivers.map((d, i) => <li key={i}>{d.text}</li>)}</ul>
          <h3>Suggestions for the doctor</h3><ul>{p.recommendations.map((r, i) => <li key={i}>{r.text}</li>)}</ul>
          <p className="closing">{p.closing}</p>
        </>
      )}
      <p className="hint">
        {p.source === "gemini" ? "Written by Gemini and checked against the model's output." : "Written by the built-in report writer."}
        {p.edited && " Edited by the doctor."} {p.checks.join(" ")}
      </p>
      {error && <p className="alert error" role="alert">{error}</p>}
      <div className="row noprint">
        {edit ? <>
          <button type="button" className="primary" disabled={busy} onClick={() => save(true)}>Save and approve</button>
          <button type="button" disabled={busy} onClick={() => save(false)}>Save as draft</button>
          <button type="button" className="link" disabled={busy} onClick={() => { setEdit(null); setError(""); }}>Cancel</button>
        </> : <>
          {!a.approved_at && <button type="button" className="primary" disabled={busy} onClick={() => save(true)}>Approve report</button>}
          <button type="button" disabled={busy} onClick={() => setEdit(now)}>Edit</button>
        </>}
      </div>
    </section>
  );
}
