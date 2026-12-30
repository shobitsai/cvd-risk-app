import { useState } from "react";
import { api, FIELDS, pct, type Batch as Data } from "./api";
import { Level } from "./Patients";

const TEMPLATE = ["code", ...FIELDS].join(",") + "\nDEMO-01,58,2,172,88,150,95,3,1,1,1,0\nDEMO-02,46,1,163,61,118,76,1,1,0,0,1\n";

function download(name: string, text: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\ufeff" + text], { type: "text/csv" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
// Quote every cell, and stop spreadsheet programs from running cells that look like formulas.
const cell = (v: unknown) => `"${String(v ?? "").replace(/^[=+\-@\t\r]/, "'$&").replace(/"/g, '""')}"`;

export default function Batch() {
  const [data, setData] = useState<Data | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [drag, setDrag] = useState(false);

  async function load(file?: File) {
    if (!file || busy) return;
    setBusy(true); setError(""); setData(null);
    try { setData(await api.batch(file)); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }
  const rows = data ? [...data.rows].sort((a, b) => (b.probability ?? -1) - (a.probability ?? -1)) : [];
  const save = () => download("cvd-results.csv", [["code", "estimate_percent", "above_threshold", "cautions", "problem"],
    ...rows.map((r) => [r.code, r.probability === undefined ? "" : (r.probability * 100).toFixed(1), r.above_threshold === undefined ? "" : r.above_threshold ? "yes" : "no", r.warnings?.join("; "), r.error])]
    .map((r) => r.map(cell).join(",")).join("\n"));

  return (
    <>
      <h1>Many patients</h1>
      <p className="lede">Upload a CSV to score up to 1,000 patients at once. Results are shown here and are not saved to patient records.</p>
      <section className="panel">
        <label className={drag ? "drop over" : "drop"} onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); load(e.dataTransfer.files[0]); }}>
          <input type="file" accept=".csv,text/csv" disabled={busy} onChange={(e) => { load(e.target.files?.[0]); e.target.value = ""; }} />
          <b>{busy ? "Scoring…" : "Choose a CSV or drop it here"}</b><span>One row per patient</span>
        </label>
        <button type="button" className="link" onClick={() => download("cvd-template.csv", TEMPLATE)}>Download the template</button>
        <p className="hint">Sex: 1 female, 2 male. Cholesterol and glucose: 1 normal, 2 above normal, 3 well above. Smoking, alcohol and activity: 0 no, 1 yes.</p>
        {error && <p className="alert error" role="alert">{error}</p>}
      </section>
      {data && (
        <section className="panel scroll">
          <div className="row between"><h2 role="status">{data.scored} scored{data.failed > 0 && `, ${data.failed} with problems`}</h2><button type="button" onClick={save}>Download results</button></div>
          <table>
            <thead><tr><th>Patient</th><th className="r">Estimate</th><th>Threshold</th><th>Notes</th></tr></thead>
            <tbody>{rows.map((r) => (
              <tr key={r.row}><td>{r.code}</td><td className="r">{r.probability === undefined ? "–" : pct(r.probability)}</td>
                <td>{r.above_threshold === undefined ? "Not scored" : <Level above={r.above_threshold} />}</td>
                <td className="notes">{r.error ? <span className="bad">{r.error}</span> : r.warnings?.length ? `Extra caution: ${r.warnings.join(", ").toLowerCase()}` : ""}</td></tr>
            ))}</tbody>
          </table>
        </section>
      )}
    </>
  );
}
