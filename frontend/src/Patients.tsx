import { useEffect, useState } from "react";
import { api, pct, when, type Assessment, type PatientRow } from "./api";
import { Trend } from "./charts";

export const Level = ({ above }: { above: boolean }) => (
  <span className={above ? "status above" : "status below"}><span aria-hidden="true">{above ? "▲" : "▼"}</span>{above ? "Above" : "Below"}</span>
);

export function PatientList() {
  const [rows, setRows] = useState<PatientRow[] | null>(null);
  const [error, setError] = useState("");
  const [q, setQ] = useState("");
  const [only, setOnly] = useState("all");
  useEffect(() => { api.patients().then(setRows, (e) => setError(e.message)); }, []);
  if (error) return <p className="alert error" role="alert">{error}</p>;
  if (!rows) return <p className="loading">Loading…</p>;
  const list = rows.filter((r) => r.code.toLowerCase().includes(q.trim().toLowerCase())
    && (only === "all" || (only === "above" ? r.above_threshold : !r.approved)));
  return (
    <>
      <div className="row between top"><h1>Patients</h1><a className="button primary" href="#/new">New assessment</a></div>
      {!rows.length ? <section className="panel blank"><p>No patients yet. Your first assessment will appear here.</p></section> : (
        <>
          <div className="row filters">
            <input type="search" aria-label="Search by patient code" placeholder="Search by code" value={q} onChange={(e) => setQ(e.target.value)} />
            <select aria-label="Filter patients" value={only} onChange={(e) => setOnly(e.target.value)}>
              <option value="all">All patients ({rows.length})</option>
              <option value="above">Above threshold ({rows.filter((r) => r.above_threshold).length})</option>
              <option value="draft">Report not approved ({rows.filter((r) => !r.approved).length})</option>
            </select>
          </div>
          <section className="panel scroll"><table>
            <thead><tr><th>Patient</th><th className="r">Latest estimate</th><th>Threshold</th><th className="r">Visits</th><th>Last visit</th><th>Report</th></tr></thead>
            <tbody>{list.map((r) => (
              <tr key={r.id}><td><a href={`#/patient/${r.id}`}>{r.code}</a></td><td className="r">{pct(r.probability)}</td><td><Level above={r.above_threshold} /></td>
                <td className="r">{r.visits}</td><td>{when(r.last_at)}</td><td><a href={`#/result/${r.last_id}`}>{r.approved ? "Approved" : "Draft"}</a></td></tr>
            ))}</tbody>
          </table>{!list.length && <p className="loading">No patients match.</p>}</section>
        </>
      )}
    </>
  );
}

export function PatientDetail({ id }: { id: string }) {
  const [visits, setVisits] = useState<Assessment[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => { api.patient(id).then((v) => setVisits(v), (e) => setError(e.message)); }, [id]);
  if (error) return <p className="alert error" role="alert">{error}</p>;
  if (!visits) return <p className="loading">Loading…</p>;
  return (
    <>
      <h1>{visits[0].code}</h1>
      <p className="lede">{visits.length} visit{visits.length > 1 ? "s" : ""} · <a href="#/patients">All patients</a></p>
      {visits.length > 1 && <section className="panel"><h2>Estimate over time</h2><Trend visits={visits} /></section>}
      <section className="panel scroll"><table>
        <thead><tr><th>Visit</th><th className="r">Estimate</th><th>Threshold</th><th className="r">BP</th><th className="r">Weight</th><th>Entered by</th><th>Report</th></tr></thead>
        <tbody>{[...visits].reverse().map((v) => (
          <tr key={v.id}><td><a href={`#/result/${v.id}`}>{when(v.created_at)}</a></td><td className="r">{pct(v.result.probability)}</td><td><Level above={v.result.above_threshold} /></td>
            <td className="r">{v.inputs.ap_hi}/{v.inputs.ap_lo}</td><td className="r">{v.inputs.weight} kg</td>
            <td>{{ note: "Note", voice: "Voice", file: "Report file", form: "Form", mixed: "Several ways" }[v.input_mode]}</td><td>{v.approved_at ? "Approved" : "Draft"}</td></tr>
        ))}</tbody>
      </table></section>
    </>
  );
}
