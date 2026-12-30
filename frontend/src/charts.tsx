import { useState } from "react";
import { pct, type Assessment, type Factor } from "./api";

/** Diverging bars: how far each factor pushes the score down (left) or up (right). */
export function FactorChart({ factors }: { factors: Factor[] }) {
  const [table, setTable] = useState(false);
  const [all, setAll] = useState(false);
  const rows = all ? factors : [...factors.filter((f) => f.reliable).slice(0, 6), ...factors.filter((f) => !f.reliable)];
  const max = Math.max(...factors.map((f) => Math.abs(f.contribution)), 1e-6);
  return (
    <div className="chart">
      <div className="row between">
        <ul className="legend">
          <li><i className="lowers" />Lowers the estimate</li><li><i className="raises" />Raises it</li><li><i className="unsure" />Almost no weight in this model</li>
        </ul>
        <button type="button" className="link noprint" onClick={() => setTable(!table)}>{table ? "Show chart" : "Show table"}</button>
      </div>
      {table ? (
        <div className="scroll"><table>
          <thead><tr><th>Factor</th><th>Value</th><th>Effect</th><th className="r">Share of influence</th></tr></thead>
          <tbody>{factors.map((f) => (
            <tr key={f.feature}><td>{f.label}</td><td>{f.display}</td><td>{f.reliable ? (f.direction === "raises" ? "Raises" : "Lowers") : "Almost none"}</td><td className="r">{pct(f.share)}</td></tr>
          ))}</tbody>
        </table></div>
      ) : (
        <>
          <ul className="bars">
            {rows.map((f) => {
              const tone = f.reliable ? f.direction : "unsure", w = (Math.abs(f.contribution) / max) * 50;
              const tip = f.reliable ? `${f.direction === "raises" ? "Raises" : "Lowers"} the estimate. ${pct(f.share)} of the model's total influence.` : f.note!;
              return (
                <li key={f.feature} tabIndex={0} aria-label={`${f.label}, ${f.display}. ${tip}`}>
                  <span className="what">{f.label}<small>{f.display}</small></span>
                  <span className="track"><i className={tone} style={f.direction === "raises" ? { left: "50%", width: `${w}%` } : { right: "50%", width: `${w}%` }} /></span>
                  <span className="tip" aria-hidden="true">{tip}</span>
                </li>
              );
            })}
          </ul>
          <button type="button" className="link noprint" onClick={() => setAll(!all)}>{all ? "Show main factors" : "Show all 13 factors"}</button>
        </>
      )}
    </div>
  );
}

/** One patient's estimate across visits. */
export function Trend({ visits }: { visits: Assessment[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 640, H = 220, L = 44, R = 60, T = 14, B = 30;
  const x = (i: number) => L + (visits.length === 1 ? 0.5 : i / (visits.length - 1)) * (W - L - R);
  const y = (p: number) => T + (1 - p) * (H - T - B);
  const threshold = visits[visits.length - 1].result.threshold;
  const last = visits.length - 1, h = hover ?? last;
  return (
    <figure className="trend">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Estimated likelihood over ${visits.length} visits, latest ${pct(visits[last].result.probability)}`}
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const b = e.currentTarget.getBoundingClientRect(), px = ((e.clientX - b.left) / b.width) * W;
          setHover(visits.reduce((best, _, i) => (Math.abs(x(i) - px) < Math.abs(x(best) - px) ? i : best), 0));
        }}>
        {[0, 0.25, 0.5, 0.75, 1].map((p) => (
          <g key={p}><line className="grid-line" x1={L} x2={W - R} y1={y(p)} y2={y(p)} /><text x={L - 8} y={y(p) + 4} textAnchor="end">{p * 100}%</text></g>
        ))}
        <line className="threshold" x1={L} x2={W - R} y1={y(threshold)} y2={y(threshold)} />
        <text x={W - R + 6} y={y(threshold) + 4}>{pct(threshold)}</text>
        {hover !== null && <line className="cross" x1={x(h)} x2={x(h)} y1={T} y2={H - B} />}
        <polyline points={visits.map((v, i) => `${x(i)},${y(v.result.probability)}`).join(" ")} />
        {visits.map((v, i) => <circle key={v.id} cx={x(i)} cy={y(v.result.probability)} r={i === h ? 6 : 4.5} />)}
        {visits.map((v, i) => (i === 0 || i === last) && (
          <text key={v.id} x={x(i)} y={H - 8} textAnchor="middle">Visit {i + 1}</text>
        ))}
      </svg>
      <figcaption>Visit {h + 1}, {new Date(visits[h].created_at).toLocaleDateString()}: <b>{pct(visits[h].result.probability)}</b>. Dashed line: screening threshold.</figcaption>
    </figure>
  );
}
