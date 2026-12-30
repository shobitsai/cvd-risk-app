import { pct, type Info } from "./api";

const NAMES: Record<string, [string, string]> = {
  age_years: ["Age", "years"], height: ["Height", "cm"], weight: ["Weight", "kg"], ap_hi: ["Systolic BP", "mmHg"], ap_lo: ["Diastolic BP", "mmHg"],
  smoke: ["Smoking", ""], alco: ["Alcohol", ""], gluc: ["Glucose", ""],
};

export default function About({ info }: { info: Info | null }) {
  return (
    <div className="prose">
      <h1>About the model</h1>
      <p className="lede">What the score means, and where not to trust it.</p>
      <section className="panel">
        <h2>What it estimates</h2>
        <p>The likelihood that cardiovascular disease is present at the time of the examination. It is not a 10-year risk, because the training data has no follow-up over time.</p>
        <p>About half of the people in the training data had the disease. That is far higher than in the general public, so scores will look high for ordinary screening.</p>
        <h2>How it was built</h2>
        <p>XGBoost with sigmoid calibration, trained on 54,031 records from the Kaggle Cardiovascular Disease dataset. On 13,508 patients it had not seen, its AUC was 0.80. It has not been tested on a separate population.</p>
        <p>Medical rules are built in: the score cannot fall when systolic blood pressure, age, weight, cholesterol, glucose, smoking or alcohol get worse, or when physical activity stops.</p>
        {info && <p>The screening threshold is {pct(info.threshold)}, chosen on training data. On the test patients it found 81% of those with disease, and correctly cleared 62% of those without.</p>}
      </section>
      {info && (
        <section className="panel">
          <h2>Factors the model barely uses</h2>
          <p>For patients with these, the true risk may be higher than the score. The app shows a caution.</p>
          <ul>{Object.entries(info.unreliable).map(([k, v]) => <li key={k}><b>{NAMES[k][0]}.</b> {v}</li>)}</ul>
          <h2>Range the model learned from</h2>
          <p>Outside these ranges the score barely changes, so the app shows a caution.</p>
          <table><tbody>{Object.entries(info.learned).map(([k, [lo, hi]]) => <tr key={k}><td>{NAMES[k][0]}</td><td className="r">{lo} to {hi} {NAMES[k][1]}</td></tr>)}</tbody></table>
        </section>
      )}
      <section className="panel">
        <h2>Where patient data goes</h2>
        <p>Assessments are stored in a database file on this computer. {info?.gemini
          ? "Notes and uploaded reports are sent to Google Gemini for reading, and the score, main factors and lifestyle answers are sent to write the report. The patient code is not sent."
          : "Gemini is not set up, so notes, files and reports are handled on this computer."} Dictation uses your browser's own speech service.</p>
      </section>
    </div>
  );
}
