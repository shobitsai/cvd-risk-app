import { useEffect, useState } from "react";
import About from "./About";
import { api, type Info } from "./api";
import Batch from "./Batch";
import NewAssessment from "./NewAssessment";
import { PatientDetail, PatientList } from "./Patients";
import ResultPage from "./Result";

const NAV = [["new", "New assessment"], ["patients", "Patients"], ["batch", "Many patients"], ["about", "About the model"]];
const read = () => location.hash.replace(/^#\/?/, "").split("/");

export default function App() {
  const [[page = "", id = ""], setRoute] = useState(read);
  const [info, setInfo] = useState<Info | null>(null);
  const [down, setDown] = useState("");

  useEffect(() => {
    const go = () => { setRoute(read()); scrollTo(0, 0); };
    addEventListener("hashchange", go);
    api.info().then(setInfo, (e) => setDown(e.message));
    return () => removeEventListener("hashchange", go);
  }, []);

  const current = page === "result" || page === "patient" ? "patients" : page || "new";
  return (
    <div className="shell">
      <header className="side">
        <a className="brand" href="#/new">
          <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M2 17h7l3-9 6 17 3.5-8H30" /></svg>
          <span>CVD Risk<small>Decision support</small></span>
        </a>
        <nav>
          {NAV.map(([key, label]) => (
            <a key={key} href={`#/${key}`} aria-current={current === key ? "page" : undefined}>{label}</a>
          ))}
        </nav>
        <p className="side-note">Student prototype. Not a diagnostic device. Use made-up patients only.</p>
      </header>
      <main>
        {down && <p className="alert error" role="alert">{down}</p>}
        {page === "result" ? <ResultPage key={id} id={id} />
          : page === "patient" ? <PatientDetail key={id} id={id} />
          : page === "patients" ? <PatientList />
          : page === "batch" ? <Batch />
          : page === "about" ? <About info={info} />
          : <NewAssessment info={info} />}
      </main>
    </div>
  );
}
