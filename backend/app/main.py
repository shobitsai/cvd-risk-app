import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

load_dotenv(Path(__file__).parent.parent / ".env")

from . import extract, llm, report, store  # noqa: E402
from .fields import INPUT_FIELDS, LABELS, PatientInput  # noqa: E402
from .risk import SIMULATABLE, UNRELIABLE, RiskModel  # noqa: E402

MAX_FILE = 10 * 1024 * 1024
MAX_ROWS = 1000
state: dict[str, RiskModel] = {}


@asynccontextmanager
async def lifespan(_):
    if "model" not in state:
        state["model"] = RiskModel()
    yield


app = FastAPI(title="CVD Risk Decision Support", lifespan=lifespan)


def readable(errors) -> str:
    out = []
    for e in errors:
        field = next((p for p in reversed(e["loc"]) if p in LABELS), None)
        msg = "is missing" if e["type"] == "missing" or e.get("input") is None else e["msg"].removeprefix("Value error, ")
        out.append(f"{LABELS[field]}: {msg}" if field else msg)
    return "; ".join(out)


@app.exception_handler(RequestValidationError)
async def invalid(_, exc):
    return JSONResponse({"detail": readable(exc.errors())}, status_code=422)


class NoteIn(BaseModel):
    text: str = Field(min_length=3, max_length=20000)


class AssessIn(BaseModel):
    code: str = Field(min_length=1, max_length=40, pattern=r"\S")
    input_mode: Literal["note", "voice", "file", "form", "mixed"]
    inputs: PatientInput
    confirmed: Literal[True]


class SimulateIn(BaseModel):
    inputs: PatientInput
    changes: dict[Literal["ap_hi", "ap_lo", "weight", "cholesterol", "active"], float]


class ReportEdit(BaseModel):
    summary: str = Field(min_length=1, max_length=4000)
    drivers: list[str] = Field(max_length=15)
    recommendations: list[str] = Field(max_length=15)
    approve: bool = False


@app.get("/api/info")
def info():
    m = state["model"]
    return {"gemini": llm.available(), "threshold": m.threshold, "learned": m.learned,
            "unreliable": UNRELIABLE, "simulatable": SIMULATABLE}


# Plain "def" endpoints run in FastAPI's thread pool, so slow Gemini calls do not block others.
@app.post("/api/extract/text")
def extract_text(body: NoteIn):
    return extract.from_text(body.text)


def sniff(data: bytes) -> str | None:
    if data[:5] == b"%PDF-":
        return "application/pdf"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if b"\x00" not in data:
        return "text/plain"
    return None


def read_upload(file: UploadFile) -> bytes:
    data = file.file.read(MAX_FILE + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_FILE:
        raise HTTPException(413, "The file is larger than 10 MB.")
    return data


@app.post("/api/extract/file")
def extract_file(file: UploadFile):
    data = read_upload(file)
    mime = sniff(data)
    if not mime:
        raise HTTPException(415, "Use a PDF, a PNG/JPG/WebP photo, or a text file.")
    try:
        return extract.from_file(data, mime)
    except extract.UnreadableFile as e:
        raise HTTPException(422, str(e))


@app.post("/api/assess")
def assess(body: AssessIn):
    result = state["model"].assess(body.inputs)
    inputs = body.inputs.model_dump()
    aid = store.add(body.code.strip(), body.input_mode, inputs, result, report.write(result, inputs))
    return store.get(aid)


@app.post("/api/simulate")
def simulate(body: SimulateIn):
    try:
        return state["model"].simulate(body.inputs, body.changes)
    except ValidationError as e:
        raise HTTPException(422, readable(e.errors()))


def found(a):
    if not a:
        raise HTTPException(404, "Not found.")
    return a


@app.get("/api/assessments/{aid}")
def one(aid: int):
    return found(store.get(aid))


@app.put("/api/assessments/{aid}/report")
def edit_report(aid: int, body: ReportEdit):
    old = found(store.get(aid))["report"]
    drivers = [{"text": t} for t in body.drivers if t.strip()]
    recs = [{"text": t} for t in body.recommendations if t.strip()]
    changed = (body.summary != old["summary"] or [d["text"] for d in drivers] != [d["text"] for d in old["drivers"]]
               or [r["text"] for r in recs] != [r["text"] for r in old["recommendations"]])
    new = {**old, "summary": body.summary, "recommendations": recs, "edited": old.get("edited", False) or changed}
    if changed:
        new["drivers"] = drivers
    store.set_report(aid, new, body.approve)
    return store.get(aid)


@app.get("/api/patients")
def patients():
    return store.patients()


@app.get("/api/patients/{pid}")
def patient(pid: int):
    return found(store.history(pid))


@app.post("/api/batch")
def batch(file: UploadFile):
    data = read_upload(file)
    try:
        df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    except Exception:
        raise HTTPException(422, "This file could not be read as CSV.")
    df.columns = [str(c).strip().lower() for c in df.columns]
    if missing := [c for c in INPUT_FIELDS if c not in df.columns]:
        raise HTTPException(422, "Missing columns: " + ", ".join(missing) + ". Download the template to see the format.")
    if len(df) > MAX_ROWS:
        raise HTTPException(413, f"Please upload at most {MAX_ROWS} rows at a time.")
    m, rows, good = state["model"], [], []
    for i, r in enumerate(df.to_dict("records")):
        code = r.get("code")
        row = {"row": i + 2, "code": code if isinstance(code, str) and code.strip() else f"Row {i + 2}"}
        try:
            p = PatientInput(**{f: r[f] if isinstance(r[f], str) else None for f in INPUT_FIELDS})
            row |= {"inputs": p.model_dump(), "warnings": [w["label"] for w in m.warnings(p.features())]}
            good.append((row, p.features()))
        except ValidationError as e:
            row["error"] = readable(e.errors())
        rows.append(row)
    if good:
        for (row, _), p in zip(good, m.score([f for _, f in good])):
            row |= {"probability": float(p), "above_threshold": bool(p >= m.threshold)}
    return {"rows": rows, "scored": len(good), "failed": len(rows) - len(good), "threshold": m.threshold}


DIST = Path(__file__).parent.parent.parent / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(DIST / "index.html")
