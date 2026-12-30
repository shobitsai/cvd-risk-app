"""SQLite storage for patients and their assessments."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients(
  id INTEGER PRIMARY KEY, code TEXT NOT NULL UNIQUE COLLATE NOCASE, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assessments(
  id INTEGER PRIMARY KEY, patient_id INTEGER NOT NULL REFERENCES patients(id),
  created_at TEXT NOT NULL, input_mode TEXT NOT NULL, inputs TEXT NOT NULL,
  result TEXT NOT NULL, report TEXT NOT NULL, approved_at TEXT);
CREATE INDEX IF NOT EXISTS by_patient ON assessments(patient_id);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def db():
    con = sqlite3.connect(os.environ.get("CVD_DB") or Path(__file__).parent.parent / "cvd.db")
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        with con:
            yield con
    finally:
        con.close()


def _row(r) -> dict:
    d = dict(r)
    for k in ("inputs", "result", "report"):
        d[k] = json.loads(d[k])
    return d


JOINED = "SELECT a.*, p.code FROM assessments a JOIN patients p ON p.id = a.patient_id "


def add(code: str, mode: str, inputs: dict, result: dict, report: dict) -> int:
    with db() as c:
        c.execute("INSERT OR IGNORE INTO patients(code, created_at) VALUES(?,?)", (code, now()))
        pid = c.execute("SELECT id FROM patients WHERE code=?", (code,)).fetchone()["id"]
        return c.execute("INSERT INTO assessments(patient_id, created_at, input_mode, inputs, result, report) "
                         "VALUES(?,?,?,?,?,?)", (pid, now(), mode, json.dumps(inputs), json.dumps(result),
                                                 json.dumps(report))).lastrowid


def get(aid: int) -> dict | None:
    with db() as c:
        r = c.execute(JOINED + "WHERE a.id=?", (aid,)).fetchone()
        return _row(r) if r else None


def set_report(aid: int, report: dict, approve: bool):
    with db() as c:
        c.execute("UPDATE assessments SET report=?, approved_at=? WHERE id=?",
                  (json.dumps(report), now() if approve else None, aid))


def patients() -> list[dict]:
    with db() as c:
        rows = c.execute("""SELECT p.id, p.code, COUNT(a.id) AS visits, MAX(a.id) AS last_id
                            FROM patients p JOIN assessments a ON a.patient_id = p.id
                            GROUP BY p.id ORDER BY last_id DESC""").fetchall()
        out = []
        for r in rows:
            a = _row(c.execute("SELECT * FROM assessments WHERE id=?", (r["last_id"],)).fetchone())
            out.append({"id": r["id"], "code": r["code"], "visits": r["visits"], "last_id": r["last_id"],
                        "last_at": a["created_at"], "probability": a["result"]["probability"],
                        "above_threshold": a["result"]["above_threshold"], "approved": bool(a["approved_at"]),
                        "warnings": len(a["result"]["warnings"])})
        return out


def history(pid: int) -> list[dict]:
    with db() as c:
        return [_row(r) for r in c.execute(JOINED + "WHERE p.id=? ORDER BY a.id", (pid,)).fetchall()]
