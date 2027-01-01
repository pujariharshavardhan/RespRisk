"""SQLite prediction history for the demo app (spec AC-7.2). Owner: WP8.

One table, ``predictions`` (id, ts, filename, age, spo2, sex, smoking, pack_years, symptoms_json, disease,
disease_prob, risk_tier, risk_prob, top3_json), at ``cfg.paths.app_db`` (default ``app/predictions.db``,
gitignored). The uploaded audio is never stored: only its file name and the prediction.

::

    from app import db
    db.init_db(path)
    row_id = db.insert_prediction(path, record)   # record: dict with the column names above (minus id, ts)
    rows = db.recent(path, 5)                     # newest first, list of dicts
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

COLUMNS = ("id", "ts", "filename", "age", "spo2", "sex", "smoking", "pack_years", "symptoms_json", "disease",
           "disease_prob", "risk_tier", "risk_prob", "top3_json")

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    filename TEXT,
    age REAL,
    spo2 REAL,
    sex TEXT,
    smoking TEXT,
    pack_years REAL,
    symptoms_json TEXT,
    disease TEXT,
    disease_prob REAL,
    risk_tier TEXT,
    risk_prob REAL,
    top3_json TEXT
)
"""


def _connect(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), timeout=5.0)
    con.row_factory = sqlite3.Row
    return con


def init_db(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(path) as con:
        con.execute(SCHEMA)
    con.close()
    return path


def insert_prediction(path: str | Path, record: Mapping[str, Any]) -> int:
    """Insert one prediction; ``symptoms`` / ``top3`` may be given as Python objects instead of JSON."""
    rec = dict(record)
    if "symptoms_json" not in rec:
        rec["symptoms_json"] = json.dumps(list(rec.pop("symptoms", [])))
    if "top3_json" not in rec:
        rec["top3_json"] = json.dumps(rec.pop("top3", []))
    rec.setdefault("ts", datetime.now(timezone.utc).replace(microsecond=0).isoformat())
    cols = [c for c in COLUMNS if c != "id"]
    values = [rec.get(c) for c in cols]
    init_db(path)
    con = _connect(path)
    try:
        with con:
            cur = con.execute(f"INSERT INTO predictions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                              values)
        return int(cur.lastrowid)
    finally:
        con.close()


def recent(path: str | Path, n: int = 5) -> list[dict]:
    """The newest ``n`` rows as dicts (``symptoms`` and ``top3`` decoded alongside the JSON columns)."""
    path = Path(path)
    if not path.is_file() or n <= 0:
        return []
    con = _connect(path)
    try:
        try:
            rows = con.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (int(n),)).fetchall()
        except sqlite3.OperationalError:
            return []
    finally:
        con.close()
    out = []
    for r in rows:
        d = dict(r)
        d["symptoms"] = json.loads(d.get("symptoms_json") or "[]")
        d["top3"] = json.loads(d.get("top3_json") or "[]")
        out.append(d)
    return out


def count(path: str | Path) -> int:
    path = Path(path)
    if not path.is_file():
        return 0
    con = _connect(path)
    try:
        return int(con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
    except sqlite3.OperationalError:
        return 0
    finally:
        con.close()
