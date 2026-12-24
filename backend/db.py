#!/usr/bin/env python3
"""SQLite persistence for analyses. Stdlib sqlite3 — no extra dependency for a
localhost single-user app.

One row per analysis: what was uploaded, every stage's status, the prediction,
the grounded claims, the narrative and its verification result. Nothing here is
summarised or discarded — the full claims/verification JSON is kept so a past
analysis can be re-displayed exactly as it was first shown.
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id               TEXT PRIMARY KEY,
    created_at       TEXT NOT NULL,
    source_type      TEXT NOT NULL,       -- 'text' | 'upload'
    filename         TEXT,
    duration_sec     REAL,
    transcript_words INTEGER,
    engagement_level TEXT NOT NULL,
    stages_json      TEXT NOT NULL,
    claims_json      TEXT NOT NULL,
    strengths_json   TEXT NOT NULL,
    watch_json       TEXT NOT NULL,
    narrative        TEXT,
    narrative_model  TEXT,
    verification_json TEXT,
    model_performance_json TEXT,
    media_url        TEXT,
    moments_json      TEXT,
    model_used        TEXT
);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at DESC);
"""


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def save_analysis(*, source_type: str, filename: str | None,
                  duration_sec: float | None, transcript_words: int | None,
                  report: dict) -> str:
    aid = str(uuid.uuid4())
    with connect() as conn:
        conn.execute(
            """INSERT INTO analyses
               (id, created_at, source_type, filename, duration_sec,
                transcript_words, engagement_level, stages_json, claims_json,
                strengths_json, watch_json, narrative, narrative_model,
                verification_json, model_performance_json, media_url,
                moments_json, model_used)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (aid, datetime.now(timezone.utc).isoformat(), source_type, filename,
             duration_sec, transcript_words, report["engagement_level"],
             json.dumps(report.get("stages", {})),
             json.dumps(report.get("claims", [])),
             json.dumps(report.get("strengths", [])),
             json.dumps(report.get("watch", [])),
             report.get("narrative"), report.get("narrative_model"),
             json.dumps(report.get("verification", {})),
             json.dumps(report.get("model_performance", {})),
             report.get("media_url"),
             json.dumps(report.get("moments", [])),
             report.get("model_used")))
    return aid


def list_analyses(limit: int = 50) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, created_at, source_type, filename, duration_sec,
                      transcript_words, engagement_level
               FROM analyses ORDER BY created_at DESC LIMIT ?""",
            (limit,)).fetchall()
    return [dict(r) for r in rows]


def get_analysis(aid: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?",
                           (aid,)).fetchone()
    if not row:
        return None
    d = dict(row)
    for k in ("stages_json", "claims_json", "strengths_json", "watch_json",
              "verification_json", "model_performance_json", "moments_json"):
        d[k[:-5]] = json.loads(d.pop(k) or "null")
    return d


def delete_analysis(aid: str) -> bool:
    with connect() as conn:
        cur = conn.execute("DELETE FROM analyses WHERE id = ?", (aid,))
    return cur.rowcount > 0


def stats() -> dict:
    with connect() as conn:
        row = conn.execute(
            """SELECT COUNT(*) n,
                      SUM(CASE WHEN engagement_level='High' THEN 1 ELSE 0 END) high,
                      SUM(CASE WHEN engagement_level='Medium' THEN 1 ELSE 0 END) medium,
                      SUM(CASE WHEN engagement_level='Low' THEN 1 ELSE 0 END) low
               FROM analyses""").fetchone()
    return dict(row)
