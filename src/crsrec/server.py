"""FastAPI server: the only surface that talks to a browser.

Every route answers with course fields the UI renders and nothing else: no
vectors, no embeddings, no bulk course dumps (spec hard rule). Course codes
in a submitted profile are validated against the ``courses`` table — a typo'd
code that silently vanished would corrupt prerequisite evaluation — so an
unknown code is a 422, never a silent drop.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, db
from .ingest import run as ingest_run
from .pipeline.plan import (
    SEASONS,
    arithmetic_projection,
    graph_constrained_projection,
    load_override,
    plan_semesters,
    required_hours,
)
from .pipeline.recommend import Pick, recommend
from .profile import Entry, Profile, Status, load_profile, save_profile

WEB_DIR = Path(__file__).resolve().parent / "web"

# Recent term pair for the offerings crawl until the UI exposes term choice.
DEFAULT_INGEST_TERMS = ("2025/fall", "2026/spring")

app = FastAPI(title="UIUC Course Recommender", version="0.1")


def get_conn() -> sqlite3.Connection:
    """Per-request connection; tests override this dependency."""
    return db.connect(config.DB_PATH)


_QDRANT = None


def _qdrant():
    global _QDRANT
    if _QDRANT is None:
        from qdrant_client import QdrantClient

        _QDRANT = QdrantClient(path=str(config.QDRANT_PATH))
    return _QDRANT


def ingest_all(conn: sqlite3.Connection, delay: float = 1.0) -> dict:
    """One-command ingest: catalog, then offerings, then programs.

    A seam tests stub, so the HTTP wiring is exercised without the network.
    """
    catalog_report = ingest_run.ingest_catalog(conn, delay=delay)
    offerings_report = ingest_run.ingest_offerings(
        conn, list(DEFAULT_INGEST_TERMS), delay=delay
    )
    programs_report = ingest_run.ingest_programs(
        conn, ingest_run.discover_programs(), delay=delay
    )
    return {
        "catalog_done": catalog_report.done,
        "catalog_failed": catalog_report.failed,
        "offerings_done": offerings_report.done,
        "offerings_failed": offerings_report.failed,
        "programs_done": programs_report.done,
        "programs_failed": programs_report.failed,
    }


class EntryIn(BaseModel):
    code: str
    status: Literal["completed", "in_progress", "transfer"]


class ProfileIn(BaseModel):
    entries: list[EntryIn] = []
    interests: str = ""
    credits_min: int = config.DEFAULT_CREDITS_MIN
    credits_max: int = config.DEFAULT_CREDITS_MAX
    target_term: str = "2027 spring"
    allow_summer: bool = False
    allow_winter: bool = False
    program: str | None = None


class IngestIn(BaseModel):
    delay: float = 1.0


class PlanIn(BaseModel):
    until: str | None = None


def _build_profile(payload: ProfileIn, conn: sqlite3.Connection) -> Profile:
    if payload.credits_min <= 0 or payload.credits_min > payload.credits_max:
        raise HTTPException(422, "credit band must be positive with min <= max")
    parts = payload.target_term.split()
    if len(parts) != 2 or parts[1] not in SEASONS:
        raise HTTPException(422, "target_term must look like '2027 spring'")
    entries = []
    for entry in payload.entries:
        known = conn.execute(
            "SELECT 1 FROM courses WHERE code = ?", (entry.code,)
        ).fetchone()
        if known is None:
            raise HTTPException(422, f"unknown course code: {entry.code}")
        entries.append(Entry(entry.code, Status(entry.status)))
    return Profile(
        entries=tuple(entries),
        interests=payload.interests,
        credits_min=payload.credits_min,
        credits_max=payload.credits_max,
        target_term=payload.target_term,
        allow_summer=payload.allow_summer,
        allow_winter=payload.allow_winter,
        program=payload.program,
    )


def _require_profile(conn: sqlite3.Connection) -> Profile:
    try:
        return load_profile(conn)
    except ValueError:
        raise HTTPException(409, "no saved profile; POST /api/profile first")


def _pick_dicts(picks: tuple[Pick, ...]) -> list[dict]:
    return [asdict(pick) for pick in picks]


@app.get("/api/profile")
def read_profile(conn: sqlite3.Connection = Depends(get_conn)):
    try:
        return load_profile(conn).to_dict()
    except ValueError:
        raise HTTPException(404, "no saved profile")


@app.post("/api/profile")
def write_profile(payload: ProfileIn, conn: sqlite3.Connection = Depends(get_conn)):
    profile = _build_profile(payload, conn)
    save_profile(conn, profile)
    return profile.to_dict()


@app.get("/api/programs")
def list_programs(conn: sqlite3.Connection = Depends(get_conn)):
    rows = conn.execute(
        "SELECT code, name, school, total_hours FROM programs ORDER BY code"
    )
    return [dict(row) for row in rows]


@app.get("/api/requirements")
def list_requirements(
    program: str | None = None,
    evaluate: bool = False,
    conn: sqlite3.Connection = Depends(get_conn),
):
    query = "SELECT name, kind, hours, codes_json, comment FROM requirements"
    params: tuple = ()
    if program is not None:
        query += " WHERE program = ?"
        params = (program,)
    query += " ORDER BY id"
    sections = []
    for row in conn.execute(query, params):
        sections.append(
            {
                "name": row["name"],
                "kind": row["kind"],
                "hours": row["hours"],
                "codes": json.loads(row["codes_json"] or "[]"),
                "comment": row["comment"],
            }
        )
    if evaluate:
        try:
            profile = load_profile(conn)
        except ValueError:
            raise HTTPException(409, "no saved profile; POST /api/profile first")
        from .ingest.programs import Section
        from .profile import satisfied_codes
        from .requirements import evaluate as evaluate_sections

        progress = {
            item.name: item
            for item in evaluate_sections(
                [
                    Section(
                        name=item["name"],
                        kind=item["kind"],
                        hours=item["hours"],
                        codes=tuple(item["codes"]),
                        text=item["comment"] or "",
                    )
                    for item in sections
                ],
                satisfied_codes(profile),
            )
        }
        for item in sections:
            item_progress = progress.get(item["name"])
            item["state"] = item_progress.state
            item["met"] = list(item_progress.met)
            item["missing"] = list(item_progress.missing)
            item["rule"] = item_progress.text
    return sections


@app.get("/api/courses/{code}")
def get_course(code: str, conn: sqlite3.Connection = Depends(get_conn)):
    row = conn.execute(
        "SELECT * FROM courses WHERE code = ?", (code,)
    ).fetchone()
    if row is None:
        raise HTTPException(404, f"unknown course code: {code}")
    notes = [
        note["note"]
        for note in conn.execute(
            "SELECT note FROM prereq_notes WHERE course = ? ORDER BY id", (code,)
        )
    ]
    offerings = [
        f"{term} {year}"
        for year, term in conn.execute(
            "SELECT year, term FROM offerings WHERE course = ?"
            " ORDER BY year DESC, id DESC",
            (code,),
        )
    ]
    return {
        "code": row["code"],
        "title": row["title"],
        "credits_min": row["credits_min"],
        "credits_max": row["credits_max"],
        "level": row["level"],
        "description": row["description"],
        "gen_ed": json.loads(row["gen_ed"] or "[]"),
        "prereq_text": row["prereq_text"],
        "prereq_notes": notes,
        "offerings": offerings,
    }


@app.post("/api/recommend")
def post_recommend(conn: sqlite3.Connection = Depends(get_conn)):
    profile = _require_profile(conn)
    rec = recommend(profile, conn, _qdrant())
    return {
        "picks": _pick_dicts(rec.picks),
        "total_credits_min": rec.total_credits_min,
        "total_credits_max": rec.total_credits_max,
        "notes": list(rec.notes),
    }


@app.post("/api/plan")
def post_plan(payload: PlanIn = PlanIn(), conn: sqlite3.Connection = Depends(get_conn)):
    profile = _require_profile(conn)
    min_hours = required_hours(profile, conn)
    graph_term = graph_constrained_projection(profile, conn, min_hours)
    until = payload.until or graph_term
    semesters = plan_semesters(profile, conn, _qdrant(), until)
    override = load_override(conn)
    return {
        "required_hours": min_hours,
        "assumed_hours_floor": profile.program is None,
        "arithmetic": arithmetic_projection(profile, conn, min_hours),
        "graph_constrained": graph_term,
        "override": (
            {"term": override.term, "is_override": override.is_override}
            if override is not None
            else None
        ),
        "semesters": [
            {
                "term": semester.term,
                "total_credits_min": semester.total_credits_min,
                "upper_div_hours": semester.upper_div_hours,
                "picks": _pick_dicts(semester.picks),
            }
            for semester in semesters
        ],
    }


@app.post("/api/ingest")
def post_ingest(payload: IngestIn = IngestIn(), conn: sqlite3.Connection = Depends(get_conn)):
    return ingest_all(conn, delay=payload.delay)


# The single vanilla-JS page (Task 17); mounted last so API routes win.
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")