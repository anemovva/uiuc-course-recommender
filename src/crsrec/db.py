"""SQLite connection and schema.

The catalog is relational and graph-shaped, so SQLite is the store of record.
Qdrant holds vectors only; nothing here is derived from the vector index.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from . import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS courses (
    code          TEXT PRIMARY KEY,
    subject       TEXT NOT NULL,
    number        TEXT NOT NULL,
    title         TEXT NOT NULL,
    -- Credit ranges ("3 or 4 Hours", "2 to 4 Hours") need both bounds.
    -- Collapsing to a single column silently miscounts every credit budget.
    credits_min   INTEGER,
    credits_max   INTEGER,
    level         INTEGER,
    description   TEXT,
    gen_ed        TEXT,
    prereq_text   TEXT
);

CREATE TABLE IF NOT EXISTS prereq_expr (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    course          TEXT NOT NULL,
    expression_json TEXT NOT NULL,
    -- The kind belongs to the whole expression, not to individual edges.
    kind            TEXT NOT NULL DEFAULT 'required'
);

CREATE TABLE IF NOT EXISTS prereq_edges (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    course     TEXT NOT NULL,
    depends_on TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'required',
    UNIQUE (course, depends_on, kind)
);

CREATE TABLE IF NOT EXISTS prereq_notes (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    course TEXT NOT NULL,
    note   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS offerings (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    course TEXT NOT NULL,
    year   INTEGER NOT NULL,
    term   TEXT NOT NULL,
    UNIQUE (course, year, term)
);

CREATE TABLE IF NOT EXISTS programs (
    code        TEXT PRIMARY KEY,
    name        TEXT,
    school      TEXT,
    total_hours INTEGER
);

CREATE TABLE IF NOT EXISTS requirements (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    program    TEXT NOT NULL,
    name       TEXT,
    kind       TEXT NOT NULL,
    hours      INTEGER,
    codes_json TEXT,
    comment    TEXT
);

CREATE TABLE IF NOT EXISTS profile (
    id   INTEGER PRIMARY KEY,
    name TEXT
);

CREATE TABLE IF NOT EXISTS profile_courses (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_id INTEGER NOT NULL,
    code       TEXT NOT NULL,
    state      TEXT NOT NULL CHECK (state IN ('completed', 'in_progress', 'transfer')),
    UNIQUE (profile_id, code)
);

CREATE INDEX IF NOT EXISTS idx_courses_subject ON courses (subject);
CREATE INDEX IF NOT EXISTS idx_prereq_expr_course ON prereq_expr (course);
CREATE INDEX IF NOT EXISTS idx_prereq_edges_course ON prereq_edges (course);
CREATE INDEX IF NOT EXISTS idx_prereq_edges_depends ON prereq_edges (depends_on);
CREATE INDEX IF NOT EXISTS idx_offerings_course ON offerings (course);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Open (creating parents) a SQLite connection with Row access and FKs on."""
    target = Path(path) if path is not None else config.DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """Create every table if absent. Safe to call repeatedly."""
    conn.executescript(_SCHEMA)
    conn.commit()