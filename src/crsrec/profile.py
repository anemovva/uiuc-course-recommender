"""Student profile: three course states, interests, and term toggles.

Persistence is deliberately boring: one JSON row holds the full profile and
``profile_courses`` mirrors the entries so prerequisite evaluation stays a
set lookup. The three-state model is a spec constraint — completed,
in_progress, transfer. Transfer is a UIUC code the student says it replaces,
and it counts as earned hours; in-progress counts toward prerequisite
satisfaction but not toward earned hours until the term ends.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from enum import StrEnum

from .ingest.programs import ProgramMeta, Section


class Status(StrEnum):
    COMPLETED = "completed"
    IN_PROGRESS = "in_progress"
    TRANSFER = "transfer"


@dataclass(frozen=True)
class Entry:
    code: str
    status: Status

    def to_dict(self) -> dict:
        return {"code": self.code, "status": self.status.value}

    @classmethod
    def from_dict(cls, raw: dict) -> Entry:
        return cls(code=raw["code"], status=Status(raw["status"]))


@dataclass(frozen=True)
class Profile:
    entries: tuple[Entry, ...]
    interests: str
    credits_min: int
    credits_max: int
    target_term: str
    # Summer and winter are opt-in toggles, off by default (spec); the
    # planner caps winter placements at one course per term.
    allow_summer: bool = False
    allow_winter: bool = False
    program: str | None = None

    def to_dict(self) -> dict:
        return {
            "entries": [entry.to_dict() for entry in self.entries],
            "interests": self.interests,
            "credits_min": self.credits_min,
            "credits_max": self.credits_max,
            "target_term": self.target_term,
            "allow_summer": self.allow_summer,
            "allow_winter": self.allow_winter,
            "program": self.program,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> Profile:
        return cls(
            entries=tuple(Entry.from_dict(item) for item in raw["entries"]),
            interests=raw["interests"],
            credits_min=raw["credits_min"],
            credits_max=raw["credits_max"],
            target_term=raw["target_term"],
            allow_summer=raw["allow_summer"],
            allow_winter=raw["allow_winter"],
            program=raw.get("program"),
        )


def satisfied_codes(profile: Profile) -> frozenset[str]:
    """Every entry's code, regardless of status.

    In-progress and transfer courses both count toward prerequisite
    satisfaction (key decision); earned hours are the stricter view.
    """
    return frozenset(entry.code for entry in profile.entries)


def _hours_for(
    profile: Profile,
    conn: sqlite3.Connection,
    statuses: tuple[Status, ...],
) -> int:
    codes = [
        entry.code for entry in profile.entries if entry.status in statuses
    ]
    if not codes:
        return 0
    placeholders = ",".join("?" * len(codes))
    rows = conn.execute(
        f"SELECT code, credits_min FROM courses WHERE code IN ({placeholders})",
        codes,
    )
    mins = {row["code"]: (row["credits_min"] or 0) for row in rows}
    return sum(mins.get(code, 0) for code in codes)


def earned_hours(profile: Profile, conn: sqlite3.Connection) -> int:
    """Credits from COMPLETED and TRANSFER entries only.

    In-progress credits are not earned until the term ends. Codes missing
    from the catalog contribute 0.
    """
    return _hours_for(profile, conn, (Status.COMPLETED, Status.TRANSFER))


def projected_hours(profile: Profile, conn: sqlite3.Connection) -> int:
    """Earned hours plus in-progress hours."""
    return earned_hours(profile, conn) + _hours_for(
        profile, conn, (Status.IN_PROGRESS,)
    )


# The shipped schema's ``profile`` table has nowhere to hold a JSON payload,
# so this idempotent table rides along with profile.py instead of migrating
# db.py's schema (ledger ruling, Task 9). Single-profile app: row id 1.
_META_TABLE = """
CREATE TABLE IF NOT EXISTS profile_json (
    id      INTEGER PRIMARY KEY,
    payload TEXT NOT NULL
)
"""
_PROFILE_ID = 1


def _ensure_meta_table(conn: sqlite3.Connection) -> None:
    conn.execute(_META_TABLE)


def save_profile(conn: sqlite3.Connection, profile: Profile) -> None:
    """Persist the profile as one JSON row plus a ``profile_courses`` mirror."""
    _ensure_meta_table(conn)
    conn.execute(
        "INSERT OR REPLACE INTO profile_json (id, payload) VALUES (?, ?)",
        (_PROFILE_ID, json.dumps(profile.to_dict())),
    )
    conn.execute(
        "DELETE FROM profile_courses WHERE profile_id = ?", (_PROFILE_ID,)
    )
    for entry in profile.entries:
        conn.execute(
            "INSERT INTO profile_courses (profile_id, code, state)"
            " VALUES (?, ?, ?)",
            (_PROFILE_ID, entry.code, entry.status.value),
        )
    conn.commit()


def load_profile(conn: sqlite3.Connection) -> Profile:
    """Return the saved profile; raises ValueError when none is saved."""
    _ensure_meta_table(conn)
    row = conn.execute(
        "SELECT payload FROM profile_json WHERE id = ?", (_PROFILE_ID,)
    ).fetchone()
    if row is None:
        raise ValueError("no saved profile")
    return Profile.from_dict(json.loads(row["payload"]))


def load_program(
    conn: sqlite3.Connection, slug: str | None
) -> ProgramMeta | None:
    """Rebuild :class:`ProgramMeta` from the stored programs/requirements rows.

    ``None`` when no program is selected or the slug is unknown. The rebuild
    returns ``upper_div_min=None``: the ingest schema does not persist that
    field (ledger ruling, Task 9).
    """
    if slug is None:
        return None
    row = conn.execute(
        "SELECT * FROM programs WHERE code = ?", (slug,)
    ).fetchone()
    if row is None:
        return None
    sections = [
        Section(
            name=section_row["name"],
            kind=section_row["kind"],
            hours=section_row["hours"],
            codes=tuple(json.loads(section_row["codes_json"] or "[]")),
            text=section_row["comment"] or "",
        )
        for section_row in conn.execute(
            "SELECT * FROM requirements WHERE program = ? ORDER BY id", (slug,)
        )
    ]
    return ProgramMeta(
        min_hours=row["total_hours"], upper_div_min=None, sections=sections
    )