"""Ingest term offering pages and derive per-season frequency.

Offering frequency is the difference between a plan that is merely
topologically valid and one a student can actually execute: a course offered
only in fall cannot be scheduled into a spring term, no matter what the
prerequisite graph allows.

A course absent from every crawled term is *not* evidence it is never
offered — the crawl may simply not cover it. :func:`has_offering_data` is the
guard that keeps those two cases apart.
"""

from __future__ import annotations

import re
import sqlite3

# The schedule table pairs a course code cell with a term link cell:
#   <td class="dt-body-left">CS 100</td>
#   <td> ... <a href="/schedule/2025/fall/CS/100">Title</a> ... </td>
_ROW_RE = re.compile(
    r'<td class="dt-body-left">\s*(?P<code>[A-Z]{2,5}\s*\d{3})\s*</td>\s*'
    r'<td>\s*<a href="/schedule/(?P<year>\d{4})/(?P<term>[a-z]+)/'
    r'(?P<subj>[A-Z]{2,5})/(?P<num>\d{3})"',
    re.DOTALL,
)
_LOOSE_CODE_RE = re.compile(r"\b([A-Z]{2,5})\s*(\d{3})\b")


def parse_term_page(html: str, term: str) -> list[str]:
    """Return the course codes offered on a schedule subject page.

    ``term`` is accepted for call-site clarity and parity with the plan; the
    authoritative year/term come from each row's own link.
    """
    codes: list[str] = []
    seen: set[str] = set()
    for match in _ROW_RE.finditer(html):
        code = f"{match.group('subj')} {match.group('num')}"
        if code not in seen:
            seen.add(code)
            codes.append(code)
    if codes:
        return codes

    # Fall back to bare code cells when the link markup differs.
    for match in re.finditer(
        r'<td class="dt-body-left">\s*([A-Z]{2,5}\s*\d{3})\s*</td>', html
    ):
        code = match.group(1)
        if code not in seen:
            seen.add(code)
            codes.append(code)
    return codes


def _split_term(term: str) -> tuple[int | None, str]:
    """Split "2025 fall" into (2025, "fall")."""
    parts = term.split()
    if len(parts) >= 2 and parts[0].isdigit():
        return int(parts[0]), parts[1].lower()
    if len(parts) == 1:
        return None, parts[0].lower()
    return None, term.lower()


def record_offerings(conn: sqlite3.Connection, course: str, term: str) -> None:
    """Record that ``course`` is offered in ``term``.

    Idempotent: the unique constraint on (course, year, term) means a
    re-crawl does not inflate frequency counts.
    """
    year, season = _split_term(term)
    conn.execute(
        "INSERT OR IGNORE INTO offerings (course, year, term) VALUES (?, ?, ?)",
        (course, year, season),
    )
    conn.commit()


def term_frequency(conn: sqlite3.Connection, course: str) -> dict[str, int]:
    """Return season -> number of observed terms for ``course``."""
    rows = conn.execute(
        "SELECT term, COUNT(*) AS n FROM offerings WHERE course = ? GROUP BY term",
        (course,),
    ).fetchall()
    return {row["term"]: row["n"] for row in rows}


def has_offering_data(conn: sqlite3.Connection, course: str) -> bool:
    """True when we have observed at least one term for ``course``.

    False means "no data", never "never offered" — callers must not read the
    absence of rows as a scheduling constraint.
    """
    row = conn.execute(
        "SELECT 1 FROM offerings WHERE course = ? LIMIT 1", (course,)
    ).fetchone()
    return row is not None