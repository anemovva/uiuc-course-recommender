"""Infer prerequisite expressions the deterministic parser could not read.

Some catalog prerequisite strings name real courses but cannot be parsed into
an AND-of-ORs ("consent of instructor (CS 225)", or prose with no
``Prerequisites:`` label). For those, the LLM is asked for a strict JSON
expression, and the result is stored under ``kind='inferred'`` so the UI can
mark it as machine-guessed.

Nothing here ever replaces a parsed expression or a note: a course that
already has any ``prereq_expr`` row, or whose text names no real course, is
left alone. An answer that fails validation — malformed shape, or a single
invented course code — is rejected wholesale and the course keeps its note
(Review Focus 5).
"""

from __future__ import annotations

import json
import re
import sqlite3

from .. import llm
from .prereqs import _codes, parse_prereq

_SYSTEM = (
    "You extract prerequisite relationships from UIUC course catalog text. "
    'Reply with ONLY a JSON object of the form {"expression": [["CS 124"], '
    '["CS 225", "MATH 221"]]} meaning AND-of-ORs: every inner list must be '
    "satisfied, and each inner list is satisfied by any one of its codes. "
    "Use only course codes that appear in the given text. If the text states "
    'no course prerequisite, reply {"expression": []}.'
)

_SPACE_RE = re.compile(r"\s+")


def _normalise(code: str) -> str:
    return _SPACE_RE.sub(" ", code.strip().upper())


def _validated_expression(
    answer: object, known: set[str], self_code: str
) -> tuple[tuple[str, ...], ...] | None:
    """Return the expression, or None when the answer must be rejected whole."""
    if not isinstance(answer, dict):
        return None
    raw = answer.get("expression")
    if not isinstance(raw, list) or not raw:
        return None
    clauses: list[tuple[str, ...]] = []
    for clause in raw:
        if not isinstance(clause, list) or not clause:
            return None
        codes: list[str] = []
        for item in clause:
            if not isinstance(item, str):
                return None
            code = _normalise(item)
            if code not in known or code == self_code:
                return None  # invented or self-referential: reject everything
            codes.append(code)
        clauses.append(tuple(codes))
    return tuple(clauses)


def infer_prereqs(conn: sqlite3.Connection) -> int:
    """Ask the LLM about unparsed-but-course-bearing prereq strings.

    Returns the number of courses given a new ``inferred`` expression.
    Courses whose text parses, names no real course, or already has any
    stored expression are skipped; LLM failures leave the course un-inferred
    and do not stop the run.
    """
    known = {row["code"] for row in conn.execute("SELECT code FROM courses")}
    rows = conn.execute(
        "SELECT code, prereq_text FROM courses ORDER BY code"
    ).fetchall()

    inferred = 0
    for row in rows:
        code, text = row["code"], row["prereq_text"] or ""
        if not text.strip():
            continue
        expression, _notes = parse_prereq(text)
        if expression:
            continue  # the deterministic parser already read it
        if conn.execute(
            "SELECT 1 FROM prereq_expr WHERE course = ?", (code,)
        ).fetchone():
            continue  # something is already stored; never duplicate or override
        mentioned = [code_in_text for code_in_text in _codes(text) if code_in_text in known]
        if not mentioned:
            continue  # nothing to infer from; the note stands

        try:
            answer = llm.chat_json(
                _SYSTEM,
                f"Course: {code}\nCatalog prerequisite text: {text}",
                max_tokens=512,
            )
        except llm.LLMError:
            continue  # leave the course un-inferred; keep its note
        expression = _validated_expression(answer, known, code)
        if expression is None:
            continue
        conn.execute(
            "INSERT INTO prereq_expr (course, expression_json, kind)"
            " VALUES (?, ?, 'inferred')",
            (code, json.dumps([list(clause) for clause in expression])),
        )
        inferred += 1
    conn.commit()
    return inferred


def edge_kind(conn: sqlite3.Connection, course: str) -> str | None:
    """The kind of the course's most recently stored expression, if any."""
    row = conn.execute(
        "SELECT kind FROM prereq_expr WHERE course = ? ORDER BY id DESC LIMIT 1",
        (course,),
    ).fetchone()
    return row["kind"] if row else None


def edges_for(conn: sqlite3.Connection, course: str) -> tuple[tuple[tuple[str, ...], ...], ...]:
    """Every stored expression for the course, one per row, oldest first."""
    rows = conn.execute(
        "SELECT expression_json FROM prereq_expr WHERE course = ? ORDER BY id",
        (course,),
    ).fetchall()
    return tuple(
        tuple(tuple(clause) for clause in json.loads(row["expression_json"]))
        for row in rows
    )