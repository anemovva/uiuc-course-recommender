"""Turn prerequisite prose into an AND-of-ORs expression.

The catalog writes prerequisites as free text. Two failure modes matter here
and both are handled conservatively:

* A clause the parser cannot turn into course codes ("consent of instructor",
  "restricted to X majors") becomes a **note**, never a silent satisfaction.
  Silently dropping it would tell a student they are eligible for a course
  they are not.
* A corequisite is satisfiable in the same term; a prerequisite is not. The
  two are kept apart so the planner never blocks a term on a corequisite.
"""

from __future__ import annotations

import re

# AND-of-ORs: outer tuple is AND, each inner tuple is OR.
AndOfOrs = tuple[tuple[str, ...], ...]

_CODE_RE = re.compile(r"\b([A-Z]{2,5})\s*(\d{3})\b")
_PREREQ_RE = re.compile(r"\bPrerequisites?\s*:", re.IGNORECASE)
_COREQ_RE = re.compile(r"\bCorequisites?\s*:", re.IGNORECASE)

# Phrases that make a clause unsatisfiable by coursework alone. A clause
# containing one is always a note, even when it also names course codes.
_NOTE_PHRASES = ("consent of", "restricted to", "admission to")


def _codes(text: str) -> tuple[str, ...]:
    """Extract normalised "SUBJ NUM" codes, preserving catalog order."""
    seen: list[str] = []
    for subject, number in _CODE_RE.findall(text):
        code = f"{subject} {number}"
        if code not in seen:
            seen.append(code)
    return tuple(seen)


def _has_note_phrase(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in _NOTE_PHRASES)


def _isolate(text: str, pattern: re.Pattern[str], stop: re.Pattern[str] | None) -> str:
    """Return the text of the sentence starting at ``pattern``.

    Cuts at the next ``stop`` match (or end of string) so a Prerequisite
    sentence does not swallow a following Corequisite sentence.
    """
    start = pattern.search(text)
    if not start:
        return ""
    body = text[start.end() :]
    if stop is not None:
        stop_match = stop.search(body)
        if stop_match:
            body = body[: stop_match.start()]
    return body.strip()


def parse_prereq(text: str) -> tuple[AndOfOrs, list[str]]:
    """Parse prerequisite prose into ``(expression, notes)``.

    Semicolons separate AND clauses. Within a clause, codes joined by commas
    or "or" form one OR disjunction. Clauses that name no course, or that
    carry an unsatisfiable-by-coursework phrase, become notes.
    """
    if not text or not text.strip():
        return ((), [])

    body = _isolate(text, _PREREQ_RE, _COREQ_RE)
    if not body:
        return ((), [])

    expression: list[tuple[str, ...]] = []
    notes: list[str] = []

    for clause in body.split(";"):
        clause = clause.strip().rstrip(".").strip()
        if not clause:
            continue
        if _has_note_phrase(clause):
            notes.append(clause)
            continue
        codes = _codes(clause)
        if codes:
            expression.append(codes)
        else:
            notes.append(clause)

    return (tuple(expression), notes)


def corequisite_codes(text: str) -> tuple[str, ...]:
    """Return codes named under a ``Corequisite:`` sentence.

    Reads only that sentence, so corequisites are never mistaken for
    prerequisites.
    """
    if not text or not _COREQ_RE.search(text):
        return ()
    return _codes(_isolate(text, _COREQ_RE, None))