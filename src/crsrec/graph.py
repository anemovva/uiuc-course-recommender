"""Prerequisite graph evaluation.

An expression is an AND-of-ORs: the outer tuple must have every clause
satisfied, and each clause is satisfied by any one of its codes.
"""

from __future__ import annotations

import json
import sqlite3

from .ingest.prereqs import AndOfOrs


def satisfies(expr: AndOfOrs, taken: frozenset[str]) -> bool:
    """True when every AND clause has at least one code in ``taken``.

    The empty expression is satisfied: a course with no stated prerequisite
    is open to everyone.
    """
    return all(any(code in taken for code in clause) for clause in expr)


def satisfied(
    expr: AndOfOrs,
    taken: frozenset[str],
    coreq_codes: frozenset[str],
) -> bool:
    """Like :func:`satisfies`, but same-semester corequisites count as met.

    A corequisite is taken alongside the course, so it cannot gate enrollment
    the way a prerequisite does.
    """
    available = taken | coreq_codes
    return satisfies(expr, available)


def unblocks(course: str, edges: dict[str, AndOfOrs]) -> int:
    """Count how many courses list ``course`` as one of their alternatives.

    Used to rank which already-taken course opens the most doors next.
    """
    count = 0
    for alternatives in edges.values():
        if any(course in clause for clause in alternatives):
            count += 1
    return count


def load_edges(conn: sqlite3.Connection, kind: str = "required") -> dict[str, AndOfOrs]:
    """Read stored prerequisite expressions of one ``kind``.

    ``kind`` selects the row set: ``'required'`` prerequisites and
    ``'corequisite'`` corequisites are stored side by side in ``prereq_expr``
    and must not be mixed.
    """
    edges: dict[str, AndOfOrs] = {}
    rows = conn.execute(
        "SELECT course, expression_json FROM prereq_expr WHERE kind = ?", (kind,)
    )
    for row in rows:
        raw = json.loads(row["expression_json"])
        edges[row["course"]] = tuple(tuple(clause) for clause in raw)
    return edges