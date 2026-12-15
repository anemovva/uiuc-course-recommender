"""Graduation projection and the deterministic semester planner.

Two projections, never one:

- ``arithmetic_projection`` divides remaining hours by the per-semester
  midpoint of the student's credit band and steps enabled terms forward.
  It ignores prerequisites and offerings entirely, so it is a best case.
- ``graph_constrained_projection`` runs the same forward fill the planner
  uses (prereq ordering, offering seasons, winter cap) with a lexical score,
  so it reports when the work can actually be placed. When the two disagree
  the graph-constrained term is the reportable one; the arithmetic term is
  carried as best case.

The planner itself (``plan_semesters``) is deterministic: no LLM in this
loop. Scores blend interest similarity (fastembed cosine), the ``unblocks``
count from the prereq graph, offering rarity, requirement-bearing bonus and
an upper-division pace bonus so the 40-hour upper-division minimum paces the
plan instead of backloading it.

A student-supplied graduation date is stored by ``set_override`` and flagged
``is_override``; it is never fed back into either projection.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass

from .. import index
from ..graph import load_edges, unblocks
from ..profile import Profile, earned_hours, satisfied_codes
from .recommend import Pick

# Term order within a year: fall < spring < summer < winter.
SEASONS = ("fall", "spring", "summer", "winter")

# The catalog's observed floor when no program is selected. The projection is
# labelled as assuming it (UI surfaces the note); it is not a program fact.
ASSUMED_HOURS_FLOOR = 120

# The shipped schema does not persist a per-program upper-division minimum
# (ledger ruling, Task 9), so the planner paces against the observed floor.
UPPER_DIV_MIN_HOURS = 40

_UPPER_DIVISION_LEVEL = 3


def _academic_year(term: str) -> tuple[int, int]:
    """(academic year, season position) for a term string.

    Academic year Y runs fall(Y) → spring(Y+1) → summer(Y+1) → winter(Y+1),
    so a spring/summer/winter term of calendar year C belongs to year C-1.
    That keeps the sequence monotonic: 2026 fall < 2027 spring < 2028 winter
    < 2028 fall.
    """
    year, season = term.split()
    year_int = int(year)
    pos = SEASONS.index(season)
    if season == "fall":
        return year_int, pos
    return year_int - 1, pos


def term_index(term: str) -> int:
    """Monotonic index for term strings under academic-year ordering."""
    year, pos = _academic_year(term)
    return year * 10 + pos


def step_term(term: str, allow_summer: bool, allow_winter: bool) -> str:
    """Next enabled term; summer/winter are skipped when not opted in.

    fall(Y) → spring(Y+1) → summer(Y+1) → winter(Y+1) → fall(Y+1), skipping
    disabled terms (summer/winter are opt-in, off by default).
    """
    year, season = term.split()
    ay, pos = _academic_year(term)
    if pos == 0:  # fall -> spring of the same academic year
        return f"{ay + 1} spring"
    p = pos
    while p < 3:
        p += 1
        if p == 2 and not allow_summer:
            continue
        if p == 3 and not allow_winter:
            continue
        return f"{ay + 1} {SEASONS[p]}"
    # summer/winter done (or disabled): next academic year's fall
    return f"{ay + 1} fall"


def required_hours(profile: Profile, conn: sqlite3.Connection) -> int:
    """The selected program's total hours, or the assumed 120 floor."""
    if profile.program:
        row = conn.execute(
            "SELECT total_hours FROM programs WHERE code = ?", (profile.program,)
        ).fetchone()
        if row is not None and row["total_hours"]:
            return int(row["total_hours"])
    return ASSUMED_HOURS_FLOOR


def _midpoint(profile: Profile) -> float:
    """Per-semester load: the midpoint of the student's credit band."""
    return (profile.credits_min + profile.credits_max) / 2


def _semesters_remaining(profile: Profile, conn: sqlite3.Connection,
                         min_hours: int) -> int:
    remaining = min_hours - earned_hours(profile, conn)
    if remaining <= 0:
        # Never declare the degree complete; one semester past the start.
        return 2
    return max(1, math.ceil(remaining / _midpoint(profile)))


def _advance(term: str, steps: int, profile: Profile) -> str:
    for _ in range(steps):
        term = step_term(term, profile.allow_summer, profile.allow_winter)
    return term


def arithmetic_projection(
    profile: Profile, conn: sqlite3.Connection, min_hours: int
) -> str:
    """Best-case graduation term from coursework alone."""
    return _advance(
        profile.target_term, _semesters_remaining(profile, conn, min_hours) - 1,
        profile,
    )


@dataclass
class _TermPlan:
    term: str
    codes: list


def _prereqs_ready(code, edges, completed, placed, term_idx) -> bool:
    """AND-of-ORs; a placed prereq must sit in a strictly earlier term."""
    for clause in edges.get(code, ()):
        if not any(
            pre in completed or placed.get(pre, 10**9) < term_idx
            for pre in clause
        ):
            return False
    return True


def _cosine(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (norm_a * norm_b)


def _fill(
    profile: Profile,
    conn: sqlite3.Connection,
    scored: bool,
    until_idx: int,
    remaining: int,
    vectors: dict | None = None,
) -> list[_TermPlan]:
    """Deterministic forward fill; the shared engine of both projections."""
    edges = load_edges(conn, "required")
    completed = satisfied_codes(profile)
    courses = {row["code"]: row for row in conn.execute("SELECT * FROM courses")}
    seasons: dict[str, set] = {}
    offering_counts: dict[str, int] = {}
    for row in conn.execute("SELECT course, term FROM offerings"):
        seasons.setdefault(row["course"], set()).add(row["term"])
        offering_counts[row["course"]] = offering_counts.get(row["course"], 0) + 1

    req_codes: set[str] = set()
    if profile.program:
        for row in conn.execute(
            "SELECT codes_json FROM requirements WHERE program = ?",
            (profile.program,),
        ):
            req_codes.update(json.loads(row["codes_json"] or "[]"))

    interest_vec = None
    if scored and profile.interests.strip():
        interest_vec = index.embed([profile.interests])[0]
    cos_cache: dict[str, float] = {}
    if scored and interest_vec is not None and vectors:
        # the collection already holds every course vector; cosine against
        # the fixed interest vector is a pure Python dot product, pay once
        cos_cache.update(
            {code: _cosine(vector, interest_vec) for code, vector in vectors.items()}
        )
    # unblocks() walks every edge, so the static score part is computed once
    # per fill instead of once per candidate per pick
    static_score = {
        code: 0.06 * min(unblocks(code, edges), 5)
        + 0.3 / (2 + offering_counts.get(code, 0))
        + (0.25 if code in req_codes else 0.0)
        for code in courses
    }

    placed: dict[str, int] = {}
    results: list[_TermPlan] = []
    planned = 0
    upper_total = 0
    term = profile.target_term
    term_idx = term_index(term)

    while term_idx <= until_idx:
        season = term.split()[1]
        capacity = _midpoint(profile)
        picks: list[str] = []
        while capacity > 0 and not (season == "winter" and picks):
            eligible = [
                code
                for code in courses
                if code not in placed
                and code not in completed
                # zero-credit seminars never shrink capacity or add hours;
                # picking them stalls the fill loop
                and (courses[code]["credits_min"] or 0) > 0
                and _prereqs_ready(code, edges, completed, placed, term_idx)
            ]
            if not eligible:
                break
            if scored and interest_vec is not None:
                missing = [c for c in eligible if c not in cos_cache]
                if missing:
                    vectors = index.embed(
                        [index.course_text(courses[c]) for c in missing]
                    )
                    # cosine against the fixed interest vector is a pure
                    # Python 384-dim dot product; pay it once per course
                    cos_cache.update(
                        zip(missing, (_cosine(v, interest_vec) for v in vectors))
                    )
            best = min(
                eligible,
                key=lambda code: (
                    -_score(
                        code,
                        courses,
                        scored,
                        cos_cache,
                        static_score,
                        upper_total,
                    ),
                    code,
                ),
            )
            picks.append(best)
            placed[best] = term_idx
            credits = courses[best]["credits_min"] or 0
            capacity -= credits
            planned += credits
            if (courses[best]["level"] or 0) >= _UPPER_DIVISION_LEVEL:
                upper_total += credits
        if picks:
            results.append(_TermPlan(term, picks))
        if planned >= remaining:
            break
        term = step_term(term, profile.allow_summer, profile.allow_winter)
        term_idx = term_index(term)
    return results


def _score(
    code,
    courses,
    scored,
    cos_cache,
    static_score,
    upper_total,
) -> float:
    score = 0.0
    if scored:
        score += cos_cache.get(code, 0.0)
    score += static_score.get(code, 0.0)
    if (
        (courses[code]["level"] or 0) >= _UPPER_DIVISION_LEVEL
        and upper_total < UPPER_DIV_MIN_HOURS
    ):
        score += 0.4
    return score


def graph_constrained_projection(
    profile: Profile, conn: sqlite3.Connection, min_hours: int
) -> str:
    """Graduation term when prereqs and offerings constrain the fill."""
    remaining = max(0, min_hours - earned_hours(profile, conn))
    start_idx = term_index(profile.target_term)
    results = _fill(
        profile, conn, scored=False,
        until_idx=start_idx + 80, remaining=remaining,
    )
    if not results:
        return profile.target_term
    return results[-1].term


@dataclass
class PlannedSemester:
    term: str
    picks: tuple
    total_credits_min: int
    upper_div_hours: int


def plan_semesters(
    profile: Profile, conn: sqlite3.Connection, qdrant, until: str
) -> list[PlannedSemester]:
    """Fill semesters from the target term to ``until``, deterministically."""
    min_hours = required_hours(profile, conn)
    remaining = max(0, min_hours - earned_hours(profile, conn))
    results = _fill(
        profile, conn, scored=True,
        until_idx=term_index(until), remaining=remaining,
        vectors=index.course_vectors(qdrant) if qdrant is not None else None,
    )

    notes_map: dict[str, list] = {}
    for row in conn.execute("SELECT course, note FROM prereq_notes"):
        notes_map.setdefault(row["course"], []).append(row["note"])
    program_sections: list[tuple[str, tuple]] = []
    if profile.program:
        for row in conn.execute(
            "SELECT name, codes_json FROM requirements WHERE program = ?",
            (profile.program,),
        ):
            program_sections.append(
                (row["name"] or "", tuple(json.loads(row["codes_json"] or "[]")))
            )

    semesters: list[PlannedSemester] = []
    for term_plan in results:
        picks = []
        total_min = 0
        upper = 0
        for code in term_plan.codes:
            row = conn.execute(
                "SELECT * FROM courses WHERE code = ?", (code,)
            ).fetchone()
            pattern = "; ".join(
                f"{o_term} {year}"
                for year, o_term in conn.execute(
                    "SELECT year, term FROM offerings WHERE course = ?"
                    " ORDER BY year DESC, id DESC LIMIT 6",
                    (code,),
                )
            )
            section = ""
            for name, codes in program_sections:
                if code in codes:
                    section = name
                    break
            picks.append(
                Pick(
                    code=code,
                    title=row["title"],
                    credits_min=row["credits_min"],
                    credits_max=row["credits_max"],
                    reason="deterministic planner fill",
                    prereq_notes=tuple(notes_map.get(code, ())),
                    requirement_section=section,
                    offering_pattern=pattern,
                    later=False,
                )
            )
            total_min += row["credits_min"] or 0
            if (row["level"] or 0) >= _UPPER_DIVISION_LEVEL:
                upper += row["credits_min"] or 0
        semesters.append(
            PlannedSemester(
                term=term_plan.term,
                picks=tuple(picks),
                total_credits_min=total_min,
                upper_div_hours=upper,
            )
        )
    return semesters


# A student-supplied graduation date is an override, never a computation
# input: it is stored with a flag so the UI can label it as such.
_OVERRIDE_DDL = """
CREATE TABLE IF NOT EXISTS graduation_override (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    term        TEXT NOT NULL,
    is_override INTEGER NOT NULL DEFAULT 1
)
"""


@dataclass(frozen=True)
class OverrideInfo:
    term: str
    is_override: bool


def set_override(conn: sqlite3.Connection, term: str) -> None:
    conn.execute(_OVERRIDE_DDL)
    conn.execute(
        "INSERT OR REPLACE INTO graduation_override (id, term, is_override)"
        " VALUES (1, ?, 1)",
        (term,),
    )
    conn.commit()


def load_override(conn: sqlite3.Connection) -> OverrideInfo | None:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
        " AND name='graduation_override'"
    ).fetchone()
    if row is None:
        return None
    stored = conn.execute(
        "SELECT term, is_override FROM graduation_override WHERE id = 1"
    ).fetchone()
    if stored is None:
        return None
    return OverrideInfo(term=stored["term"], is_override=bool(stored["is_override"]))