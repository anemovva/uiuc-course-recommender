"""The LangGraph recommendation pipeline.

Nodes: ``load_profile`` → ``retrieve`` → ``filter`` → ``rank`` → ``budget``
→ (``explain`` | back to ``retrieve``).

- ``filter`` drops taken courses and courses whose prerequisite expressions
  are unsatisfied, keeping unparseable-prereq notes for display; courses not
  offered in the target term are kept and flagged ``later`` rather than
  dropped (the spec surfaces them instead of hiding them).
- ``rank`` asks the LLM for a strict-JSON selection with one-sentence
  reasons, bounded by ``max_tokens``, with GenEd tags as a soft signal.
- ``budget`` sums ``credits_min``; under target and under the iteration cap
  it loops back to ``retrieve`` with a doubled limit; over the max it drops
  the lowest-ranked picks.
- ``explain`` attaches offering patterns and requirement sections.

``retrieve_candidates`` and ``rank_candidates`` are the seams tests stub, so
the graph itself runs without a model or an index.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .. import llm
from ..graph import load_edges, satisfies
from ..index import build_query, hybrid_search
from ..profile import Profile, satisfied_codes

# The plan caps the retrieve/budget loop at three retrievals in total.
MAX_ITERATIONS = 3
RETRIEVE_LIMIT = 30

_RANK_TOKENS_BASE = 256
_RANK_TOKENS_PER_CANDIDATE = 48
_RANK_TOKENS_CAP = 1024


@dataclass(frozen=True)
class Pick:
    code: str
    title: str
    credits_min: int | None
    credits_max: int | None
    reason: str
    prereq_notes: tuple[str, ...]
    requirement_section: str
    offering_pattern: str
    later: bool


@dataclass(frozen=True)
class Recommendation:
    picks: tuple[Pick, ...]
    total_credits_min: int
    total_credits_max: int
    notes: tuple[str, ...]


class State(TypedDict, total=False):
    profile: Profile
    conn: Any
    qdrant: Any
    satisfied: frozenset[str]
    edges: dict
    notes_map: dict
    offered: frozenset[str]
    candidates: list
    ranked: list
    iteration: int
    limit: int
    notes: list
    route: str
    picks: list


def _split_term(target_term: str) -> tuple[str, str]:
    parts = target_term.split()
    if len(parts) < 2:
        return "", ""
    return parts[0], parts[1]


def load_profile_node(state: State) -> dict:
    profile: Profile = state["profile"]
    conn = state["conn"]
    year, term = _split_term(profile.target_term)
    offered = frozenset(
        row["course"]
        for row in conn.execute(
            "SELECT DISTINCT course FROM offerings WHERE year = ? AND term = ?",
            (year, term),
        )
    )
    notes_map: dict[str, list[str]] = {}
    for row in conn.execute("SELECT course, note FROM prereq_notes"):
        notes_map.setdefault(row["course"], []).append(row["note"])
    return {
        "satisfied": satisfied_codes(profile),
        "edges": load_edges(conn, "required"),
        "notes_map": {code: tuple(notes) for code, notes in notes_map.items()},
        "offered": offered,
        "candidates": [],
        "ranked": [],
        "iteration": 1,
        "limit": RETRIEVE_LIMIT,
        "notes": [],
        "picks": [],
    }


def retrieve_candidates(
    profile: Profile,
    conn: sqlite3.Connection,
    qdrant,
    limit: int,
    satisfied: frozenset[str],
) -> list[dict]:
    """Hybrid retrieval seam; returns candidate dicts carrying GenEd tags."""
    _lexical, vector = build_query(profile, conn, qdrant)
    hits = hybrid_search(
        qdrant, conn, profile.interests, satisfied, limit, vector=vector
    )
    candidates = []
    for hit in hits:
        row = conn.execute(
            "SELECT gen_ed FROM courses WHERE code = ?", (hit.code,)
        ).fetchone()
        candidates.append(
            {
                "code": hit.code,
                "title": hit.title,
                "description": hit.description,
                "credits_min": hit.credits_min,
                "credits_max": hit.credits_max,
                "gen_ed": row["gen_ed"] if row else "[]",
            }
        )
    return candidates


def retrieve_node(state: State) -> dict:
    candidates = retrieve_candidates(
        state["profile"],
        state["conn"],
        state["qdrant"],
        state["limit"],
        state["satisfied"],
    )
    return {"candidates": candidates}


def filter_node(state: State) -> dict:
    satisfied = state["satisfied"]
    kept = []
    for candidate in state["candidates"]:
        code = candidate["code"]
        if code in satisfied:
            continue
        expression = state["edges"].get(code, ())
        if expression and not satisfies(expression, satisfied):
            continue
        enriched = dict(candidate)
        enriched["later"] = code not in state["offered"]
        enriched["prereq_notes"] = state["notes_map"].get(code, ())
        kept.append(enriched)
    return {"candidates": kept}


def rank_candidates(candidates: list[dict]) -> list[tuple[str, str]]:
    """LLM ranking seam: strict JSON picks, GenEd as a soft signal."""
    if not candidates:
        return []
    allowed = {candidate["code"] for candidate in candidates}
    payload = [
        {
            "code": candidate["code"],
            "title": candidate["title"],
            "credits": candidate["credits_min"],
            "gen_ed": candidate["gen_ed"],
            "description": candidate["description"][:160],
        }
        for candidate in candidates
    ]
    system = (
        "You are a course-registration advisor. From the candidate list, pick "
        "the courses the student should take next term, best first. Give each "
        "pick a one-sentence reason. GenEd tags are a soft signal only. Reply "
        'with ONLY JSON: {"picks": [{"code": "CS 123", "reason": "..."}]}.'
    )
    user = "Candidates:\n" + json.dumps(payload)
    max_tokens = min(
        _RANK_TOKENS_CAP,
        _RANK_TOKENS_BASE + _RANK_TOKENS_PER_CANDIDATE * len(candidates),
    )

    def validate(data: dict) -> None:
        codes = [pick["code"] for pick in data["picks"]]
        if len(set(codes)) != len(codes):
            raise ValueError("duplicate course codes")
        if not set(codes) <= allowed:
            raise ValueError("invented course code")

    try:
        answer = llm.chat_json(
            system, user, max_tokens=max_tokens, validate=validate
        )
    except llm.LLMError:
        # No model, no ranking: fall back to retrieval order rather than fail.
        return [(candidate["code"], "") for candidate in candidates]
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()
    for pick in answer["picks"]:
        code = pick["code"]
        if code not in allowed or code in seen:
            continue
        seen.add(code)
        ordered.append((code, str(pick.get("reason", ""))))
    return ordered


def rank_node(state: State) -> dict:
    return {"ranked": rank_candidates(state["candidates"])}


def _ranked_total(ranked: list, meta: dict) -> int:
    return sum((meta[code]["credits_min"] or 0) for code, _reason in ranked)


def budget_node(state: State) -> dict:
    profile: Profile = state["profile"]
    meta = {candidate["code"]: candidate for candidate in state["candidates"]}
    ranked = list(state["ranked"])
    total = _ranked_total(ranked, meta)

    if total < profile.credits_min:
        if state["iteration"] < MAX_ITERATIONS:
            return {
                "iteration": state["iteration"] + 1,
                "limit": state["limit"] * 2,
                "candidates": [],
                "ranked": [],
                "route": "retrieve",
            }
        note = (
            f"could not reach the {profile.credits_min}-credit target: "
            f"{total} eligible credits after {state['iteration']} retrieval(s)."
        )
        return {"route": "explain", "notes": list(state["notes"]) + [note]}

    if total > profile.credits_max:
        while ranked and _ranked_total(ranked, meta) > profile.credits_max:
            ranked.pop()  # lowest-ranked last in rank order
        return {"route": "explain", "ranked": ranked}

    return {"route": "explain"}


def _route(state: State) -> str:
    return state["route"]


def explain_node(state: State) -> dict:
    profile: Profile = state["profile"]
    conn = state["conn"]
    meta = {candidate["code"]: candidate for candidate in state["candidates"]}

    program_sections: list[tuple[str, tuple[str, ...]]] = []
    if profile.program:
        for row in conn.execute(
            "SELECT name, codes_json FROM requirements WHERE program = ?",
            (profile.program,),
        ):
            program_sections.append((row["name"] or "", tuple(json.loads(row["codes_json"] or "[]"))))

    picks = []
    for code, reason in state["ranked"]:
        candidate = meta[code]
        pattern = "; ".join(
            f"{term} {year}"
            for year, term in conn.execute(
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
                title=candidate["title"],
                credits_min=candidate["credits_min"],
                credits_max=candidate["credits_max"],
                reason=reason,
                prereq_notes=tuple(candidate.get("prereq_notes", ())),
                requirement_section=section,
                offering_pattern=pattern,
                later=bool(candidate.get("later", False)),
            )
        )
    return {"picks": picks}


def _build_graph():
    graph = StateGraph(State)
    graph.add_node("load_profile", load_profile_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("filter", filter_node)
    graph.add_node("rank", rank_node)
    graph.add_node("budget", budget_node)
    graph.add_node("explain", explain_node)
    graph.add_edge(START, "load_profile")
    graph.add_edge("load_profile", "retrieve")
    graph.add_edge("retrieve", "filter")
    graph.add_edge("filter", "rank")
    graph.add_edge("rank", "budget")
    graph.add_conditional_edges(
        "budget", _route, {"retrieve": "retrieve", "explain": "explain"}
    )
    graph.add_edge("explain", END)
    return graph.compile()


_GRAPH = _build_graph()


def recommend(profile: Profile, conn: sqlite3.Connection, qdrant) -> Recommendation:
    """Run the pipeline and return the next-term recommendation."""
    result = _GRAPH.invoke(
        {"profile": profile, "conn": conn, "qdrant": qdrant}
    )
    picks = tuple(result.get("picks", ()))
    return Recommendation(
        picks=picks,
        total_credits_min=sum(pick.credits_min or 0 for pick in picks),
        total_credits_max=sum(pick.credits_max or 0 for pick in picks),
        notes=tuple(result.get("notes", ())),
    )