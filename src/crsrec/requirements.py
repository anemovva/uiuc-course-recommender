"""Evaluate requirement sections against the satisfied set.

Advisory by construction: sections report met / partial / not_met /
advisor, and nothing in this module may claim a whole degree is complete
(spec: "surface gaps, never declare completion"). Prose rules are never
evaluated — they ride along verbatim for a human or advisor.

Kinds come from :mod:`crsrec.ingest.programs`:

- ``specific`` — a list of courses where any one satisfies the section
  (the plan's test pins any-satisfied → met).
- ``minimum_count`` — a pool of eligible courses plus a prose count rule.
  The count lives in prose and prose is never evaluated, so the section is
  met only when the whole pool is covered (conservative), partial when
  some of the pool is covered, not_met when none is.
- ``prose`` — always advisor, verbatim text, no met/missing claims.
- anything else — advisor; guessing is never the fallback.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ingest.programs import Section

_EVALUATED_KINDS = ("specific", "minimum_count")


@dataclass(frozen=True)
class SectionProgress:
    name: str
    kind: str
    state: str  # "met" | "partial" | "not_met" | "advisor"
    met: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    text: str = ""


def evaluate(
    sections: list[Section], satisfied: frozenset[str]
) -> list[SectionProgress]:
    """Evaluate each section against the satisfied course-code set."""
    return [_evaluate_one(section, satisfied) for section in sections]


def _evaluate_one(
    section: Section, satisfied: frozenset[str]
) -> SectionProgress:
    if section.kind not in _EVALUATED_KINDS:
        # prose (and any unknown kind): surface the rule, evaluate nothing
        return SectionProgress(
            name=section.name,
            kind=section.kind,
            state="advisor",
            text=section.text,
        )

    covered = tuple(code for code in section.codes if code in satisfied)
    missing = tuple(code for code in section.codes if code not in satisfied)

    if section.kind == "specific":
        state = "met" if covered else "not_met"
    else:  # minimum_count: met only when the whole pool is covered
        if not covered:
            state = "not_met"
        elif missing:
            state = "partial"
        else:
            state = "met"

    return SectionProgress(
        name=section.name,
        kind=section.kind,
        state=state,
        met=covered,
        missing=missing,
        text=section.text,
    )