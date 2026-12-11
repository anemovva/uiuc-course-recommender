"""One-command orchestration over the catalog, schedule, and program parsers.

Fetches are serial with one second of spacing (the spec's politeness rule),
and every subject or program is stored in a single DELETE-then-INSERT
transaction, so re-running ingest resumes instead of duplicating. Anything
that could not be fetched lands in the report's ``failed`` list: a silent
skip would let a student plan against a catalog that was never read.
"""

from __future__ import annotations

import html as html_lib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .. import config, fetch
from .catalog import RawCourse, parse_subject_page
from .offerings import parse_term_page, record_offerings
from .prereqs import corequisite_codes, parse_prereq
from .programs import parse_program_page

_SLUG_RE = re.compile(r"[a-z0-9-]+")
_INDEX_SEGMENT = "courses-of-instruction"
_HREF_RE = re.compile(r'href="([^"]*)"')
_H2_RE = re.compile(r"<h2[^>]*>(?P<body>.*?)</h2>", re.DOTALL | re.IGNORECASE)
_PROGRAM_LINK_RE = re.compile(
    r'href="[^"]*?/undergraduate/(?P<school>[a-z0-9_-]+)/(?P<slug>[a-z0-9-]+)/'
)
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


@dataclass
class IngestReport:
    """Outcome of one ingest pass.

    ``failed`` names the items that could not be fetched. It is empty only
    when every item succeeded — never empty by accident.
    """

    done: int = 0
    failed: list[str] = field(default_factory=list)


def _clean(text: str) -> str:
    """Strip tags, decode entities, and collapse whitespace."""
    return _SPACE_RE.sub(" ", html_lib.unescape(_TAG_RE.sub("", text))).strip()


def discover_subjects(*, html: str | None = None) -> list[str]:
    """Subject slugs linked from the courses-of-instruction index page.

    Only links whose path contains a ``courses-of-instruction`` directory
    segment followed by a plain slug qualify. That excludes the index page's
    own links and ``courses-of-instruction.pdf``; a naive "take every link"
    count would include both. Slugs are read from the page, never guessed —
    guessed slugs 404.
    """
    if html is None:
        html = fetch.fetch(config.CATALOG_INDEX_URL)
    subjects: list[str] = []
    seen: set[str] = set()
    for match in _HREF_RE.finditer(html):
        segments = [part for part in urlparse(match.group(1)).path.split("/") if part]
        for i, segment in enumerate(segments[:-1]):
            if segment != _INDEX_SEGMENT:
                continue
            slug = segments[i + 1]
            if _SLUG_RE.fullmatch(slug) and slug not in seen:
                seen.add(slug)
                subjects.append(slug)
    return subjects


def discover_programs(*, html: str | None = None) -> list[tuple[str, str, str]]:
    """``(school, url_school, slug)`` triples from the undergraduate index.

    The school is the nearest preceding ``<h2>``; links before any heading
    (navigation chrome) are skipped. ``url_school`` is the school path
    segment needed to rebuild the program page URL — it differs from the
    heading text and may contain underscores (``eng_aces``).
    """
    if html is None:
        html = fetch.fetch(config.PROGRAM_INDEX_URL)
    events: list[tuple[int, str, tuple[str, str]]] = [
        (match.start(), "h2", (_clean(match.group("body")), ""))
        for match in _H2_RE.finditer(html)
    ]
    events += [
        (match.start(), "link", (match.group("school"), match.group("slug")))
        for match in _PROGRAM_LINK_RE.finditer(html)
    ]
    programs: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    school = ""
    for _, kind, value in sorted(events, key=lambda item: item[0]):
        if kind == "h2":
            school = value[0]
        elif school:
            url_school, slug = value
            if (url_school, slug) not in seen:
                seen.add((url_school, slug))
                programs.append((school, url_school, slug))
    return programs


def ingest_catalog(
    conn: sqlite3.Connection,
    subjects: list[str] | None = None,
    delay: float = 1.0,
) -> IngestReport:
    """Fetch and store one catalog page per subject.

    ``subjects`` defaults to live discovery. Each subject is stored in one
    transaction (delete its old rows, insert the freshly parsed ones), so a
    re-run resumes cleanly on top of the on-disk HTML cache. A subject is
    skipped only after the fetch layer's retries are exhausted, and it is
    then recorded in ``failed``.
    """
    if subjects is None:
        subjects = discover_subjects()
    report = IngestReport()
    for position, subject in enumerate(subjects):
        if position:
            time.sleep(delay)
        url = f"{config.CATALOG_INDEX_URL.rstrip('/')}/{subject}/"
        try:
            page = fetch.fetch(url)
        except fetch.FetchError:
            report.failed.append(subject)
            continue
        courses = parse_subject_page(page, subject=subject.upper())
        _store_subject(conn, subject.upper(), courses)
        report.done += 1
    return report


def _store_subject(conn: sqlite3.Connection, subject: str, courses: list[RawCourse]) -> None:
    """DELETE-then-INSERT one subject's courses and prereq rows atomically."""
    old_codes = [
        row["code"]
        for row in conn.execute("SELECT code FROM courses WHERE subject = ?", (subject,))
    ]
    if old_codes:
        placeholders = ",".join("?" * len(old_codes))
        for table in ("prereq_expr", "prereq_edges", "prereq_notes"):
            conn.execute(
                f"DELETE FROM {table} WHERE course IN ({placeholders})", old_codes
            )
    conn.execute("DELETE FROM courses WHERE subject = ?", (subject,))
    for course in courses:
        conn.execute(
            "INSERT INTO courses (code, subject, number, title, credits_min,"
            " credits_max, level, description, gen_ed, prereq_text)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                course.code,
                course.subject,
                course.number,
                course.title,
                course.credits_min,
                course.credits_max,
                course.level,
                course.description,
                json.dumps(list(course.gen_ed)),
                course.prereq_text,
            ),
        )
        _store_prereqs(conn, course)
    conn.commit()


def _store_prereqs(conn: sqlite3.Connection, course: RawCourse) -> None:
    """Write required and corequisite rows from the same parse.

    The two kinds live side by side in ``prereq_expr``/``prereq_edges`` and
    must never mix: a corequisite can be satisfied in-term, a prerequisite
    cannot. Unparseable clauses become notes, never edges. Multiple
    corequisites are stored as an AND of singletons — the conservative
    reading, since claiming "either one" would silently satisfy students who
    have only taken one of several required coreqs.
    """
    expression, notes = parse_prereq(course.prereq_text)
    if expression:
        _store_expression(conn, course.code, "required", expression)
    corequisites = corequisite_codes(course.prereq_text)
    if corequisites:
        _store_expression(
            conn,
            course.code,
            "corequisite",
            tuple((code,) for code in corequisites),
        )
    for note in notes:
        conn.execute(
            "INSERT INTO prereq_notes (course, note) VALUES (?, ?)",
            (course.code, note),
        )


def _store_expression(
    conn: sqlite3.Connection,
    code: str,
    kind: str,
    expression: tuple[tuple[str, ...], ...],
) -> None:
    conn.execute(
        "INSERT INTO prereq_expr (course, expression_json, kind)"
        " VALUES (?, ?, ?)",
        (code, json.dumps([list(clause) for clause in expression]), kind),
    )
    for clause in expression:
        for depended_on in clause:
            conn.execute(
                "INSERT OR IGNORE INTO prereq_edges (course, depends_on, kind)"
                " VALUES (?, ?, ?)",
                (code, depended_on, kind),
            )


def _stored_term(term: str) -> str:
    """URL form "2025/fall" -> storage form "2025 fall" for ``record_offerings``."""
    year, separator, season = term.partition("/")
    if separator and year.isdigit():
        return f"{year} {season}"
    return term


def ingest_offerings(
    conn: sqlite3.Connection,
    terms: list[str],
    delay: float = 1.0,
) -> IngestReport:
    """Crawl schedule subject pages for every (term, subject) pair.

    Terms arrive in URL form ("2025/fall"); the offerings table stores
    (year, season), so terms are normalized before recording. The crawl
    covers every subject already in the catalog and every requested term —
    a student's summer/winter opt-in must not hide a course's real offering
    pattern.
    """
    subjects = [
        row["subject"]
        for row in conn.execute("SELECT DISTINCT subject FROM courses ORDER BY subject")
    ]
    report = IngestReport()
    first = True
    for term in terms:
        for subject in subjects:
            if not first:
                time.sleep(delay)
            first = False
            url = f"{config.SCHEDULE_BASE_URL}/{term.strip('/')}/{subject}"
            try:
                page = fetch.fetch(url)
            except fetch.FetchError:
                report.failed.append(f"{term}/{subject}")
                continue
            stored = _stored_term(term)
            for course in parse_term_page(page, term):
                record_offerings(conn, course, stored)
            report.done += 1
    return report


def ingest_programs(
    conn: sqlite3.Connection,
    programs: list[tuple[str, str]],
    delay: float = 1.0,
) -> IngestReport:
    """Fetch each degree-program page and store its requirement sections.

    ``(school, url_school, slug)`` triples come from :func:`discover_programs`;
    the program page lives one level under the school path segment.
    Sections are DELETE-then-INSERTed per program inside one transaction.
    Prose sections are stored verbatim and are never evaluated downstream.
    """
    report = IngestReport()
    for position, (school, url_school, slug) in enumerate(programs):
        if position:
            time.sleep(delay)
        url = f"{config.PROGRAM_INDEX_URL.rstrip('/')}/{url_school}/{slug}/"
        try:
            page = fetch.fetch(url)
        except fetch.FetchError:
            report.failed.append(slug)
            continue
        meta = parse_program_page(page)
        conn.execute("DELETE FROM requirements WHERE program = ?", (slug,))
        conn.execute("DELETE FROM programs WHERE code = ?", (slug,))
        conn.execute(
            "INSERT INTO programs (code, name, school, total_hours)"
            " VALUES (?, ?, ?, ?)",
            (slug, None, school, meta.min_hours),
        )
        for section in meta.sections:
            conn.execute(
                "INSERT INTO requirements (program, name, kind, hours,"
                " codes_json, comment) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    slug,
                    section.name,
                    section.kind,
                    section.hours,
                    json.dumps(list(section.codes)),
                    section.text,
                ),
            )
        conn.commit()
        report.done += 1
    return report