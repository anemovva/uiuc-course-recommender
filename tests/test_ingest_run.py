import json
from pathlib import Path

import crsrec.db
import crsrec.fetch
from crsrec.graph import load_edges
from crsrec.ingest.offerings import term_frequency
from crsrec.ingest.run import (
    discover_programs,
    discover_subjects,
    ingest_catalog,
    ingest_offerings,
    ingest_programs,
)

CATALOG_CS = Path("tests/fixtures/catalog_cs.html").read_text()
PROGRAM = Path("tests/fixtures/program_cs_bs.html").read_text()
SUBJECT_INDEX = Path("tests/fixtures/subject_index.html").read_text()
SCHEDULE = Path("tests/fixtures/schedule_cs_fall2025.html").read_text()

# One courseblock with both a prerequisite and a corequisite sentence, using
# the catalog's verified title markup (schedlink + en-space field separators).
COREQ_HTML = """
<div class="courseblock">
<p class="courseblocktitle"><strong><a class="schedlink" href="https://courses.illinois.edu/schedule/terms/CS/90" target="_blank">CS&#160;90&#8194; Special Topics &#8194; credit: 3 Hours.</a></strong></p>
<p class="courseblockdesc">An experimental seminar.<br />Prerequisite: CS 124.<br />Corequisite: CS 233.</p>
</div>
"""


def count_courses(conn) -> int:
    return conn.execute("SELECT COUNT(*) AS n FROM courses").fetchone()["n"]


def test_discovery_reads_subjects_from_the_index():
    subjects = discover_subjects(html=SUBJECT_INDEX)
    assert len(subjects) == 195
    assert "cs" in subjects and "ece" in subjects


def test_permanently_failing_subject_reported(monkeypatch, tmp_path):
    # the catalog 404s under load; a subject that never resolves must surface
    def fake(url, **kwargs):
        if "ece" in url:
            raise crsrec.fetch.FetchError(url)
        return "<html></html>"

    monkeypatch.setattr(crsrec.fetch, "fetch", fake)
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    report = ingest_catalog(conn, subjects=["cs", "ece"], delay=0)
    assert report.done == 1
    assert report.failed == ["ece"]


def test_ingest_is_resumable(monkeypatch, tmp_path):
    # re-running must not duplicate rows; the parsers change far more often
    # than the catalog does
    monkeypatch.setattr(crsrec.fetch, "fetch", lambda url, **k: CATALOG_CS)
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    ingest_catalog(conn, subjects=["cs"], delay=0)
    ingest_catalog(conn, subjects=["cs"], delay=0)
    assert count_courses(conn) == 161


def test_unparseable_prereq_surfaces_as_notes(monkeypatch, tmp_path):
    # Review Focus 2: "consent of the instructor" must never become an edge
    monkeypatch.setattr(crsrec.fetch, "fetch", lambda url, **k: CATALOG_CS)
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    ingest_catalog(conn, subjects=["cs"], delay=0)
    notes = conn.execute("SELECT COUNT(*) AS n FROM prereq_notes").fetchone()["n"]
    assert notes > 0


def test_offerings_recorded_for_every_crawled_term(monkeypatch, tmp_path):
    # a student's summer/winter opt-out must not hide a course's real pattern
    def fake(url, **kwargs):
        return SCHEDULE if "schedule" in url else CATALOG_CS

    monkeypatch.setattr(crsrec.fetch, "fetch", fake)
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    ingest_catalog(conn, subjects=["cs"], delay=0)
    ingest_offerings(conn, ["2025/fall", "2026/winter"], delay=0)
    freq = term_frequency(conn, "CS 173")
    assert freq.get("fall", 0) >= 1
    assert freq.get("winter", 0) >= 1


def test_discover_programs_pairs_school_with_slug():
    # live markup nests programs one level under the school slug, and the
    # school slug may contain underscores; school hubs and the pdf must not
    # be mistaken for program pages
    html = """
      <h2>Grainger College of Engineering</h2>
      <ul><li><a href="/undergraduate/engineering/computer-science-bs/">Computer Science</a></li>
      <li><a href="/undergraduate/eng_aces/agricultural-biological-engineering-bs/">Ag</a></li>
      <li><a href="/undergraduate/engineering/computer-science-bs/">Computer Science again</a></li></ul>
      <h2>College of Liberal Arts and Sciences</h2>
      <ul><li><a href="/undergraduate/las/">LAS hub</a></li>
      <li><a href="/undergraduate/las/anthropology/">Anthropology</a></li>
      <li><a href="/undergraduate/undergraduate.pdf">PDF</a></li></ul>
    """
    assert discover_programs(html=html) == [
        ("Grainger College of Engineering", "engineering", "computer-science-bs"),
        ("Grainger College of Engineering", "eng_aces", "agricultural-biological-engineering-bs"),
        ("College of Liberal Arts and Sciences", "las", "anthropology"),
    ]


def test_corequisites_stored_under_their_own_kind(monkeypatch, tmp_path):
    # graph.satisfied counts coreqs in-term, so they must be stored with
    # kind='corequisite' and never mixed into 'required'
    monkeypatch.setattr(crsrec.fetch, "fetch", lambda url, **k: COREQ_HTML)
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    ingest_catalog(conn, subjects=["cs"], delay=0)
    assert load_edges(conn) == {"CS 90": (("CS 124",),)}
    assert load_edges(conn, kind="corequisite") == {"CS 90": (("CS 233",),)}


def test_ingest_programs_records_sections_as_requirement_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(crsrec.fetch, "fetch", lambda url, **k: PROGRAM)
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    report = ingest_programs(
        conn, [("Grainger College of Engineering", "engineering", "computer-science")], delay=0
    )
    assert report.done == 1
    assert report.failed == []
    program = conn.execute(
        "SELECT * FROM programs WHERE code = 'computer-science'"
    ).fetchone()
    assert program["school"] == "Grainger College of Engineering"
    assert program["total_hours"] == 128
    sections = conn.execute(
        "SELECT * FROM requirements WHERE program = 'computer-science'"
    ).fetchall()
    assert len(sections) == 7
    kinds = {row["kind"] for row in sections}
    assert {"specific", "minimum_count", "prose"} <= kinds
    core = next(
        row for row in sections if row["name"] == "Computer Science Technical Core"
    )
    assert "CS 173" in json.loads(core["codes_json"])