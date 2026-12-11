from pathlib import Path

import pytest

import crsrec.db
import crsrec.fetch
from crsrec.ingest.run import ingest_programs
from crsrec.profile import (
    Entry,
    Profile,
    Status,
    earned_hours,
    load_program,
    load_profile,
    projected_hours,
    satisfied_codes,
    save_profile,
)

PROGRAM = Path("tests/fixtures/program_cs_bs.html").read_text()

COURSES = [("CS 124", 3), ("CS 128", 3), ("MATH 221", 4), ("CS 225", 4)]


def make(tmp_path, entries, interests=""):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    for code, credits in COURSES:
        subject, number = code.split()
        conn.execute(
            "INSERT INTO courses (code, subject, number, title, credits_min,"
            " credits_max, level, description, gen_ed, prereq_text)"
            " VALUES (?, ?, ?, ?, ?, ?, 0, '', '[]', '')",
            (code, subject, number, code, credits, credits),
        )
    profile = Profile(
        entries=tuple(Entry(code, status) for code, status in entries),
        interests=interests,
        credits_min=12,
        credits_max=18,
        target_term="2027 spring",
    )
    save_profile(conn, profile)
    return conn, profile


def test_in_progress_satisfies_prereqs(tmp_path):
    _, profile = make(tmp_path, [("CS 128", Status.IN_PROGRESS)])
    assert satisfied_codes(profile) == frozenset({"CS 128"})


def test_earned_hours_excludes_in_progress(tmp_path):
    # in-progress credits are not earned until the term ends
    conn, profile = make(
        tmp_path, [("CS 124", Status.COMPLETED), ("CS 128", Status.IN_PROGRESS)]
    )
    assert earned_hours(profile, conn) == 3
    assert projected_hours(profile, conn) == 6


def test_transfer_counts_as_completed(tmp_path):
    conn, profile = make(tmp_path, [("MATH 221", Status.TRANSFER)])
    assert satisfied_codes(profile) == frozenset({"MATH 221"})
    # transfer credits are earned even though no UIUC term granted them
    assert earned_hours(profile, conn) == 4


def test_summer_and_winter_default_off():
    # the spec makes summer/winter opt-in toggles, off by default
    profile = Profile(
        entries=(),
        interests="",
        credits_min=12,
        credits_max=18,
        target_term="2027 spring",
    )
    assert not profile.allow_summer
    assert not profile.allow_winter
    assert profile.program is None


def test_profile_roundtrips_through_sqlite(tmp_path):
    conn, profile = make(
        tmp_path,
        [
            ("CS 124", Status.COMPLETED),
            ("CS 225", Status.IN_PROGRESS),
            ("MATH 221", Status.TRANSFER),
        ],
        interests="databases and systems",
    )
    loaded = load_profile(conn)
    assert loaded == profile
    assert loaded.interests == "databases and systems"
    assert loaded.target_term == "2027 spring"


def test_save_mirrors_entries_into_profile_courses(tmp_path):
    conn, _ = make(tmp_path, [("CS 124", Status.COMPLETED)])
    rows = conn.execute("SELECT code, state FROM profile_courses").fetchall()
    assert {(row["code"], row["state"]) for row in rows} == {
        ("CS 124", "completed")
    }


def test_load_profile_without_a_saved_row_raises(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    with pytest.raises(ValueError):
        load_profile(conn)


def test_load_program_returns_none_without_slug(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    assert load_program(conn, None) is None
    assert load_program(conn, "missing-program") is None


def test_load_program_rebuilds_meta_from_the_database(monkeypatch, tmp_path):
    monkeypatch.setattr(crsrec.fetch, "fetch", lambda url, **k: PROGRAM)
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    ingest_programs(
        conn, [("Grainger College of Engineering", "engineering", "computer-science")], delay=0
    )
    meta = load_program(conn, "computer-science")
    assert meta is not None
    assert meta.min_hours == 128
    assert len(meta.sections) == 7
    core = next(s for s in meta.sections if "Technical Core" in s.name)
    assert "CS 173" in core.codes
    # upper_div_min is not persisted by the ingest schema; the rebuild
    # returns None for it until a later task adds the column (ledger ruling).
    assert meta.upper_div_min is None