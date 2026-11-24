from pathlib import Path

import crsrec.db
from crsrec.ingest.offerings import (
    has_offering_data,
    parse_term_page,
    record_offerings,
    term_frequency,
)

FIX = Path("tests/fixtures/schedule_cs_fall2025.html").read_text()


def test_parses_offered_courses():
    codes = parse_term_page(FIX, "2025 fall")
    assert len(codes) == 90
    assert {"CS 100", "CS 173", "CS 225"} <= set(codes)


def test_missing_data_differs_from_never_offered(tmp_path):
    # Review Focus 3: absent from the crawl is not the same as never offered
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    record_offerings(conn, "CS 173", "2025 fall")
    record_offerings(conn, "CS 173", "2026 spring")
    assert term_frequency(conn, "CS 173") == {"fall": 1, "spring": 1}
    assert term_frequency(conn, "CS 999") == {}
    assert has_offering_data(conn, "CS 999") is False


def test_recording_the_same_term_twice_is_idempotent(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    record_offerings(conn, "CS 173", "2025 fall")
    record_offerings(conn, "CS 173", "2025 fall")
    assert term_frequency(conn, "CS 173") == {"fall": 1}


def test_term_year_is_stored_separately_from_season(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    record_offerings(conn, "CS 173", "2025 fall")
    record_offerings(conn, "CS 173", "2026 fall")
    rows = conn.execute("SELECT year, term FROM offerings ORDER BY year").fetchall()
    assert [(r["year"], r["term"]) for r in rows] == [(2025, "fall"), (2026, "fall")]