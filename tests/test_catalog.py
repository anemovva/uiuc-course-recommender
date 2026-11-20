from pathlib import Path

from crsrec.ingest.catalog import parse_credits, parse_subject_page

FIX = Path("tests/fixtures/catalog_cs.html").read_text()


def test_parses_every_cs_course():
    courses = parse_subject_page(FIX, "CS")
    assert len(courses) == 161
    assert {c.code for c in courses} >= {"CS 124", "CS 173", "CS 225", "CS 422"}


def test_credit_ranges_are_preserved_not_flattened():
    by = {c.code: c for c in parse_subject_page(FIX, "CS")}
    assert by["CS 173"].credits_min == by["CS 173"].credits_max == 3
    ranged = [c for c in parse_subject_page(FIX, "CS") if c.credits_min != c.credits_max]
    assert ranged, "CS has '3 or 4 Hours' courses; a parser flattening them would find none"


def test_parse_credits_handles_catalog_phrasing():
    assert parse_credits("3 Hours.") == (3, 3)
    assert parse_credits("4 Hours.") == (4, 4)
    assert parse_credits("3 or 4 Hours.") == (3, 4)
    assert parse_credits("2 to 4 Hours.") == (2, 4)
    assert parse_credits("0 to 4 Hours.") == (0, 4)


def test_extracts_description_and_prereq_text():
    by = {c.code: c for c in parse_subject_page(FIX, "CS")}
    assert "Discrete mathematical structures" in by["CS 173"].description
    assert "CS 124" in by["CS 173"].prereq_text
    assert "MATH 220" in by["CS 173"].prereq_text


def test_strips_gen_ed_boilerplate_from_description():
    # "This course satisfies the General Education Criteria for:" is a tag, not prose
    by = {c.code: c for c in parse_subject_page(FIX, "CS")}
    tagged = [c for c in parse_subject_page(FIX, "CS") if c.gen_ed]
    assert tagged and all("General Education Criteria" not in c.description for c in tagged)