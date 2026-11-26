from pathlib import Path

import crsrec.db
from crsrec.ingest.programs import parse_program_page

FIX = Path("tests/fixtures/program_cs_bs.html").read_text()


def test_parses_graduation_minimums():
    meta = parse_program_page(FIX)
    assert meta.min_hours == 128
    assert meta.upper_div_min == 40


def test_parses_technical_core_as_specific_courses():
    meta = parse_program_page(FIX)
    core = next(s for s in meta.sections if "Technical Core" in s.name)
    assert core.kind == "specific"
    assert {"CS 124", "CS 128", "CS 173", "CS 225", "CS 233"} <= set(core.codes)


def test_prose_sections_are_kept_verbatim_not_evaluated():
    # Free Electives carries no codes, only rules; its text must survive untouched
    meta = parse_program_page(FIX)
    free = next(s for s in meta.sections if s.name == "Free Electives")
    assert free.kind == "prose" and free.codes == ()
    assert "Free Electives" in free.text


def test_codes_plus_prose_is_minimum_count_not_prose():
    # Technical Electives has 189 codes AND a "minimum of six" rule; the rule
    # states a count, so the section is minimum_count with the codes as its pool
    meta = parse_program_page(FIX)
    te = next(s for s in meta.sections if s.name == "Technical Electives")
    assert te.kind == "minimum_count"
    assert len(te.codes) > 100
    assert "technical electives" in te.text.lower()


def test_course_codes_are_normalised_from_non_breaking_spaces():
    meta = parse_program_page(FIX)
    core = next(s for s in meta.sections if s.name == "Computer Science Technical Core")
    assert "\xa0" not in " ".join(core.codes)
    assert core.codes[0] == "CS 124"