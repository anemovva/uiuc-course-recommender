from crsrec.ingest.programs import Section
from crsrec.requirements import evaluate


def test_specific_section_is_met_when_any_code_is_satisfied():
    section = Section(
        name="Core",
        kind="specific",
        hours=12,
        codes=("CS 124", "CS 128"),
        text="",
    )
    out = evaluate([section], frozenset({"CS 124"}))
    assert out[0].state == "met"
    # the satisfied code is reported; the unsatisfied pool member still shows
    assert out[0].met == ("CS 124",)
    assert out[0].missing == ("CS 128",)


def test_specific_section_reports_what_is_missing():
    section = Section(
        name="Core",
        kind="specific",
        hours=12,
        codes=("CS 124", "CS 128"),
        text="",
    )
    progress = evaluate([section], frozenset())[0]
    assert progress.state == "not_met"
    assert progress.missing == ("CS 124", "CS 128")


def test_prose_sections_are_never_evaluated():
    # the spec's hard rule: guessing at prose rules is how "you're done" goes wrong
    section = Section(
        name="Electives",
        kind="prose",
        hours=None,
        codes=(),
        text="Students must take a minimum of six additional technical electives",
    )
    progress = evaluate([section], frozenset({"CS 124"}))[0]
    assert progress.state == "advisor"
    assert progress.met == ()
    assert progress.missing == ()
    # the rule rides along verbatim for a human, unevaluated
    assert progress.text == section.text


def test_no_section_is_ever_reported_complete_as_a_degree():
    sections = [
        Section(name="Core", kind="specific", hours=3, codes=("CS 124",), text="")
    ]
    out = evaluate(sections, frozenset({"CS 124"}))
    assert len(out) == 1
    assert out[0].state == "met"
    assert not any("degree" in (o.name or "").lower() for o in out)


def test_minimum_count_is_met_only_when_the_whole_pool_is_covered():
    section = Section(
        name="Technical electives",
        kind="minimum_count",
        hours=18,
        codes=("CS 124", "CS 128"),
        text="minimum of two from the listed courses",
    )
    assert evaluate([section], frozenset({"CS 124", "CS 128"}))[0].state == "met"


def test_minimum_count_is_partial_when_some_of_the_pool_is_covered():
    section = Section(
        name="Technical electives",
        kind="minimum_count",
        hours=18,
        codes=("CS 124", "CS 128", "CS 225"),
        text="minimum of two from the listed courses",
    )
    progress = evaluate([section], frozenset({"CS 124", "CS 225"}))[0]
    assert progress.state == "partial"
    assert progress.met == ("CS 124", "CS 225")
    assert progress.missing == ("CS 128",)


def test_minimum_count_with_nothing_satisfied_is_not_met():
    section = Section(
        name="Technical electives",
        kind="minimum_count",
        hours=18,
        codes=("CS 124",),
        text="minimum of one from the listed courses",
    )
    assert evaluate([section], frozenset())[0].state == "not_met"


def test_unknown_kinds_get_the_safe_advisor_treatment():
    # the classifier emits three kinds, but rows rebuilt from a hand-edited
    # database could carry anything; guessing is never the fallback
    section = Section(name="Mystery", kind="quantum", hours=None, codes=("CS 124",), text="?")
    progress = evaluate([section], frozenset({"CS 124"}))[0]
    assert progress.state == "advisor"
    assert progress.met == ()
    assert progress.missing == ()