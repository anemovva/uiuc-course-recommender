from crsrec.ingest.prereqs import corequisite_codes, parse_prereq


def test_single_prereq():
    expr, notes = parse_prereq("Prerequisite: CS 124 or CS 125.")
    assert expr == (("CS 124", "CS 125"),)


def test_semicolon_is_and_one_of_is_or():
    expr, _ = parse_prereq(
        "Prerequisite: One of CS 124 , CS 125 , ECE 220 ; one of MATH 220 , MATH 221"
    )
    assert expr == (("CS 124", "CS 125", "ECE 220"), ("MATH 220", "MATH 221"))


def test_or_chain():
    expr, _ = parse_prereq(
        "Prerequisite: One of MATH 220 or MATH 221 or MATH 231 or MATH 241"
    )
    assert expr == (("MATH 220", "MATH 221", "MATH 231", "MATH 241"),)


def test_mixed_or_and_semicolon():
    expr, _ = parse_prereq(
        "Prerequisite: CS 126 or CS 128 or ECE 220 ; "
        "One of CS 173 , CS 413 , MATH 213 , MATH 314"
    )
    assert expr == (
        ("CS 126", "CS 128", "ECE 220"),
        ("CS 173", "CS 413", "MATH 213", "MATH 314"),
    )


def test_consent_of_instructor_is_a_note_not_an_edge():
    expr, notes = parse_prereq(
        "Prerequisite: Current enrollment in the iCAN program or consent of instructor"
    )
    assert expr == ()
    assert notes and any("consent" in n.lower() for n in notes)


def test_major_restriction_is_a_note_not_an_edge():
    expr, notes = parse_prereq(
        "Prerequisite: Restricted to Computer Engineering or Electrical Engineering majors"
    )
    assert expr == ()
    assert notes


def test_empty_input():
    assert parse_prereq("") == ((), [])


def test_corequisites_are_not_treated_as_prerequisites():
    # a corequisite is satisfiable in the same term; a prerequisite is not
    text = "Prerequisite: CS 225. Corequisite: CS 233."
    expr, _ = parse_prereq(text)
    assert expr == (("CS 225",),)
    assert corequisite_codes(text) == ("CS 233",)