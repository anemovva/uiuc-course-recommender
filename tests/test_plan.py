import math
from dataclasses import replace

import crsrec.db
from crsrec.pipeline.plan import (
    PlannedSemester,
    arithmetic_projection,
    graph_constrained_projection,
    load_override,
    plan_semesters,
    required_hours,
    set_override,
    term_index,
)
from crsrec.profile import Entry, Profile, Status

# code -> (level, credits)
FIXTURE = {
    "CS 124": (1, 5),
    "CS 128": (1, 5),
    "MATH 241": (2, 5),
    "PHIL 102": (2, 5),
    "CS 173": (2, 5),
    "CS 225": (2, 5),
    "MATH 257": (2, 5),
    "STAT 200": (2, 5),
    "PHIL 202": (2, 5),
    "CS 233": (3, 5),
    "CS 374": (3, 5),
    "CS 421": (3, 5),
    "CS 425": (3, 5),
    "CS 428": (4, 5),
    "CS 433": (4, 5),
    "CS 437": (4, 5),
    "CS 438": (4, 5),
    "CS 521": (4, 5),
    "CS 525": (4, 5),
    "CS 528": (4, 5),
    "CS 533": (4, 5),
    "CS 537": (4, 5),
    "CS 538": (4, 5),
    "CS 583": (4, 5),
}
PREREQS = {
    "CS 173": "Prerequisites: CS 124",
    "CS 225": "Prerequisites: CS 173",
    "MATH 257": "Prerequisites: MATH 241",
    "CS 233": "Prerequisites: CS 225",
    "CS 374": "Prerequisites: CS 225",
    "CS 421": "Prerequisites: CS 233",
    "CS 425": "Prerequisites: CS 233",
    "CS 428": "Prerequisites: CS 374",
    "CS 433": "Prerequisites: CS 421",
    "CS 437": "Prerequisites: CS 425",
    "CS 438": "Prerequisites: CS 428",
    "CS 521": "Prerequisites: CS 433",
    "CS 525": "Prerequisites: CS 437",
    "CS 528": "Prerequisites: CS 438",
    "CS 533": "Prerequisites: CS 521",
    "CS 537": "Prerequisites: CS 525",
    "CS 538": "Prerequisites: CS 528",
    "CS 583": "Prerequisites: CS 533",
}
# Every course is offered fall+spring except: CS 583 winter-only, and CS 538
# which has NO offerings rows at all (missing data != never offered).
def _seasons(code):
    if code == "CS 583":
        return ["winter"]
    if code == "CS 538":
        return []
    return ["fall", "spring"]


def seed(conn, credits_overrides=None, program=None):
    crsrec.db.init_schema(conn)
    for code, (level, credits) in FIXTURE.items():
        credits = (credits_overrides or {}).get(code, credits)
        subject, number = code.split()
        conn.execute(
            "INSERT INTO courses (code, subject, number, title, credits_min,"
            " credits_max, level, description, gen_ed, prereq_text)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', ?)",
            (code, subject, number, f"{code} title", credits, credits, level,
             "desc", PREREQS.get(code, "")),
        )
        for season in _seasons(code):
            conn.execute(
                "INSERT INTO offerings (course, year, term) VALUES (?, 2026, ?)",
                (code, season),
            )
    if program:
        conn.execute(
            "INSERT INTO programs (code, name, school, total_hours)"
            " VALUES (?, ?, ?, ?)",
            (program, "CS BS", "eng", 122),
        )
    conn.commit()


def profile_with(conn, completed=(), in_progress=(), program=None,
                 credits_min=12, credits_max=18, target="2026 fall",
                 allow_summer=False, allow_winter=False, interests="systems"):
    entries = tuple(
        [Entry(code, Status.COMPLETED) for code in completed]
        + [Entry(code, Status.IN_PROGRESS) for code in in_progress]
    )
    return Profile(
        entries=entries, interests=interests, credits_min=credits_min,
        credits_max=credits_max, target_term=target, allow_summer=allow_summer,
        allow_winter=allow_winter, program=program,
    )


def test_projection_is_computed_from_coursework_not_a_default(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    seed(conn, credits_overrides={"CS 124": 5, "MATH 241": 8})  # 13 earned
    p = profile_with(conn, completed=["CS 124", "MATH 241"])
    # 120 required, 107 remaining, band 12-18 -> midpoint 15/sem:
    # ceil(107/15) = 8 semesters, start counted first; the 8th enabled term
    # (2026 fall, 2027 spring, 2027 fall, ... 2030 spring) is the projection
    assert arithmetic_projection(p, conn, min_hours=120) == "2030 spring"
    # a bigger requirement moves the date later from the same coursework
    # (150 - 13 = 137 remaining -> ceil(137/15) = 10 -> "2031 spring")
    assert term_index(arithmetic_projection(p, conn, min_hours=150)) > term_index(
        arithmetic_projection(p, conn, min_hours=120)
    )


def test_in_progress_hours_do_not_count_toward_earned(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    seed(conn, credits_overrides={"CS 124": 20, "MATH 241": 9})
    p_inprog = profile_with(conn, completed=["CS 124"], in_progress=["MATH 241"],
                            credits_min=6, credits_max=8)
    p_done = profile_with(conn, completed=["CS 124", "MATH 241"],
                          credits_min=6, credits_max=8)
    assert term_index(arithmetic_projection(p_inprog, conn, min_hours=40)) > (
        term_index(arithmetic_projection(p_done, conn, min_hours=40))
    )


def test_graph_constrained_lands_at_or_after_arithmetic(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    seed(conn)
    p = profile_with(conn, completed=["CS 124"])
    arith = arithmetic_projection(p, conn, min_hours=90)
    graph = graph_constrained_projection(p, conn, min_hours=90)
    assert term_index(graph) >= term_index(arith)


def test_winter_is_off_by_default_and_capped_at_one_course(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    seed(conn)
    p = profile_with(conn, completed=["CS 124"], target="2026 fall")
    off = plan_semesters(p, conn, None, "2030 spring")
    assert all(s.term.split()[1] != "winter" for s in off)
    p_on = replace(p, allow_winter=True)
    for s in plan_semesters(p_on, conn, None, "2030 spring"):
        if s.term.endswith("winter"):
            assert len(s.picks) <= 1


def test_summer_off_by_default(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    seed(conn)
    p = profile_with(conn, completed=["CS 124"])
    plan = plan_semesters(p, conn, None, "2030 spring")
    assert all(not s.term.endswith("summer") for s in plan)


def test_prereqs_are_placed_before_the_courses_that_need_them(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    seed(conn)
    p = profile_with(conn, completed=["CS 124"], target="2026 fall")
    plan = plan_semesters(p, conn, None, "2033 spring")
    placement = {c.code: s.term for s in plan for c in s.picks}
    taken = {"CS 124"}
    edges = crsrec.graph.load_edges(conn, "required")
    for code, term in placement.items():
        for clause in edges.get(code, ()):
            for pre in clause:
                if pre in taken:
                    continue
                assert pre in placement, f"{pre} missing for {code}"
                assert term_index(placement[pre]) < term_index(term)


def test_missing_offerings_is_not_read_as_never_offered(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    seed(conn)
    p = profile_with(conn, completed=["CS 124", "CS 173", "CS 225", "CS 374",
                                      "CS 428"], target="2026 fall")
    plan = plan_semesters(p, conn, None, "2030 spring")
    placed = {c.code for s in plan for c in s.picks}
    assert "CS 538" in placed  # no offerings rows: unknown, not forbidden


def test_no_program_selected_assumes_120_and_says_so(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    seed(conn, program="engineering/computer-science-bs")
    p = profile_with(conn, program=None, completed=["CS 124"])
    assert required_hours(p, conn) == 120
    p_prog = profile_with(conn, program="engineering/computer-science-bs",
                          completed=["CS 124"])
    assert required_hours(p_prog, conn) == 122


def test_upper_division_minimum_paces_the_plan(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    seed(conn, program="engineering/computer-science-bs")
    p = profile_with(conn, program="engineering/computer-science-bs",
                     completed=["CS 124"], target="2026 fall")
    plan = plan_semesters(p, conn, None, "2032 spring")
    assert sum(s.upper_div_hours for s in plan) >= 40


def test_override_is_stored_and_marked_as_an_override(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    seed(conn)
    set_override(conn, "2029 fall")
    loaded = load_override(conn)
    assert loaded.term == "2029 fall"
    assert loaded.is_override is True