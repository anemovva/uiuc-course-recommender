import crsrec.db
import crsrec.graph
import crsrec.pipeline.recommend as recommend_module
from crsrec.graph import load_edges, satisfies
from crsrec.pipeline.recommend import recommend
from crsrec.profile import Entry, Profile, Status

# code -> (credits, prereq_text, gen_ed)
COURSES = {
    "CS 124": (3, "", '["SS"]'),
    "CS 173": (3, "", "[]"),
    "CS 225": (4, "Prerequisites: CS 124", "[]"),  # satisfied, offered
    "CS 328": (3, "Prerequisites: consent of instructor (CS 124)", "[]"),  # note only
    "CS 374": (3, "Prerequisites: CS 173", "[]"),  # satisfied, NOT offered
    "CS 241": (4, "Prerequisites: CS 225", "[]"),  # unsatisfied -> filtered
    "CS 333": (4, "Prerequisites: CS 173", "[]"),  # second retrieval adds it
}
# courses offered in the target term (2027 spring)
OFFERED = {"CS 225", "CS 328", "CS 333"}


def seed(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    for code, (credits, prereq_text, gen_ed) in COURSES.items():
        subject, number = code.split()
        conn.execute(
            "INSERT INTO courses (code, subject, number, title, credits_min,"
            " credits_max, level, description, gen_ed, prereq_text)"
            " VALUES (?, ?, ?, ?, ?, ?, 2, ?, ?, ?)",
            (code, subject, number, f"{code} title", credits, credits, "desc", gen_ed, prereq_text),
        )
    for course in OFFERED:
        conn.execute(
            "INSERT INTO offerings (course, year, term) VALUES (?, 2027, 'spring')",
            (course,),
        )
    conn.execute(
        "INSERT INTO offerings (course, year, term) VALUES (?, 2026, 'spring')",
        ("CS 225",),
    )
    conn.execute(
        "INSERT INTO prereq_notes (course, note) VALUES (?, ?)",
        ("CS 328", "consent of instructor"),
    )
    conn.commit()
    return conn


def profile(credits_min=12, credits_max=18):
    return Profile(
        entries=(Entry("CS 124", Status.COMPLETED), Entry("CS 173", Status.COMPLETED)),
        interests="systems software",
        credits_min=credits_min,
        credits_max=credits_max,
        target_term="2027 spring",
    )


def cand(code):
    credits, _prereq, gen_ed = COURSES[code]
    return {
        "code": code,
        "title": f"{code} title",
        "description": "desc",
        "credits_min": credits,
        "credits_max": credits,
        "gen_ed": gen_ed,
    }


def stub_retriever(monkeypatch, pages):
    """Scripted retrieval: each call pops the next page of candidates."""
    calls = []

    def fake(profile_, conn, qdrant, limit, satisfied):
        calls.append(limit)
        page = pages[min(len(calls) - 1, len(pages) - 1)]
        return [cand(code) for code in page]

    monkeypatch.setattr(recommend_module, "retrieve_candidates", fake)
    return calls


def stub_ranker(monkeypatch):
    captured = []

    def fake(candidates):
        captured.append(candidates)
        return [(c["code"], f"reason for {c['code']}") for c in candidates]

    monkeypatch.setattr(recommend_module, "rank_candidates", fake)
    return captured


FIRST_PAGE = ("CS 225", "CS 328", "CS 374")  # 4 + 3 + 3 = 10 credits: short
SECOND_PAGE = ("CS 225", "CS 328", "CS 374", "CS 333")  # +4 = 14: enough


def test_pipeline_hits_the_credit_target(monkeypatch, tmp_path):
    conn = seed(tmp_path)
    calls = stub_retriever(monkeypatch, [FIRST_PAGE, SECOND_PAGE])
    stub_ranker(monkeypatch)
    rec = recommend(profile(), conn, None)
    assert rec.total_credits_min >= 12
    assert len(calls) == 2  # looped back to retrieve once
    assert {p.code for p in rec.picks} == set(SECOND_PAGE)


def test_pipeline_drops_below_target_when_nothing_eligible_remains(monkeypatch, tmp_path):
    conn = seed(tmp_path)
    calls = stub_retriever(monkeypatch, [FIRST_PAGE])  # same short page forever
    stub_ranker(monkeypatch)
    rec = recommend(profile(), conn, None)
    assert rec.total_credits_min < 12
    assert rec.notes and any("could not reach" in n.lower() for n in rec.notes)
    assert len(calls) == 3  # stops after the iteration cap


def test_every_pick_has_prereqs_satisfied_by_the_profile(monkeypatch, tmp_path):
    conn = seed(tmp_path)
    stub_retriever(monkeypatch, [FIRST_PAGE, SECOND_PAGE])
    stub_ranker(monkeypatch)
    rec = recommend(profile(), conn, None)
    prof = profile()
    edges = load_edges(conn, "required")
    taken = frozenset(e.code for e in prof.entries)
    for pick in rec.picks:
        assert satisfies(edges.get(pick.code, ()), taken)


def test_taken_courses_never_appear(monkeypatch, tmp_path):
    conn = seed(tmp_path)
    stub_retriever(monkeypatch, [FIRST_PAGE, SECOND_PAGE])
    stub_ranker(monkeypatch)
    rec = recommend(profile(), conn, None)
    assert all(p.code not in {"CS 124", "CS 173"} for p in rec.picks)


def test_unparseable_prereq_notes_are_surfaced_not_hidden(monkeypatch, tmp_path):
    conn = seed(tmp_path)
    stub_retriever(monkeypatch, [FIRST_PAGE, SECOND_PAGE])
    stub_ranker(monkeypatch)
    rec = recommend(profile(), conn, None)
    noted = {p.code: p.prereq_notes for p in rec.picks if p.prereq_notes}
    assert noted == {"CS 328": ("consent of instructor",)}


def test_unoffered_courses_are_kept_and_flagged_not_dropped(monkeypatch, tmp_path):
    conn = seed(tmp_path)
    stub_retriever(monkeypatch, [FIRST_PAGE, SECOND_PAGE])
    stub_ranker(monkeypatch)
    rec = recommend(profile(), conn, None)
    by_code = {p.code: p for p in rec.picks}
    assert by_code["CS 374"].later is True  # eligible but not offered in target term
    assert by_code["CS 225"].later is False
    assert "CS 374" in by_code  # surfaced, not dropped


def test_gened_tags_reach_the_rank_node(monkeypatch, tmp_path):
    conn = seed(tmp_path)
    stub_retriever(monkeypatch, [FIRST_PAGE, SECOND_PAGE])
    captured = stub_ranker(monkeypatch)
    recommend(profile(), conn, None)
    assert captured
    for payload in captured[0]:
        assert "gen_ed" in payload


def test_over_target_drops_the_lowest_ranked(monkeypatch, tmp_path):
    conn = seed(tmp_path)
    stub_retriever(monkeypatch, [SECOND_PAGE])  # 14 credits against a max of 9
    stub_ranker(monkeypatch)
    rec = recommend(profile(credits_min=6, credits_max=9), conn, None)
    assert rec.total_credits_min <= 9
    dropped = set(SECOND_PAGE) - {p.code for p in rec.picks}
    assert dropped == {"CS 333", "CS 374"}  # lowest-ranked first, in rank order