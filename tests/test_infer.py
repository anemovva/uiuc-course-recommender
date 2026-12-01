import crsrec.db
import crsrec.llm
from crsrec.ingest.infer import edge_kind, edges_for, infer_prereqs

# A clause with a note phrase becomes a note even when it names codes, so the
# parsed expression stays empty while the text still bears a real course code.
UNPARSED_BEARING = "Prerequisites: consent of instructor (CS 225)"
# No "Prerequisites:" label at all: nothing isolates, expression stays empty.
UNLABELLED_BEARING = "CS 225 background assumed, not enforced"


def add_course(conn, code, prereq_text):
    subject, number = code.split()
    conn.execute(
        "INSERT INTO courses (code, subject, number, title, credits_min,"
        " credits_max, level, description, gen_ed, prereq_text)"
        " VALUES (?, ?, ?, ?, ?, ?, 0, '', '[]', ?)",
        (code, subject, number, code, 3, 3, prereq_text),
    )


def make_conn(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    add_course(conn, "CS 225", "")  # known course the LLM may reference
    add_course(conn, "CS 233", UNPARSED_BEARING)
    add_course(conn, "CS 100", "none")  # no codes: not a candidate
    add_course(conn, "CS 124", "Prerequisites: CS 225")  # parses: not a candidate
    return conn


def test_only_unparsed_but_course_bearing_strings_are_inferred(monkeypatch, tmp_path):
    conn = make_conn(tmp_path)
    calls = []

    def fake_chat(*args, **kwargs):
        calls.append((args, kwargs))
        return {"expression": [["CS 225"]]}

    monkeypatch.setattr(crsrec.llm, "chat_json", fake_chat)
    assert infer_prereqs(conn) == 1
    assert len(calls) == 1  # the parseable and the codeless courses were skipped
    assert "CS 233" in calls[0][0][1]


def test_inferred_edges_are_labelled_so_the_ui_can_mark_them(monkeypatch, tmp_path):
    conn = make_conn(tmp_path)
    monkeypatch.setattr(
        crsrec.llm, "chat_json", lambda *a, **k: {"expression": [["CS 225"]]}
    )
    infer_prereqs(conn)
    assert edge_kind(conn, "CS 233") == "inferred"
    assert edge_kind(conn, "CS 233") != "required"
    # one stored row = one AND-of-ORs expression; edges_for wraps per row
    one_expression = (("CS 225",),)
    assert edges_for(conn, "CS 233") == (one_expression,)


def test_a_bad_llm_answer_never_creates_an_edge(monkeypatch, tmp_path):
    conn = make_conn(tmp_path)
    monkeypatch.setattr(
        crsrec.llm, "chat_json", lambda *a, **k: {"expression": "nonsense"}
    )
    assert infer_prereqs(conn) == 0
    assert edges_for(conn, "CS 233") == ()
    assert edge_kind(conn, "CS 233") is None


def test_fabricated_course_codes_are_rejected_wholesale(monkeypatch, tmp_path):
    # Review Focus 5 applied here: one invented code rejects the whole answer
    conn = make_conn(tmp_path)
    monkeypatch.setattr(
        crsrec.llm,
        "chat_json",
        lambda *a, **k: {"expression": [["CS 225"], ["CS 999"]]},
    )
    assert infer_prereqs(conn) == 0
    assert edges_for(conn, "CS 233") == ()


def test_second_run_does_not_re_infer(monkeypatch, tmp_path):
    conn = make_conn(tmp_path)
    calls = []

    def fake_chat(*args, **kwargs):
        calls.append(1)
        return {"expression": [["CS 225"]]}

    monkeypatch.setattr(crsrec.llm, "chat_json", fake_chat)
    assert infer_prereqs(conn) == 1
    assert infer_prereqs(conn) == 0
    assert len(calls) == 1


def test_llm_failure_leaves_one_course_and_moves_on(monkeypatch, tmp_path):
    # two candidates; the first call blows up, the second must still be tried
    conn = make_conn(tmp_path)
    add_course(conn, "CS 300", UNLABELLED_BEARING)
    seen = []

    def flaky_chat(system, user, **kwargs):
        seen.append(user)
        if "CS 233" in user:
            raise crsrec.llm.LLMError("server on fire")
        return {"expression": [["CS 225"]]}

    monkeypatch.setattr(crsrec.llm, "chat_json", flaky_chat)
    assert infer_prereqs(conn) == 1
    assert edge_kind(conn, "CS 233") is None
    assert edge_kind(conn, "CS 300") == "inferred"