import crsrec.db
from crsrec.graph import load_edges, satisfies, satisfied, unblocks


def test_and_of_ors_requires_one_per_clause():
    expr = (("CS 124", "CS 125"), ("MATH 220", "MATH 221"))
    assert not satisfies(expr, frozenset({"CS 124"}))
    assert satisfies(expr, frozenset({"CS 124", "MATH 220"}))
    assert satisfies(expr, frozenset({"CS 125", "MATH 221"}))


def test_empty_expression_is_satisfied():
    assert satisfies((), frozenset())


def test_unmet_expression_is_not_satisfied():
    assert not satisfies((("CS 225",),), frozenset({"CS 124"}))


def test_unblocks_counts_alternatives():
    edges = {"CS 225": (("CS 128",),), "CS 233": (("CS 128", "ECE 220"),)}
    assert unblocks("CS 128", edges) == 2
    assert unblocks("ECE 220", edges) == 1
    assert unblocks("CS 999", edges) == 0


def test_corequisite_counts_as_satisfied_in_the_same_term():
    assert satisfied((("CS 233",),), frozenset(), frozenset({"CS 233"}))
    assert not satisfied((("CS 233",),), frozenset(), frozenset())


def test_load_edges_reads_prereq_expr_by_kind(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    conn.execute(
        "INSERT INTO prereq_expr (course, expression_json, kind) VALUES (?,?,?)",
        ("CS 173", '[["CS 124", "CS 125"]]', "required"),
    )
    conn.execute(
        "INSERT INTO prereq_expr (course, expression_json, kind) VALUES (?,?,?)",
        ("CS 233", '[["CS 225"]]', "corequisite"),
    )
    conn.commit()
    assert load_edges(conn) == {"CS 173": (("CS 124", "CS 125"),)}
    assert load_edges(conn, kind="corequisite") == {"CS 233": (("CS 225",),)}