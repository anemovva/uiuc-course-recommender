import crsrec.db


def test_schema_is_idempotent(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    crsrec.db.init_schema(conn)  # second call must not raise
    names = {
        r["name"]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {
        "courses",
        "prereq_edges",
        "prereq_expr",
        "prereq_notes",
        "offerings",
        "programs",
        "requirements",
        "profile",
        "profile_courses",
    } <= names


def test_courses_stores_credit_range(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    conn.execute(
        "INSERT INTO courses (code,subject,number,title,credits_min,credits_max,"
        "level,description,gen_ed,prereq_text) VALUES (?,?,?,?,?,?,?,?,?,?)",
        ("CS 173", "CS", "173", "Discrete Structures", 3, 4, 173, "desc", "QR", "prereq"),
    )
    row = conn.execute(
        "SELECT credits_min,credits_max FROM courses WHERE code='CS 173'"
    ).fetchone()
    assert (row["credits_min"], row["credits_max"]) == (3, 4)


def test_connect_creates_parent_dirs_and_row_factory(tmp_path):
    path = tmp_path / "nested" / "dir" / "t.sqlite"
    conn = crsrec.db.connect(path)
    assert path.parent.is_dir()
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    row = conn.execute("SELECT 1 AS one").fetchone()
    assert row["one"] == 1


def test_prereq_expr_kind_defaults_to_required(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    conn.execute(
        "INSERT INTO prereq_expr (course, expression_json) VALUES (?,?)",
        ("CS 173", '[["CS 124"]]'),
    )
    row = conn.execute("SELECT kind FROM prereq_expr WHERE course='CS 173'").fetchone()
    assert row["kind"] == "required"