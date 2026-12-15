from types import SimpleNamespace

from qdrant_client import QdrantClient

import crsrec.config
import crsrec.db
from crsrec.index import (
    COLLECTION,
    build_index,
    build_query,
    course_text,
    course_vectors,
    hybrid_search,
    reciprocal_rank_fusion,
)
from crsrec.profile import Entry, Profile, Status

COURSES = (
    ("CS 124", "Introduction to Computing", "Programming fundamentals and abstraction."),
    ("CS 173", "Discrete Structures", "Mathematical reasoning: sets, proofs, and graphs."),
    ("CS 225", "Algorithms", "Algorithm design and data structures."),
    ("CS 241", "System Programming", "Machine-level programming, memory, and concurrency."),
    ("MATH 221", "Linear Algebra", "Vectors, matrices, and linear transformations."),
)


def seed(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    for code, title, description in COURSES:
        subject, number = code.split()
        conn.execute(
            "INSERT INTO courses (code, subject, number, title, credits_min,"
            " credits_max, level, description, gen_ed, prereq_text)"
            " VALUES (?, ?, ?, ?, 3, 4, 2, ?, '[]', '')",
            (code, subject, number, title, description),
        )
    conn.commit()
    return conn, QdrantClient(":memory:")


def profile(interests="", completed=()):
    return Profile(
        entries=tuple(Entry(code, Status.COMPLETED) for code in completed),
        interests=interests,
        credits_min=12,
        credits_max=18,
        target_term="2027 spring",
    )


def test_course_text_includes_code_title_and_description():
    text = course_text(
        SimpleNamespace(
            code="CS 173", title="Discrete Structures", description="Sets and proofs."
        )
    )
    assert text.startswith("CS 173 Discrete Structures.")
    assert "Sets and proofs." in text


def test_course_vectors_reads_back_the_stored_vectors(tmp_path):
    conn, qdrant = seed(tmp_path)
    build_index(conn, qdrant)
    vectors = course_vectors(qdrant)
    assert set(vectors) == {code for code, _, _ in COURSES}
    assert all(len(vector) == 384 for vector in vectors.values())


def test_reciprocal_rank_fusion_merges_both_lists():
    # a course ranked well by only one retriever should still surface
    dense = ["A", "B", "C"]
    lexical = ["C", "D", "E"]
    fused = reciprocal_rank_fusion(dense, lexical)
    assert fused[0] == "C"  # top of both
    assert set(fused) == {"A", "B", "C", "D", "E"}


def test_taken_courses_are_excluded_from_results(tmp_path):
    conn, qdrant = seed(tmp_path)
    build_index(conn, qdrant)
    hits = hybrid_search(
        qdrant, conn, "databases", taken=frozenset({"CS 225"}), limit=10
    )
    assert "CS 225" not in {h.code for h in hits}


def test_empty_interests_still_returns_results(tmp_path):
    # Review Focus 4: no interests statement must not yield nothing
    conn, qdrant = seed(tmp_path)
    build_index(conn, qdrant)
    hits = hybrid_search(qdrant, conn, "", taken=frozenset(), limit=10)
    assert len(hits) == len(COURSES)


def test_query_folds_in_the_taken_set_as_a_centroid(tmp_path):
    # "I've done these things" should pull similar things with no interests text
    conn, qdrant = seed(tmp_path)
    build_index(conn, qdrant)
    taken = ("CS 124", "CS 173")
    lexical, dense = build_query(profile(interests="", completed=taken), conn, qdrant)
    assert lexical == ""
    assert len(dense) == crsrec.config.EMBED_DIM
    hits = hybrid_search(qdrant, conn, "", taken=frozenset(taken), limit=20)
    assert hits
    assert all(h.code not in taken for h in hits)


def test_lexical_leg_surfaces_keyword_matches(tmp_path):
    conn, qdrant = seed(tmp_path)
    build_index(conn, qdrant)
    hits = hybrid_search(qdrant, conn, "proofs", taken=frozenset(), limit=5)
    hit = next(h for h in hits if h.code == "CS 173")
    assert hit.lexical_rank == 1


def test_build_index_is_idempotent(tmp_path):
    conn, qdrant = seed(tmp_path)
    first = build_index(conn, qdrant)
    second = build_index(conn, qdrant)
    assert first == second == len(COURSES)
    assert qdrant.count(collection_name=COLLECTION).count == len(COURSES)