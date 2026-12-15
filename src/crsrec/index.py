"""Embedding index and hybrid retrieval.

Two retrievers, one fused answer:

- a dense leg over Qdrant local mode holding fastembed vectors
  (``BAAI/bge-small-en-v1.5``, 384-dim, CPU ONNX — the LLM server has no
  embeddings endpoint);
- a lexical leg over an SQLite FTS5 table on title + description.

The collection name carries the model's slug and the dimension, so a model
change forces a rebuild instead of silently mixing vector spaces. The legs
are fused with reciprocal rank fusion (k=60). An empty query falls back to
lexical-only ordering rather than returning nothing, and the taken set is
pushed down into both legs so already-completed courses never surface.
"""

from __future__ import annotations

import re
import sqlite3
import uuid
from dataclasses import dataclass

from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    VectorParams,
)

from . import config
from .profile import Profile

# k from the standard reciprocal-rank-fusion paper; large enough to soften a
# single retriever's top ranks, small enough that agreement still dominates.
_RRF_K = 60

_SANITISE = re.compile(r"[^A-Za-z0-9]+")


def collection_name() -> str:
    slug = _SANITISE.sub("_", config.EMBED_MODEL).strip("_").lower()
    return f"courses_{slug}_{config.EMBED_DIM}"


COLLECTION = collection_name()

_EMBEDDER = None


def _embedder():
    """Lazy fastembed singleton; the model is cached on disk after first use."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from fastembed import TextEmbedding

        _EMBEDDER = TextEmbedding(config.EMBED_MODEL)
    return _EMBEDDER


def _embed(texts: list[str]) -> list[list[float]]:
    return [list(vector) for vector in _embedder().embed(texts)]


def embed(texts: list[str]) -> list[list[float]]:
    """Public wrapper over the lazy fastembed singleton (plan.py scoring)."""
    return _embed(texts)


def _field(course, name: str):
    """Read a field from a sqlite3.Row/mapping or an attribute-bearing object."""
    if hasattr(course, name):
        return getattr(course, name)
    return course[name]


def course_text(course) -> str:
    """The string embedded for a course: ``"CS 173 Discrete Structures. <desc>"``."""
    return (
        f"{_field(course, 'code')} {_field(course, 'title')}."
        f" {_field(course, 'description') or ''}"
    ).strip()


@dataclass(frozen=True)
class Hit:
    code: str
    title: str
    description: str
    credits_min: int | None
    credits_max: int | None
    score: float
    dense_rank: int | None
    lexical_rank: int | None


def _ensure_collection(qdrant) -> None:
    if not qdrant.collection_exists(COLLECTION):
        qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(
                size=config.EMBED_DIM, distance=Distance.COSINE
            ),
        )


def _chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def build_index(conn: sqlite3.Connection, qdrant) -> int:
    """Embed and upsert every course; rebuild the FTS table. Idempotent."""
    rows = conn.execute(
        "SELECT code, subject, level, title, description FROM courses ORDER BY code"
    ).fetchall()
    _ensure_collection(qdrant)

    texts = [course_text(row) for row in rows]
    vectors = _embed(texts) if texts else []
    points = [
        PointStruct(
            # UUID object: qdrant accepts it and canonicalises to a UUID string;
            # the raw 128-bit .int overflows its unsigned-64 id range.
            id=uuid.uuid5(uuid.NAMESPACE_URL, row["code"]),
            vector=vector,
            payload={
                "code": row["code"],
                "subject": row["subject"],
                "level": row["level"],
            },
        )
        for row, vector in zip(rows, vectors)
    ]
    for chunk in _chunks(points, 64):
        qdrant.upsert(collection_name=COLLECTION, points=chunk)

    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS course_fts"
        " USING fts5(title, body, code UNINDEXED)"
    )
    conn.execute("DELETE FROM course_fts")
    conn.executemany(
        "INSERT INTO course_fts (title, body, code) VALUES (?, ?, ?)",
        [
            (row["title"], row["description"] or "", row["code"])
            for row in rows
        ],
    )
    conn.commit()
    return len(rows)


def build_query(
    profile: Profile, conn: sqlite3.Connection, qdrant
) -> tuple[str, list[float]]:
    """``(lexical_text, dense_vector)`` for a profile.

    The dense vector folds the interests statement together with the mean of
    the taken courses' embeddings, so a student with no interests text still
    retrieves along the axis of what they have already done.
    """
    interests = profile.interests.strip()
    texts: list[str] = []
    if interests:
        texts.append(interests)
    for entry in profile.entries:
        row = conn.execute(
            "SELECT code, title, description FROM courses WHERE code = ?",
            (entry.code,),
        ).fetchone()
        if row is not None:
            texts.append(course_text(row))

    if not texts:
        return interests, [0.0] * config.EMBED_DIM
    vectors = _embed(texts)
    dense = [
        sum(column) / len(vectors) for column in zip(*vectors)
    ]
    return interests, dense


def reciprocal_rank_fusion(
    dense: list[str], lexical: list[str], k: int = _RRF_K
) -> list[str]:
    """Fuse two ranked code lists; agreement across retrievers wins."""
    scores = _rrf_scores(dense, lexical, k)
    first_seen: dict[str, int] = {}
    for listing in (dense, lexical):
        for code in listing:
            first_seen.setdefault(code, len(first_seen))
    return sorted(scores, key=lambda code: (-scores[code], first_seen[code]))


def _rrf_scores(
    dense: list[str], lexical: list[str], k: int = _RRF_K
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for listing in (dense, lexical):
        for rank, code in enumerate(listing, start=1):
            scores[code] = scores.get(code, 0.0) + 1.0 / (k + rank)
    return scores


def _dense_codes(qdrant, taken: frozenset[str], vector: list[float] | None, limit: int) -> list[str]:
    if vector is None or not qdrant.collection_exists(COLLECTION):
        return []
    query_filter = None
    if taken:
        query_filter = Filter(
            must_not=[
                FieldCondition(key="code", match=MatchAny(any=sorted(taken)))
            ]
        )
    result = qdrant.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=limit,
        query_filter=query_filter,
    )
    return [point.payload["code"] for point in result.points]


def _lexical_codes(conn: sqlite3.Connection, query: str) -> list[str]:
    query = query.strip()
    if not query:
        # empty query: lexical-only ordering over the whole catalog
        return [
            row["code"]
            for row in conn.execute(
                "SELECT code FROM courses ORDER BY subject, number"
            )
        ]
    try:
        rows = conn.execute(
            "SELECT code FROM course_fts WHERE course_fts MATCH ? ORDER BY rank",
            (query,),
        ).fetchall()
    except sqlite3.OperationalError:
        return []  # a query FTS cannot parse degrades to the dense leg alone
    return [row["code"] for row in rows]


def course_vectors(qdrant) -> dict[str, list[float]]:
    """Stored course vectors keyed by code, read straight from the collection.

    Re-embedding the catalog on every request cost a minute-plus; the index
    already holds one vector per course. A missing or unreadable collection
    yields {} so callers fall back to embedding.
    """
    vectors: dict[str, list[float]] = {}
    try:
        offset = None
        while True:
            points, offset = qdrant.scroll(
                collection_name=collection_name(),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for point in points:
                vectors[point.payload["code"]] = point.vector
            if offset is None:
                break
    except Exception:  # missing/corrupt collection: fall back to embedding
        return {}
    return vectors


def hybrid_search(
    qdrant,
    conn: sqlite3.Connection,
    query: str,
    taken: frozenset[str],
    limit: int,
    vector: list[float] | None = None,
) -> list[Hit]:
    """Fused dense + lexical search, excluding the taken set."""
    if vector is None and query.strip():
        vector = _embed([query.strip()])[0]
    dense_list = _dense_codes(qdrant, taken, vector, limit)
    lexical_list = _lexical_codes(conn, query)

    scores = _rrf_scores(dense_list, lexical_list)
    dense_rank = {code: rank for rank, code in enumerate(dense_list, start=1)}
    lexical_rank = {code: rank for rank, code in enumerate(lexical_list, start=1)}

    hits: list[Hit] = []
    for code in reciprocal_rank_fusion(dense_list, lexical_list):
        if len(hits) == limit:
            break
        if code in taken:
            continue
        row = conn.execute(
            "SELECT code, title, description, credits_min, credits_max"
            " FROM courses WHERE code = ?",
            (code,),
        ).fetchone()
        if row is None:
            continue
        hits.append(
            Hit(
                code=row["code"],
                title=row["title"],
                description=row["description"] or "",
                credits_min=row["credits_min"],
                credits_max=row["credits_max"],
                score=scores[code],
                dense_rank=dense_rank.get(code),
                lexical_rank=lexical_rank.get(code),
            )
        )
    return hits