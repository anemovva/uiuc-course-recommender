import sqlite3

import pytest
from fastapi.testclient import TestClient

import crsrec.db
import crsrec.server as server_mod
from crsrec.pipeline import recommend as recommend_module

COURSES = {
    "CS 124": (1, 3, ""),
    "CS 173": (2, 3, "Prerequisites: CS 124"),
    "CS 225": (2, 4, "Prerequisites: CS 173"),
}
PROGRAM = "engineering/computer-science-bs"


@pytest.fixture
def conn(tmp_path):
    # TestClient serves from another thread; per-request connections in the
    # app are created on their own request thread, so only the fixture's
    # shared connection needs the cross-thread guard lifted.
    conn = sqlite3.connect(tmp_path / "s.sqlite", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    crsrec.db.init_schema(conn)
    for code, (level, credits, prereq) in COURSES.items():
        subject, number = code.split()
        conn.execute(
            "INSERT INTO courses (code, subject, number, title, credits_min,"
            " credits_max, level, description, gen_ed, prereq_text)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, 'desc', '[]', ?)",
            (code, subject, number, f"{code} title", credits, credits, level, prereq),
        )
    for code in ("CS 173", "CS 225"):
        conn.execute(
            "INSERT INTO offerings (course, year, term) VALUES (?, 2027, 'spring')",
            (code,),
        )
    conn.execute(
        "INSERT INTO prereq_notes (course, note) VALUES (?, ?)",
        ("CS 225", "consent of instructor"),
    )
    conn.execute(
        "INSERT INTO programs (code, name, school, total_hours) VALUES (?, ?, ?, 122)",
        (PROGRAM, "CS BS", "eng"),
    )
    conn.execute(
        "INSERT INTO requirements (program, name, kind, hours, codes_json, comment)"
        " VALUES (?, 'Core', 'specific', NULL, ?, NULL)",
        (PROGRAM, '["CS 173", "CS 225"]'),
    )
    conn.execute(
        "INSERT INTO requirements (program, name, kind, hours, codes_json, comment)"
        " VALUES (?, 'Upper division', 'prose', 40, NULL, ?)",
        (PROGRAM, "At least 40 hours of 300-level work."),
    )
    conn.commit()
    return conn


@pytest.fixture
def client(conn, monkeypatch):
    server_mod.app.dependency_overrides[server_mod.get_conn] = lambda: conn
    monkeypatch.setattr(server_mod, "_qdrant", lambda: None)
    with TestClient(server_mod.app) as test_client:
        yield test_client
    server_mod.app.dependency_overrides.clear()


VALID_PROFILE = {
    "entries": [{"code": "CS 124", "status": "completed"}],
    "interests": "systems",
    "credits_min": 12,
    "credits_max": 18,
    "target_term": "2027 spring",
    "allow_summer": False,
    "allow_winter": False,
    "program": None,
}


def stub_pipeline(monkeypatch):
    """No embeddings, no LLM: the server test exercises HTTP, not models."""
    monkeypatch.setattr(
        recommend_module,
        "retrieve_candidates",
        lambda profile, conn, qdrant, limit, satisfied: [
            {
                "code": code,
                "title": f"{code} title",
                "description": "desc",
                "credits_min": credits,
                "credits_max": credits,
                "gen_ed": "[]",
            }
            for code, (_level, credits, _prereq) in COURSES.items()
            if code not in satisfied
        ],
    )
    monkeypatch.setattr(
        recommend_module,
        "rank_candidates",
        lambda candidates: [(c["code"], "stub reason") for c in candidates],
    )


def test_profile_roundtrip(client):
    r = client.post("/api/profile", json=VALID_PROFILE)
    assert r.status_code == 200
    assert client.get("/api/profile").json()["interests"] == "systems"


def test_unknown_course_code_is_rejected_not_silently_dropped(client):
    payload = dict(VALID_PROFILE, entries=[{"code": "FAKE 999", "status": "completed"}])
    r = client.post("/api/profile", json=payload)
    assert r.status_code == 422
    # nothing was saved: a rejected typo must not corrupt later evaluation
    assert client.get("/api/profile").status_code == 404


def test_no_endpoint_returns_vectors(client, monkeypatch):
    client.post("/api/profile", json=VALID_PROFILE)
    stub_pipeline(monkeypatch)
    bodies = [
        client.get("/api/courses/CS 173").text,
        client.post("/api/recommend", json={}).text,
        client.post("/api/plan", json={}).text,
    ]
    for body in bodies:
        assert "vector" not in body.lower()
        assert "embedding" not in body.lower()


def test_summer_and_winter_default_to_off(client):
    payload = {
        "entries": [],
        "interests": "",
        "credits_min": 12,
        "credits_max": 18,
        "target_term": "2027 spring",
        "program": None,
    }
    p = client.post("/api/profile", json=payload).json()
    assert p["allow_summer"] is False and p["allow_winter"] is False


def test_root_serves_the_single_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_programs_and_requirements_endpoints(client):
    programs = client.get("/api/programs").json()
    assert any(p["code"] == PROGRAM for p in programs)
    sections = client.get("/api/requirements", params={"program": PROGRAM}).json()
    kinds = {s["kind"] for s in sections}
    assert kinds == {"specific", "prose"}
    prose = next(s for s in sections if s["kind"] == "prose")
    # prose is stored verbatim and surfaced, never evaluated
    assert prose["comment"] == "At least 40 hours of 300-level work."


def test_course_endpoint_surfaces_notes_and_404s(client):
    course = client.get("/api/courses/CS 225").json()
    assert course["credits_min"] == 4
    assert course["prereq_notes"] == ["consent of instructor"]
    assert client.get("/api/courses/FAKE 999").status_code == 404


def test_recommend_and_plan_use_the_saved_profile(client, monkeypatch):
    client.post("/api/profile", json=VALID_PROFILE)
    stub_pipeline(monkeypatch)
    rec = client.post("/api/recommend", json={})
    assert rec.status_code == 200
    body = rec.json()
    assert body["picks"] and body["total_credits_min"] > 0
    assert all("reason" in pick for pick in body["picks"])
    plan = client.post("/api/plan", json={})
    assert plan.status_code == 200
    plan_body = plan.json()
    assert plan_body["required_hours"] == 120  # no program selected
    assert plan_body["assumed_hours_floor"] is True
    assert plan_body["arithmetic"] and plan_body["graph_constrained"]


def test_recommend_without_a_profile_is_not_a_crash(client):
    assert client.post("/api/recommend", json={}).status_code == 409
    assert client.post("/api/plan", json={}).status_code == 409


def test_ingest_endpoint_delegates_to_the_ingester(client, monkeypatch):
    calls = []
    monkeypatch.setattr(
        server_mod, "ingest_all", lambda conn, delay=1.0: calls.append(delay)
    )
    r = client.post("/api/ingest", json={"delay": 0})
    assert r.status_code == 200
    assert calls == [0]