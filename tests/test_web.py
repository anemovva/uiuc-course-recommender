import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import crsrec.cli as cli_module
import crsrec.db
import crsrec.server as server_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client():
    with TestClient(server_mod.app) as test_client:
        yield test_client


@pytest.fixture
def evaluated_client(tmp_path, monkeypatch):
    """Server client over a seeded connection for the evaluate=1 path."""
    import sqlite3

    conn = sqlite3.connect(tmp_path / "w.sqlite", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    crsrec.db.init_schema(conn)
    for code, prereq in (
        ("CS 124", ""),
        ("CS 173", "Prerequisites: CS 124"),
    ):
        subject, number = code.split()
        conn.execute(
            "INSERT INTO courses (code, subject, number, title, credits_min,"
            " credits_max, level, description, gen_ed, prereq_text)"
            " VALUES (?, ?, ?, ?, 3, 3, 2, 'desc', '[]', ?)",
            (code, subject, number, f"{code} title", prereq),
        )
    conn.execute(
        "INSERT INTO requirements (program, name, kind, hours, codes_json, comment)"
        " VALUES ('p', 'Core', 'specific', NULL, ?, NULL)",
        ('["CS 124", "CS 173"]',),
    )
    conn.execute(
        "INSERT INTO requirements (program, name, kind, hours, codes_json, comment)"
        " VALUES ('p', 'Upper division', 'prose', 40, NULL, ?)",
        ("At least 40 hours of 300-level work.",),
    )
    conn.commit()
    server_mod.app.dependency_overrides[server_mod.get_conn] = lambda: conn
    client = TestClient(server_mod.app)
    payload = {
        "entries": [{"code": "CS 124", "status": "completed"}],
        "interests": "",
        "credits_min": 12,
        "credits_max": 18,
        "target_term": "2027 spring",
        "program": "p",
    }
    client.post("/api/profile", json=payload)
    yield client
    server_mod.app.dependency_overrides.clear()


def test_page_serves_and_loads_no_external_assets(client):
    html = client.get("/").text
    assert "Profile" in html
    assert "Next semester" in html
    assert "Plan to graduation" in html
    assert "cdn." not in html
    assert "app.js" in html  # only the local bundle; no build step, no CDN


def test_assets_are_served_locally(client):
    html = client.get("/").text
    assert "style.css" in html
    assert client.get("/app.js").status_code == 200
    assert client.get("/style.css").status_code == 200
    assert "https://" not in html and "http://" not in html


def test_ingest_command_is_registered():
    from crsrec.cli import main

    assert main is not None  # smoke: module imports and exposes main


def test_ingest_cli_delegates_to_the_server_ingester(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli_module, "db", SimpleNamespace(connect=lambda path: None))
    monkeypatch.setattr(
        server_mod,
        "ingest_all",
        lambda conn, delay=1.0: calls.append(delay)
        or {
            "catalog_done": 1,
            "catalog_failed": [],
            "offerings_done": 0,
            "offerings_failed": [],
            "programs_done": 0,
            "programs_failed": [],
        },
    )
    assert cli_module.main(["ingest", "--delay", "0"]) == 0
    assert calls == [0]
    assert "catalog" in capsys.readouterr().out.lower()


def test_serve_cli_launches_uvicorn(monkeypatch):
    calls = []
    monkeypatch.setattr(cli_module.uvicorn, "run", lambda app, **kw: calls.append(kw))
    assert cli_module.main(["serve", "--port", "8123"]) == 0
    assert calls and calls[0]["port"] == 8123


def test_index_cli_builds_the_vector_index(monkeypatch, capsys):
    calls = []
    closed = []
    handle = SimpleNamespace(close=lambda: closed.append(1))
    monkeypatch.setattr(cli_module, "db", SimpleNamespace(connect=lambda path: None))
    monkeypatch.setattr(
        cli_module.index, "build_index", lambda conn, qdrant: calls.append(qdrant) or 42
    )
    monkeypatch.setattr(cli_module.server, "_qdrant", lambda: handle)
    assert cli_module.main(["index"]) == 0
    assert calls == [handle]
    # closing the client silences qdrant-client's shutdown-time __del__ warning
    assert closed == [1]
    assert "42" in capsys.readouterr().out


def test_console_script_is_registered():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    scripts = pyproject["project"].get("scripts", {})
    assert scripts.get("crsrec") == "crsrec.cli:main"


def test_requirements_evaluate_param_reports_gaps_never_completion(evaluated_client):
    sections = evaluated_client.get(
        "/api/requirements", params={"program": "p", "evaluate": 1}
    ).json()
    by_kind = {s["kind"]: s for s in sections}
    core = by_kind["specific"]
    # Task 10 semantics: a specific section is met once any of its codes is
    # satisfied; the gap still surfaces through `missing`, never as silence.
    assert core["state"] == "met"
    assert core["met"] == ["CS 124"]
    assert core["missing"] == ["CS 173"]
    prose = by_kind["prose"]
    assert prose["state"] == "advisor"
    assert prose["rule"] == "At least 40 hours of 300-level work."