# UIUC Course Recommender Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A localhost web app that ingests the full UIUC catalog, builds a prerequisite graph, and recommends next-semester courses plus a tentative plan to graduation using local embeddings and a local LLM.

**Architecture:** A one-command ingester scrapes `catalog.illinois.edu` (courses, prerequisites, degree requirements) and `courses.illinois.edu` (term offerings) into SQLite, caching raw HTML to disk. Courses are embedded with a CPU ONNX model into Qdrant local mode alongside an SQLite FTS5 index; retrieval fuses both. A LangGraph pipeline retrieves, filters by prereq satisfaction, has the LLM rank, and loops until the credit target is met. A separate deterministic planner fills semesters to a computed graduation date. FastAPI serves a single vanilla-JS page; all computation stays server-side.

**Tech Stack:** Python 3.12, uv, FastAPI, Uvicorn, SQLite (FTS5), Qdrant local mode, fastembed (`BAAI/bge-small-en-v1.5`), LangGraph, httpx, pytest.

**Spec:** `docs/superpowers/specs/2026-12-21-uiuc-course-recommender-design.md`

## Global Constraints

- Python 3.12. Dependencies via `uv` only — no system pip, no `pip install`.
- LLM endpoint: `http://0.0.0.0:9931/v1/chat/completions`, model `Qwen4-35B-A3B-exl3`. Read the answer from `choices[0].message.content`. **Never** pass `enable_thinking: false` — it nulls `content` and moves the answer into `reasoning_content`. Ignore `reasoning_content`.
- The LLM server has **no** embeddings endpoint (`/v1/embeddings` → 503). All embeddings come from fastembed.
- Embedding model: `BAAI/bge-small-en-v1.5`, 384-dim, CPU ONNX via fastembed.
- Credit target default 12–18, user-adjustable.
- Summer and winter are opt-in toggles, **off by default**. Winter placements capped at one course per term.
- Three course states only: `completed`, `in_progress`, `transfer`. Transfer is a UIUC code the student says it replaces.
- Prerequisite expressions are AND-of-ORs. Unparseable constraints become display notes, never silent satisfactions.
- Requirement tracking is advisory: surface gaps, never declare completion. Prose rules are never evaluated.
- No endpoint returns vectors, embeddings, or bulk course dumps.
- Scrapers must send a browser User-Agent and treat HTTP 404/429/5xx as retryable — the catalog returns 404 under load for pages that return 200 when fetched individually.
- Tests never touch the network. Parsers take HTML strings or local fixture paths.

**Fixtures already in `tests/fixtures/`:** `catalog_cs.html` (161 courses), `catalog_ece.html` (205), `program_cs_bs.html` (CS BS degree page), `schedule_cs_fall2025.html` (90 offerings), `terms_cs173.html` (term history).

## Review Focus

Input classes the spec implies whose failure would silently produce wrong advice. Each gets a test in the task that owns the code.

1. **Credit values that are ranges.** The catalog writes "3 or 4 Hours", "2 to 4 Hours", "0 to 4 Hours" — 55 of 161 CS courses are "3 or 4". Treating these as 3 miscounts every credit budget. *Tested in Task 2.*
2. **Prereq strings the parser cannot resolve** — "consent of instructor", "restricted to X majors". Must surface as a visible note, never count as satisfied. *Tested in Task 3.*
3. **Courses absent from every crawled term.** Distinct from "rarely offered"; the planner must not read missing data as "never offered". *Tested in Task 6.*
4. **An empty or vague interests statement.** Recommendations must still work, driven by prereqs and the taken set alone. *Tested in Task 13.*
5. **The LLM returning malformed JSON or inventing course codes.** Must be rejected wholesale and retried, never partially applied. *Tested in Task 11.*

---

### Task 1: Project scaffold, config, and schema

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/crsrec/__init__.py`, `src/crsrec/config.py`, `src/crsrec/db.py`, `tests/test_config.py`, `tests/test_db.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `config.py`: `DATA_DIR: Path`, `DB_PATH: Path`, `QDRANT_PATH: Path`, `CACHE_DIR: Path`, `LLM_BASE_URL: str`, `LLM_MODEL: str`, `EMBED_MODEL: str`, `DEFAULT_CREDITS_MIN: int = 12`, `DEFAULT_CREDITS_MAX: int = 18`, `RERANK_CANDIDATES: int = 60`, `USER_AGENT: str`
  - `db.py`: `connect(path: Path | None = None) -> sqlite3.Connection` (row factory `sqlite3.Row`, foreign keys on), `init_schema(conn) -> None`
  - Tables: `courses`, `prereq_edges`, `prereq_expr`, `prereq_notes`, `offerings`, `programs`, `requirements`, `profile`, `profile_courses`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_db.py
def test_schema_is_idempotent(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite")
    crsrec.db.init_schema(conn)
    crsrec.db.init_schema(conn)          # second call must not raise
    names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"courses", "prereq_edges", "prereq_expr", "prereq_notes", "offerings",
            "programs", "requirements", "profile", "profile_courses"} <= names

def test_courses_stores_credit_range(tmp_path):
    conn = crsrec.db.connect(tmp_path / "t.sqlite"); crsrec.db.init_schema(conn)
    conn.execute("INSERT INTO courses (code,subject,number,title,credits_min,credits_max,"
                 "level,description,gen_ed,prereq_text) VALUES (?,?,?,?,?,?,?,?,?,?)",
                 ("CS 173","CS","173","Discrete Structures",3,4,173,"desc","QR","prereq"))
    row = conn.execute("SELECT credits_min,credits_max FROM courses WHERE code='CS 173'").fetchone()
    assert (row["credits_min"], row["credits_max"]) == (3, 4)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_db.py -v`
Expected: FAIL — `ModuleNotFoundError: No named module 'crsrec'`

- [ ] **Step 3: Create the uv project**

`uv init --lib --python 3.12` then rewrite `pyproject.toml` rather than appending. Add runtime deps `fastapi`, `uvicorn[standard]`, `httpx`, `fastembed`, `qdrant-client`, `langgraph`, `numpy`; dev dep `pytest`. Set `[tool.pytest.ini_options] pythonpath = ["src"]`. `.gitignore` must exclude `data/`, `.venv/`, `__pycache__/`.

- [ ] **Step 4: Implement `config.py` and `db.py`**

`connect()` creates parent dirs and sets `row_factory = sqlite3.Row` and `PRAGMA foreign_keys=ON`. `init_schema()` uses `CREATE TABLE IF NOT EXISTS` for every table. `courses` has `code TEXT PRIMARY KEY`, `credits_min INT`, `credits_max INT` (separate columns — see Review Focus 1), `level INT`, `gen_ed TEXT` (JSON array), `prereq_text TEXT`. `prereq_expr(course, expression_json TEXT, kind TEXT NOT NULL DEFAULT 'required')` — the kind belongs to the whole expression, so it lives here rather than only on the flattened edges. `prereq_edges(course, depends_on, kind)` is the flattened inverse used by `unblocks`; both are written from the same parse. `prereq_notes` holds unparseable constraint text per course.

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_db.py tests/test_config.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock .gitignore src tests/test_db.py tests/test_config.py
git commit -m "scaffold uv project with config and sqlite schema"
```

---

### Task 2: Catalog course parser

**Files:**
- Create: `src/crsrec/ingest/__init__.py`, `src/crsrec/ingest/catalog.py`, `tests/test_catalog.py`

**Interfaces:**
- Consumes: Task 1 schema
- Produces:
  - `catalog.py`: `@dataclass(frozen=True) class RawCourse: code, subject, number, title, credits_min, credits_max, level, description, gen_ed: tuple[str,...], prereq_text: str`
  - `parse_subject_page(html: str, subject: str) -> list[RawCourse]`
  - `parse_credits(text: str) -> tuple[int, int]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_catalog.py
FIX = Path("tests/fixtures/catalog_cs.html").read_text()

def test_parses_every_cs_course():
    courses = parse_subject_page(FIX, "CS")
    assert len(courses) == 161
    assert {c.code for c in courses} >= {"CS 124", "CS 173", "CS 225", "CS 422"}

def test_credit_ranges_are_preserved_not_flattened():
    by = {c.code: c for c in parse_subject_page(FIX, "CS")}
    assert by["CS 173"].credits_min == by["CS 173"].credits_max == 3
    ranged = [c for c in parse_subject_page(FIX, "CS") if c.credits_min != c.credits_max]
    assert ranged, "CS has '3 or 4 Hours' courses; a parser flattening them would find none"

def test_parse_credits_handles_catalog_phrasing():
    assert parse_credits("3 Hours.") == (3, 3)
    assert parse_credits("4 Hours.") == (4, 4)
    assert parse_credits("3 or 4 Hours.") == (3, 4)
    assert parse_credits("2 to 4 Hours.") == (2, 4)
    assert parse_credits("0 to 4 Hours.") == (0, 4)

def test_extracts_description_and_prereq_text():
    by = {c.code: c for c in parse_subject_page(FIX, "CS")}
    assert "Discrete mathematical structures" in by["CS 173"].description
    assert "CS 124" in by["CS 173"].prereq_text
    assert "MATH 220" in by["CS 173"].prereq_text

def test_strips_gen_ed_boilerplate_from_description():
    # "This course satisfies the General Education Criteria for:" is a tag, not prose
    by = {c.code: c for c in parse_subject_page(FIX, "CS")}
    tagged = [c for c in parse_subject_page(FIX, "CS") if c.gen_ed]
    assert tagged and all("General Education Criteria" not in c.description for c in tagged)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_catalog.py -v`
Expected: FAIL — `ModuleNotFoundError: No named module 'crsrec.ingest'`

- [ ] **Step 3: Implement the parser**

Split on `<div class="courseblock">`. Title block is `courseblocktitle`; description is `courseblockdesc`. Decode HTML entities and normalise `\xa0` and `&#8194;` to spaces. Pull credit text from the title via `parse_credits`. Lift GenEd criteria from the trailing "This course satisfies the General Education Criteria for:" list into `gen_ed` and cut that sentence from `description`. Prereq text is the description with tags stripped, keeping the "Prerequisite:" sentence. Use `re`, not a full HTML parser — the markup is stable and `re` keeps the dependency surface small.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_catalog.py -v`
Expected: PASS, 161 courses from the CS fixture

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/ingest/catalog.py tests/test_catalog.py
git commit -m "parse catalog subject pages into course rows"
```

---

### Task 3: Prerequisite parser

**Files:**
- Create: `src/crsrec/ingest/prereqs.py`, `tests/test_prereqs.py`

**Interfaces:**
- Consumes: nothing (pure function)
- Produces:
  - `AndOfOrs = tuple[tuple[str, ...], ...]` — outer AND, inner OR
  - `parse_prereq(text: str) -> tuple[AndOfOrs, list[str]]` — returns `(expression, notes)`; notes are unparseable constraints
  - `corequisite_codes(text: str) -> tuple[str, ...]` — codes named under a `Corequisite:` sentence, kept separate from prerequisites

- [ ] **Step 1: Write the failing test**

These are real catalog strings captured during recon, not invented examples.

```python
# tests/test_prereqs.py
from crsrec.ingest.prereqs import parse_prereq

def test_single_prereq():
    expr, notes = parse_prereq("Prerequisite: CS 124 or CS 125.")
    assert expr == (("CS 124", "CS 125"),)

def test_semicolon_is_and_one_of_is_or():
    expr, _ = parse_prereq("Prerequisite: One of CS 124 , CS 125 , ECE 220 ; one of MATH 220 , MATH 221")
    assert expr == (("CS 124", "CS 125", "ECE 220"), ("MATH 220", "MATH 221"))

def test_or_chain():
    expr, _ = parse_prereq("Prerequisite: One of MATH 220 or MATH 221 or MATH 231 or MATH 241")
    assert expr == (("MATH 220", "MATH 221", "MATH 231", "MATH 241"),)

def test_mixed_or_and_semicolon():
    expr, _ = parse_prereq("Prerequisite: CS 126 or CS 128 or ECE 220 ; One of CS 173 , CS 413 , MATH 213 , MATH 314")
    assert expr == (("CS 126", "CS 128", "ECE 220"), ("CS 173", "CS 413", "MATH 213", "MATH 314"))

def test_consent_of_instructor_is_a_note_not_an_edge():
    expr, notes = parse_prereq("Prerequisite: Current enrollment in the iCAN program or consent of instructor")
    assert expr == ()
    assert notes and any("consent" in n.lower() for n in notes)

def test_major_restriction_is_a_note_not_an_edge():
    expr, notes = parse_prereq("Prerequisite: Restricted to Computer Engineering or Electrical Engineering majors")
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_prereqs.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement the parser**

Isolate the sentence beginning `Prerequisite:`/`Corequisite:`. Split on `;` into clauses. In each clause, if it opens with "One of" or contains ` or `, treat the comma/or-separated course codes as one disjunction; otherwise the clause is a single-term disjunction. Collect course codes with `\b([A-Z]{2,5})\s?(\d{3})\b`, normalising to `"SUBJ NUM"`. If a clause yields no course codes, push its cleaned text to `notes` instead of discarding it. A clause containing "consent of", "restricted to", or "admission to" is always a note. `corequisite_codes` reads only the `Corequisite:` sentence and returns bare codes.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_prereqs.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/ingest/prereqs.py tests/test_prereqs.py
git commit -m "parse prerequisite prose into AND-of-ORs with unparseable notes"
```

---

### Task 4: Prereq satisfaction over a profile

**Files:**
- Create: `src/crsrec/graph.py`, `tests/test_graph.py`

**Interfaces:**
- Consumes: `AndOfOrs` from Task 3
- Produces:
  - `satisfies(expr: AndOfOrs, taken: frozenset[str]) -> bool`
  - `satisfied(expr: AndOfOrs, taken: frozenset[str], coreq_codes: frozenset[str]) -> bool` — same-semester corequisites count as satisfied
  - `unblocks(course: str, edges: dict[str, AndOfOrs]) -> int` — how many other courses this one appears as an alternative for
  - `load_edges(conn) -> dict[str, AndOfOrs]` — reads `prereq_expr`, tagging each entry with its `kind`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_graph.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_graph.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

`satisfies` returns True for the empty expression and otherwise requires every clause to contain at least one taken code. `unblocks` scans every edge's alternatives and counts courses referencing the candidate.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_graph.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/graph.py tests/test_graph.py
git commit -m "evaluate prereq expressions and count unblocking power"
```

---

### Task 5: HTTP fetch layer with retry and disk cache

**Files:**
- Create: `src/crsrec/fetch.py`, `tests/test_fetch.py`

**Interfaces:**
- Consumes: `config.CACHE_DIR`, `config.USER_AGENT`
- Produces: `fetch(url: str, *, retries: int = 3) -> str` — returns cached body on a hit; on 404/429/5xx retries with exponential backoff then raises `FetchError`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_fetch.py
def test_cache_hit_avoids_second_request(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(crsrec.fetch, "_get", lambda url: (calls.append(url), "<html>")[1])
    monkeypatch.setattr(crsrec.fetch, "CACHE_DIR", tmp_path)
    assert fetch("https://example.test/a") == "<html>"
    assert fetch("https://example.test/a") == "<html>"
    assert len(calls) == 1

def test_404_is_retried_not_returned(monkeypatch, tmp_path):
    # the catalog answers 404 under load for pages that are really 200
    seq = iter([404, 404, 200])
    monkeypatch.setattr(crsrec.fetch, "_get_status", lambda url: next(seq))
    monkeypatch.setattr(crsrec.fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(crsrec.fetch.time, "sleep", lambda s: None)
    assert fetch("https://example.test/b")

def test_persistent_failure_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(crsrec.fetch, "_get_status", lambda url: 503)
    monkeypatch.setattr(crsrec.fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(crsrec.fetch.time, "sleep", lambda s: None)
    with pytest.raises(crsrec.fetch.FetchError):
        fetch("https://example.test/c")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_fetch.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

Cache key is a sha256 of the URL, stored under `CACHE_DIR` with the raw bytes. `_get`/`_get_status` are module-level indirections so tests can monkeypatch them. Send `USER_AGENT` on every request. Backoff 1s, 2s, 4s.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_fetch.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/fetch.py tests/test_fetch.py
git commit -m "add retrying http fetch with disk cache"
```

---

### Task 6: Offerings ingest and term frequency

**Files:**
- Create: `src/crsrec/ingest/offerings.py`, `tests/test_offerings.py`

**Interfaces:**
- Consumes: `fetch.fetch`, Task 1 schema
- Produces:
  - `parse_term_page(html: str, term: str) -> list[str]` — course codes offered
  - `record_offerings(conn, course: str, term: str) -> None`
  - `term_frequency(conn, course: str) -> dict[str, int]` — season → count, over all observed terms
  - `has_offering_data(conn, course: str) -> bool`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_offerings.py
FIX = Path("tests/fixtures/schedule_cs_fall2025.html").read_text()

def test_parses_offered_courses():
    codes = parse_term_page(FIX, "2025 fall")
    assert len(codes) == 90
    assert {"CS 100", "CS 173", "CS 225"} <= set(codes)

def test_missing_data_differs_from_never_offered(tmp_path):
    # Review Focus 3: absent from the crawl is not the same as never offered
    conn = crsrec.db.connect(tmp_path / "t.sqlite"); crsrec.db.init_schema(conn)
    record_offerings(conn, "CS 173", "2025 fall")
    record_offerings(conn, "CS 173", "2026 spring")
    assert term_frequency(conn, "CS 173") == {"fall": 1, "spring": 1}
    assert term_frequency(conn, "CS 999") == {}
    assert has_offering_data(conn, "CS 999") is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_offerings.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

Parse `<td class="dt-body-left">CS 100</td>` paired with the following `<a href="/schedule/<term>/<subj>/<num>">`. `has_offering_data` distinguishes "we never crawled this" from "crawled, not offered" by checking whether the course appears in `offerings` at all.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_offerings.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/ingest/offerings.py tests/test_offerings.py
git commit -m "ingest term offerings and derive per-season frequency"
```

---

### Task 7: Degree program and requirement parser

**Files:**
- Create: `src/crsrec/ingest/programs.py`, `tests/test_programs.py`

**Interfaces:**
- Consumes: `fetch.fetch`, Task 1 schema
- Produces:
  - `parse_program_page(html: str) -> ProgramMeta` with `min_hours: int`, `upper_div_min: int`, `sections: list[Section]`
  - `Section` has `name: str`, `kind: "specific"|"minimum_count"|"prose"`, `hours: int|None`, `codes: tuple[str,...]`, `text: str`
- [ ] **Step 1: Write the failing test**

```python
# tests/test_programs.py
FIX = Path("tests/fixtures/program_cs_bs.html").read_text()

def test_parses_graduation_minimums():
    meta = parse_program_page(FIX)
    assert meta.min_hours == 128
    assert meta.upper_div_min == 40

def test_parses_technical_core_as_specific_courses():
    meta = parse_program_page(FIX)
    core = next(s for s in meta.sections if "Technical Core" in s.name)
    assert core.kind == "specific"
    assert {"CS 124", "CS 128", "CS 173", "CS 225", "CS 233"} <= set(core.codes)

def test_prose_sections_are_kept_verbatim_not_evaluated():
    # Free Electives carries no codes, only rules; its text must survive untouched
    meta = parse_program_page(FIX)
    free = next(s for s in meta.sections if s.name == "Free Electives")
    assert free.kind == "prose" and free.codes == ()
    assert "Free Electives" in free.text

def test_codes_plus_prose_is_minimum_count_not_prose():
    # Technical Electives has 189 codes AND a "minimum of six" rule; the rule
    # states a count, so the section is minimum_count with the codes as its pool
    meta = parse_program_page(FIX)
    te = next(s for s in meta.sections if s.name == "Technical Electives")
    assert te.kind == "minimum_count"
    assert len(te.codes) > 100
    assert "technical electives" in te.text.lower()

def test_course_codes_are_normalised_from_non_breaking_spaces():
    meta = parse_program_page(FIX)
    core = next(s for s in meta.sections if s.name == "Computer Science Technical Core")
    assert "\xa0" not in " ".join(core.codes)
    assert core.codes[0] == "CS 124"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_programs.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

Walk the page in document order. **Requirement section labels are `<p><strong>Name</strong></p>`, not `<h2>`/`<h3>`** — verified against the CS BS fixture, whose headings are "Sample Sequence" and school names, while the seven requirement labels sit in bold paragraphs immediately above each table. Associate each `<table class="sc_courselist">` with the nearest preceding bold-paragraph label. Within a table, a `td.codecol` cell containing `a.bubblelink.code` is a course; its text uses a non-breaking space (`CS\xa0124`) and must be normalised to `"CS 124"`. A `td.courselistcomment` is prose.

Classification, in this order: a section with prose comments **and** course codes is `minimum_count` — the prose states the count and the codes are the pool it is drawn from (this is Technical Electives: 189 codes plus a "minimum of six additional technical electives" rule). A section with only codes is `specific`. A section with only prose is `prose`. Pull `Minimum hours required for graduation: (\d+)` and `Minimum of (\d+) hours of upper-division`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_programs.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/ingest/programs.py tests/test_programs.py
git commit -m "parse degree program pages into requirement sections"
```

---

### Task 8: Ingest orchestration

**Files:**
- Create: `src/crsrec/ingest/run.py`, `tests/test_ingest_run.py`

**Interfaces:**
- Consumes: Tasks 2, 3, 6, 7 parsers; Task 5 fetch
- Produces:
  - `discover_subjects(*, html: str | None = None) -> list[str]` — the 195 subject slugs; `html` defaults to a fetch, and tests pass the saved fixture
  - `discover_programs(*, html: str | None = None) -> list[tuple[str, str]]` — `(school, slug)` pairs
  - `ingest_catalog(conn, subjects: list[str] | None = None) -> IngestReport`
  - `ingest_offerings(conn, terms: list[str]) -> IngestReport`
  - `ingest_programs(conn, programs: list[tuple[str, str]]) -> IngestReport`
  - `IngestReport: done: int, failed: list[str]` — `failed` names what could not be fetched, and is never empty-by-accident

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ingest_run.py
def test_discovery_reads_subjects_from_the_index_page():
    # no network: discovery parses a saved copy of the index page
    html = Path("tests/fixtures/subject_index.html").read_text()
    subjects = discover_subjects(html=html)
    assert len(subjects) == 195
    assert "cs" in subjects and "ece" in subjects

def test_a_permanently_failing_subject_is_reported_not_swallowed(monkeypatch, tmp_path):
    # the catalog 404s under load; a subject that never resolves must appear in the report
    monkeypatch.setattr(crsrec.fetch, "fetch", lambda url, **k: "<html></html>" if "ece" not in url else (_ for _ in ()).throw(crsrec.fetch.FetchError(url)))
    conn = crsrec.db.connect(tmp_path / "t.sqlite"); crsrec.db.init_schema(conn)
    report = ingest_catalog(conn, subjects=["cs", "ece"])
    assert report.done == 1
    assert report.failed == ["ece"]

def test_ingest_is_resumable(monkeypatch, tmp_path):
    # re-running must not re-fetch or duplicate; parsers change far more often than the catalog does
    ...
    assert count_courses(conn) == 161

def test_term_frequency_spans_all_terms_regardless_of_toggles(tmp_path):
    # the student's summer/winter opt-in must not hide a course's real offering pattern
    ...
    assert term_frequency(conn, "CS 173")["winter"] >= 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ingest_run.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

Serial fetch with 1s spacing between requests, per the spec's retry guidance. Discovery reads links from `catalog.illinois.edu/courses-of-instruction/` and the undergraduate program index rather than constructing slugs — guessed slugs 404. Skip a subject only after retries are exhausted, and record it in `failed`. Resumability comes from the on-disk HTML cache plus a `DELETE`-then-`INSERT` per subject inside one transaction.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ingest_run.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/ingest/run.py tests/test_ingest_run.py
git commit -m "orchestrate catalog, offerings and program ingest"
```

---

### Task 9: Profile model with three course states

**Files:**
- Create: `src/crsrec/profile.py`, `tests/test_profile.py`

**Interfaces:**
- Consumes: Task 1 schema
- Produces:
  - `Status` enum: `COMPLETED`, `IN_PROGRESS`, `TRANSFER`
  - `@dataclass Profile: entries: tuple[Entry,...], interests: str, credits_min: int, credits_max: int, target_term: str, allow_summer: bool, allow_winter: bool, program: str|None`
  - `Entry: code: str, status: Status`
  - `satisfied_codes(profile) -> frozenset[str]` — every entry regardless of status
  - `earned_hours(profile, conn) -> int` — **completed and transfer only**
  - `projected_hours(profile, conn) -> int` — earned plus in-progress
  - `load_profile(conn) -> Profile`, `save_profile(conn, profile) -> None`
  - `load_program(conn, slug: str | None) -> ProgramMeta | None` — `None` when no program is selected

- [ ] **Step 1: Write the failing test**

```python
# tests/test_profile.py
def make(tmp_path, entries):
    conn = crsrec.db.connect(tmp_path / "t.sqlite"); crsrec.db.init_schema(conn)
    for code, credits in [("CS 124",3),("CS 128",3),("MATH 221",4),("CS 225",4)]:
        subj, num = code.split()
        conn.execute("INSERT INTO courses (code,subject,number,title,credits_min,credits_max,"
                     "level,description,gen_ed,prereq_text) VALUES (?,?,?,?,?,?,0,'','')",
                     (code, subj, num, code, credits, credits))
    p = Profile(entries=tuple(Entry(c, s) for c, s in entries), interests="",
                credits_min=12, credits_max=18, target_term="2027 spring",
                allow_summer=False, allow_winter=False, program=None)
    save_profile(conn, p)
    return conn, p

def test_in_progress_satisfies_prereqs(tmp_path):
    _, p = make(tmp_path, [("CS 128", Status.IN_PROGRESS)])
    assert satisfied_codes(p) == frozenset({"CS 128"})

def test_earned_hours_excludes_in_progress(tmp_path):
    # in-progress credits are not earned until the term ends
    conn, p = make(tmp_path, [("CS 124", Status.COMPLETED), ("CS 128", Status.IN_PROGRESS)])
    assert earned_hours(p, conn) == 3
    assert projected_hours(p, conn) == 6

def test_transfer_counts_as_completed(tmp_path):
    _, p = make(tmp_path, [("MATH 221", Status.TRANSFER)])
    assert satisfied_codes(p) == frozenset({"MATH 221"})

def test_summer_and_winter_default_off():
    p = Profile(entries=(), interests="", credits_min=12, credits_max=18,
                target_term="2027 spring", allow_summer=False, allow_winter=False, program=None)
    assert not p.allow_summer and not p.allow_winter
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_profile.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

`earned_hours` sums `credits_min` over `COMPLETED` and `TRANSFER` entries; `projected_hours` adds `IN_PROGRESS`. Persist the profile as a single JSON row plus a `profile_courses` table so prereq evaluation stays a set lookup.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_profile.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/profile.py tests/test_profile.py
git commit -m "model profile with completed, in-progress and transfer states"
```

---

### Task 10: Requirement evaluation

**Files:**
- Create: `src/crsrec/requirements.py`, `tests/test_requirements.py`

**Interfaces:**
- Consumes: Task 7 `Section`, Task 9 `satisfied_codes`
- Produces:
  - `evaluate(sections: list[Section], satisfied: frozenset[str]) -> list[SectionProgress]`
  - `SectionProgress: name, kind, state ("met"|"partial"|"not_met"|"advisor"), met: tuple[str,...], missing: tuple[str,...], text: str`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_requirements.py
def specific_section_is_met_when_any_code_is_satisfied():
    s = Section(name="Core", kind="specific", hours=12, codes=("CS 124","CS 128"), text="")
    assert evaluate([s], frozenset({"CS 124"}))[0].state == "met"

def specific_section_reports_what_is_missing():
    s = Section(name="Core", kind="specific", hours=12, codes=("CS 124","CS 128"), text="")
    p = evaluate([s], frozenset())[0]
    assert p.state == "not_met" and p.missing == ("CS 124","CS 128")

def prose_sections_are_never_evaluated():
    # the spec's hard rule: guessing at prose rules is how "you're done" goes wrong
    s = Section(name="Electives", kind="prose", hours=None, codes=(),
                text="Students must take a minimum of six additional technical electives")
    p = evaluate([s], frozenset({"CS 124"}))[0]
    assert p.state == "advisor" and p.met == () and p.missing == ()

def no_section_is_ever_reported_complete_as_a_degree():
    sections = [Section(name="Core", kind="specific", hours=3, codes=("CS 124",), text="")]
    out = evaluate(sections, frozenset({"CS 124"}))
    assert out[0].state == "met"
    assert not any("degree" in (o.name or "").lower() for o in out)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_requirements.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

`specific` → met when the intersection is non-empty, partial when some but not all, not_met otherwise. `minimum_count` → met when enough codes are satisfied. `prose` → always `advisor`, carrying the verbatim text. Nothing in this module may produce a whole-degree claim.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_requirements.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/requirements.py tests/test_requirements.py
git commit -m "evaluate requirement sections without ever declaring a degree complete"
```

---

### Task 11: LLM client with bounded JSON output

**Files:**
- Create: `src/crsrec/llm.py`, `tests/test_llm.py`

**Interfaces:**
- Consumes: `config.LLM_BASE_URL`, `config.LLM_MODEL`
- Produces:
  - `chat_json(system: str, user: str, *, max_tokens: int, retries: int = 2) -> dict`
  - Raises `LLMError` on malformed JSON or a schema violation

- [ ] **Step 1: Write the failing test**

```python
# tests/test_llm.py
def test_reads_content_not_reasoning_content(monkeypatch):
    # the model emits reasoning_content alongside content; content is the answer
    monkeypatch.setattr(crsrec.llm, "_post", lambda body: {
        "choices":[{"message":{"content":'{"a":1}',"reasoning_content":"thinking..."}}]})
    assert chat_json("s","u",max_tokens=64) == {"a":1}

def test_malformed_json_is_retried_then_raises(monkeypatch):
    seq = iter([{"choices":[{"message":{"content":"not json"}}]},
                {"choices":[{"message":{"content":"still not json"}}]}])
    monkeypatch.setattr(crsrec.llm, "_post", lambda body: next(seq))
    with pytest.raises(crsrec.llm.LLMError):
        chat_json("s","u",max_tokens=64)

def test_invented_course_codes_are_rejected_wholesale(monkeypatch):
    # Review Focus 5: never partially apply a list containing a code that does not exist
    valid = {"CS 173","CS 225"}
    monkeypatch.setattr(crsrec.llm, "_post", lambda body: {
        "choices":[{"message":{"content":'{"picks":[{"code":"CS 173"},{"code":"CS 999"}]}'}}]})
    with pytest.raises(crsrec.llm.LLMError):
        chat_json("s","u",max_tokens=64, validate=lambda d: {p["code"] for p in d["picks"]} <= valid)

def test_never_sends_enable_thinking_false(monkeypatch):
    seen = {}
    monkeypatch.setattr(crsrec.llm, "_post", lambda body: (seen.update(body), {
        "choices":[{"message":{"content":"{}"}}]})[1])
    chat_json("s","u",max_tokens=64)
    assert seen.get("chat_template_kwargs", {}).get("enable_thinking") is not False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_llm.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

POST to `{LLM_BASE_URL}/v1/chat/completions` with `temperature=0` and the caller's `max_tokens`. Strip a leading ```` ```json ```` fence if present, then `json.loads`. On failure, retry with the parse error appended to the prompt; after `retries`, raise `LLMError`. The optional `validate` callable raises on a schema violation, triggering the same retry path.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_llm.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/llm.py tests/test_llm.py
git commit -m "add llm client that reads content and rejects malformed output"
```

---

### Task 12: Inferred prerequisite fallback

**Files:**
- Create: `src/crsrec/ingest/infer.py`, `tests/test_infer.py`

**Interfaces:**
- Consumes: Task 11 `chat_json`, Task 3 `parse_prereq`
- Produces:
  - `infer_prereqs(conn) -> int` — for courses whose `prereq_text` is non-empty but parsed to an empty expression, ask the LLM for an AND-of-ORs and store it with `kind='inferred'`
  - `edge_kind(conn, course: str) -> str | None` — the stored kind for a course's expression
  - `edges_for(conn, course: str) -> tuple[AndOfOrs, ...]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_infer.py
def test_only_unparsed_but_course_bearing_strings_are_inferred(monkeypatch):
    # "consent of instructor" has no course to infer; a malformed but course-bearing string does
    monkeypatch.setattr(crsrec.llm, "chat_json", lambda *a, **k: {"expression": [["CS 225"]]})
    n = infer_prereqs(conn)
    assert n == 1
    assert edge_kind(conn, "CS 233") == "inferred"

def test_inferred_edges_are_labelled_so_the_ui_can_mark_them():
    assert edge_kind(conn, "CS 233") != "required"

def test_a_bad_llm_answer_never_creates_an_edge(monkeypatch):
    monkeypatch.setattr(crsrec.llm, "chat_json", lambda *a, **k: {"expression": "nonsense"})
    assert infer_prereqs(conn) == 0
    assert edges_for(conn, "CS 233") == ()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_infer.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

Select courses with non-empty `prereq_text`, empty parsed expression, and at least one catalog course code appearing in the text. Ask for strict JSON `{"expression": [[...]]}`; validate that every code is a real course before writing. Anything that fails validation is left un-inferred and keeps its note.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_infer.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/ingest/infer.py tests/test_infer.py
git commit -m "infer unparsed prerequisite edges and label them"
```

---

### Task 13: Embedding index and hybrid retrieval

**Files:**
- Create: `src/crsrec/index.py`, `tests/test_index.py`

**Interfaces:**
- Consumes: Task 1 schema, fastembed, qdrant-client
- Produces:
  - `course_text(course) -> str` — `"CS 173 Discrete Structures. <description>"`
  - `build_index(conn, qdrant) -> int` — embeds and upserts every course, returns count
  - `build_query(profile, conn, qdrant) -> tuple[str, list[float]]` — `(lexical_text, dense_vector)`
  - `hybrid_search(qdrant, conn, query: str, taken: frozenset[str], limit: int) -> list[Hit]`
  - `Hit: code, title, description, credits_min, credits_max, score, dense_rank, lexical_rank`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_index.py
def test_course_text_includes_code_title_and_description():
    t = course_text(SimpleNamespace(code="CS 173", title="Discrete Structures",
                                    description="Sets and proofs."))
    assert t.startswith("CS 173 Discrete Structures.") and "Sets and proofs." in t

def test_reciprocal_rank_fusion_merges_both_lists():
    # a course ranked well by only one retriever should still surface
    dense  = ["A","B","C"]
    lexical= ["C","D","E"]
    fused = reciprocal_rank_fusion(dense, lexical)
    assert fused[0] == "C"                      # top of both
    assert set(fused) == {"A","B","C","D","E"}

def test_taken_courses_are_excluded_from_results(tmp_path):
    ...
    hits = hybrid_search(qdrant, conn, "databases", taken=frozenset({"CS 225"}), limit=10)
    assert "CS 225" not in {h.code for h in hits}

def test_empty_interests_still_returns_results(tmp_path):
    # Review Focus 4: no interests statement must not yield nothing
    hits = hybrid_search(qdrant, conn, "", taken=frozenset(), limit=10)
    assert len(hits) > 0

def test_query_folds_in_the_taken_set_as_a_centroid(tmp_path):
    # "I've done these things" should pull similar things even with no interests text
    _, dense = build_query(profile_with(completed=[("CS 124",), ("CS 173",)], interests=""), conn, qdrant)
    assert len(dense) == 384
    hits = hybrid_search(qdrant, conn, "", taken=frozenset({"CS 124", "CS 173"}), limit=20)
    assert hits and all(h.code not in {"CS 124", "CS 173"} for h in hits)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_index.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

Embed with `TextEmbedding(config.EMBED_MODEL)`. Store in a Qdrant collection named with the model's short name and dimension so a model change forces a rebuild rather than mixing vector spaces. Payload carries `code`, `subject`, `level`. Populate an FTS5 virtual table over title + description. Fuse with reciprocal rank fusion, k=60. An empty query falls back to lexical-only ordering rather than returning nothing.

`build_query` concatenates the interests statement with the mean of the embeddings of the taken courses, so a student with no interests text still retrieves along the axis of what they have already done. Subject affinity is the same mechanism and needs no separate term.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_index.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/index.py tests/test_index.py
git commit -m "add embedding index and hybrid retrieval"
```

---

### Task 14: Recommendation pipeline

**Files:**
- Create: `src/crsrec/pipeline/__init__.py`, `src/crsrec/pipeline/recommend.py`, `tests/test_recommend.py`

**Interfaces:**
- Consumes: Tasks 4, 9, 10, 11, 13
- Produces:
  - `recommend(profile, conn, qdrant) -> Recommendation`
  - `Recommendation: picks: tuple[Pick,...], total_credits_min, total_credits_max, notes: tuple[str,...]`
  - `Pick: code, title, credits_min, credits_max, reason, prereq_notes, requirement_section, offering_pattern, later: bool`

`later` marks a course the student should not take next term but the plan will place: retrieved and eligible, but not offered in the target term. The spec is explicit that such courses are surfaced rather than dropped.

- [ ] **Step 1: Write the failing test**

Use a stub LLM and a stub retriever so the test exercises the graph, not the model.

```python
# tests/test_recommend.py
def test_pipeline_hits_the_credit_target(monkeypatch):
    # first retrieval yields too few credits, second yields enough
    ...
    assert rec.total_credits_min >= 12

def test_pipeline_drops_below_target_when_nothing_eligible_remains(monkeypatch):
    ...
    assert rec.notes and any("could not reach" in n.lower() for n in rec.notes)

def test_every_pick_has_prereqs_satisfied_by_the_profile():
    for p in rec.picks:
        assert satisfies(edges[p.code], satisfied_codes(profile))

def test_taken_courses_never_appear():
    assert all(p.code not in satisfied_codes(profile) for p in rec.picks)

def test_unparseable_prereq_notes_are_surfaced_not_hidden():
    assert any(p.prereq_notes for p in rec.picks if p.code in tricky)

def test_unoffered_courses_are_kept_and_flagged_not_dropped():
    # spec: prefer courses offered in the target term, but never hard-drop the rest
    assert any(p.later for p in rec.picks)

def test_gened_tags_reach_the_rank_node():
    assert all("gen_ed" in payload for payload in ranked_payloads)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_recommend.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement the LangGraph**

Nodes: `load_profile` → `retrieve` → `filter` → `rank` → `budget` → (`explain` | back to `retrieve`). `filter` drops taken courses and unsatisfied prereq expressions, keeping `prereq_notes` for display; courses not offered in the target term are kept and marked `later` rather than dropped. `rank` calls the LLM for a strict-JSON selection bounded to `max_tokens` with one-sentence reasons, and receives GenEd tags as a soft signal. `budget` sums `credits_min`; under target and under three iterations, loop back to `retrieve` with a wider limit; over target, drop the lowest-ranked. `explain` attaches offering patterns and requirement sections.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_recommend.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/pipeline/ tests/test_recommend.py
git commit -m "add langgraph recommendation pipeline"
```

---

### Task 15: Graduation projection and semester planner

**Files:**
- Create: `src/crsrec/pipeline/plan.py`, `tests/test_plan.py`

**Interfaces:**
- Consumes: Tasks 4, 6, 9, 10, 13
- Produces:
  - `required_hours(profile, conn) -> int` — the program's `min_hours`, or 120 when no program is selected
  - `arithmetic_projection(profile, conn, min_hours) -> str` — term string
  - `graph_constrained_projection(profile, conn, min_hours) -> str`
  - `plan_semesters(profile, conn, qdrant, until: str) -> list[PlannedSemester]`
  - `PlannedSemester: term, picks: tuple[Pick,...], total_credits_min, upper_div_hours`
  - `set_override(conn, term: str) -> None` — records a student-supplied graduation date as an override, never as a computation

`credits_per_semester` is the midpoint of the student's 12–18 band unless they have overridden it.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_plan.py
def test_projection_is_computed_from_coursework_not_a_default():
    p = profile_with(completed=[("CS 124",3),("MATH 221",4)])   # 7 earned
    # 120 required, 113 remaining, 15 per semester -> 8 semesters from 2026 fall
    assert arithmetic_projection(p, conn, min_hours=120) == "2030 spring"

def test_in_progress_hours_do_not_count_toward_earned():
    p = profile_with(completed=[("CS 124",3)], in_progress=[("CS 128",3)])
    assert arithmetic_projection(p, conn, min_hours=120) > arithmetic_projection(
        profile_with(completed=[("CS 124",3),("CS 128",3)]), conn, min_hours=120)

def test_graph_constrained_lands_at_or_after_arithmetic():
    assert term_index(graph_constrained_projection(p, conn, 120)) >= term_index(arithmetic_projection(p, conn, 120))

def test_winter_is_off_by_default_and_capped_at_one_course():
    p = profile_with(...); p = replace(p, allow_winter=False)
    assert all(s.term.split()[1] != "winter" for s in plan_semesters(p, conn, qdrant, "2030 spring"))
    p = replace(p, allow_winter=True)
    for s in plan_semesters(p, conn, qdrant, "2030 spring"):
        if s.term.endswith("winter"):
            assert len(s.picks) <= 1

def test_summer_off_by_default():
    p = replace(profile_with(...), allow_summer=False)
    assert all(not s.term.endswith("summer") for s in plan_semesters(p, conn, qdrant, "2030 spring"))

def test_prereqs_are_placed_before_the_courses_that_need_them():
    placement = {c.code: s.term for s in plan for c in s.picks}
    for code, term in placement.items():
        for pre in prereq_codes(code):
            assert term_index(placement[pre]) < term_index(term)

def test_no_program_selected_assumes_120_and_says_so():
    p = profile_with(program=None, completed=[("CS 124", 3)])
    assert required_hours(p, conn) == 120

def test_upper_division_minimum_paces_the_plan():
    # the program requires 40 upper-division hours; the plan must not backload them
    p = profile_with(program="engineering/computer-science-bs")
    plan = plan_semesters(p, conn, qdrant, "2031 spring")
    assert sum(s.upper_div_hours for s in plan) >= 40

def test_override_is_stored_and_marked_as_an_override():
    set_override(conn, "2029 fall")
    assert load_override(conn).term == "2029 fall"
    assert load_override(conn).is_override is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_plan.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

Term ordering is `fall < spring < summer < winter` within a year, years ascending. `required_hours` reads the selected program's `min_hours` and returns 120 — the observed floor — when no program is selected; the projection is labelled as assuming it. `arithmetic_projection` is `ceil((min_hours - earned) / midpoint(credits_min, credits_max))` semesters stepped forward, skipping disabled terms. The planner is a deterministic forward fill: score eligible courses on interest similarity blended with `unblocks` count and offering rarity, prefer requirement-bearing sections on near-ties, place into the earliest term the course is actually offered in, and track `upper_div_hours` so the program's 40-hour upper-division minimum paces rather than backloads. No LLM in this loop. When the two projections disagree, report the graph-constrained term and carry the arithmetic one as best case.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_plan.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/pipeline/plan.py tests/test_plan.py
git commit -m "compute graduation projection and fill semesters deterministically"
```

---

### Task 16: FastAPI server

**Files:**
- Create: `src/crsrec/server.py`, `tests/test_server.py`

**Interfaces:**
- Consumes: Tasks 9–15
- Produces: `app` (FastAPI), routes `GET /`, `POST /api/profile`, `GET /api/programs`, `GET /api/requirements`, `POST /api/recommend`, `POST /api/plan`, `GET /api/courses/{code}`, `POST /api/ingest`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_server.py
def test_profile_roundtrip(client):
    r = client.post("/api/profile", json={"entries":[{"code":"CS 124","status":"completed"}],
        "interests":"systems","credits_min":12,"credits_max":18,
        "target_term":"2027 spring","allow_summer":False,"allow_winter":False,"program":None})
    assert r.status_code == 200
    assert client.get("/api/profile").json()["interests"] == "systems"

def test_unknown_course_code_is_rejected_not_silently_dropped(client):
    r = client.post("/api/profile", json={"entries":[{"code":"FAKE 999","status":"completed"}], ...})
    assert r.status_code == 422

def test_no_endpoint_returns_vectors(client):
    for url in ["/api/recommend","/api/plan","/api/courses/CS 173"]:
        body = client.get(url).text if url.startswith("/api/courses") else client.post(url, json={}).text
        assert "vector" not in body.lower() and "embedding" not in body.lower()

def test_summer_and_winter_default_to_off(client):
    p = client.post("/api/profile", json={"entries":[], "interests":"", "credits_min":12,
        "credits_max":18,"target_term":"2027 spring","program":None}).json()
    assert p["allow_summer"] is False and p["allow_winter"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_server.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement**

Pydantic models for request and response. Validate every submitted course code against the `courses` table and return 422 otherwise — a typo'd code that silently vanishes would corrupt prereq evaluation. Mount `src/crsrec/web` as static. Responses carry only course fields the UI renders; no vectors, no bulk dumps.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_server.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/crsrec/server.py tests/test_server.py
git commit -m "add fastapi server"
```

---

### Task 17: Web UI and CLI entry points

**Files:**
- Create: `src/crsrec/web/index.html`, `src/crsrec/web/app.js`, `src/crsrec/web/style.css`, `src/crsrec/cli.py`, `tests/test_web.py`

**Interfaces:**
- Consumes: Task 16
- Produces: `crsrec ingest` and `crsrec serve` console scripts

- [ ] **Step 1: Write the failing test**

```python
# tests/test_web.py
def test_page_serves_and_loads_no_external_assets(client):
    html = client.get("/").text
    assert "Profile" in html and "Next semester" in html and "Plan to graduation" in html
    assert "cdn." not in html
    assert "app.js" in html   # only the local bundle; no build step, no CDN

def test_ingest_command_is_registered():
    from crsrec.cli import main
    assert main is not None   # smoke: module imports and exposes main
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_web.py -v`
Expected: FAIL

- [ ] **Step 3: Build the page**

Three regions per the spec: **Profile** (degree program picker, taken courses as typeahead chips with a completed / in-progress / transfer status each, interests textarea, credit-hours control defaulting to 12–18, target term, summer and winter toggles both off with a note that winter is a one-class online session), **Next semester** (picks with credits, reason, prereq status, requirement section, offering pattern, running credit total), **Plan to graduation** (semester columns, totals, marked tentative, both projections shown when they disagree), and **Requirements** (per-section met / partially met / not met, prose rules listed separately for the advisor). Vanilla JS, no build step, no CDN.

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest -v`
Expected: all PASS

- [ ] **Step 5: Run the real ingest and verify counts**

Run: `uv run crsrec ingest`
Expected: courses ingested is in the low tens of thousands across 195 subjects; offerings populated for the crawled terms. Record the actual counts and the contents of the `failed` list from the ingest report.

- [ ] **Step 6: Commit**

```bash
git add src/crsrec/web src/crsrec/cli.py tests/test_web.py
git commit -m "add web ui and ingest command"
```

---

## Out of scope

Degree-audit completeness claims, section-level scheduling (times, CRNs, instructors), authentication, and graduate courses beyond what the catalog number implies.