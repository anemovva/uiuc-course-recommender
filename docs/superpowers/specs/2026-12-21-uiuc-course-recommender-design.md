# UIUC Course Recommender — Design

Date: 2026-12-21
Status: draft for approval

## Intent and why

A self-hosted web tool that tells a UIUC student what to take next semester, and sketches the
rest of their degree. It knows the whole UIUC catalog, knows what the student has already taken,
reads a free-text statement of interests, and produces two things: a concrete next-semester
course list hitting a credit target, and a tentative semester-by-semester plan to graduation.

The point is judgment, not just filtering. "Prereqs are met" is easy; "given that you liked
systems and you've had these five courses, these four next semester are the ones worth your
credits" is the thing an advisor does and this tool should do.

## Goals

- Ingest the full UIUC catalog (all subjects, all courses) into a local store.
- Build a real prerequisite dependency graph from catalog text, not a hand-maintained list.
- Track offerings by term so the plan respects when courses actually run.
- Retrieve candidates with hybrid dense + lexical search (RAG), grounded in real catalog text.
- Use a local LLM to select and justify; use local CPU embeddings, no API keys.
- Server does the work. The browser sends a small profile and receives small JSON. No catalog
  data, no vectors, and no embeddings cross the wire.
- Next-semester recommendation targets 12–18 credit hours by default, adjustable.
- Tentative plan through graduation, honest about courses that are not offered every term.

## Non-goals

- No registration, no accounts, no auth. Single user, localhost.
- No section-level scheduling (no "TR 9:30 vs MWF 11"). Course-level only; times and CRNs are
  not fetched.
- No graduate/undergraduate distinction beyond what the catalog number already implies.
- **Requirement tracking is advisory, never authoritative.** It reports progress against the
  catalog's published requirement sections and flags gaps. It does not declare a degree
  complete. Substitutions, transfer waivers, advanced placement, and year-varying catalog
  editions all mean the catalog's list is not the registrar's audit.

  This is a real tension with tracking requirements at all, resolved by asymmetry: saying "you
  still need CS 425" is a useful nudge that costs little when wrong, while saying "you're done"
  is a claim that costs a lot when wrong. So gaps are surfaced, completion is not. Every
  requirement view carries the caveat, and "met" renders as "met per the catalog".

## Constraints found during recon

These shaped the design; they are facts about the live sites and the local machine, measured
on 2026-12-21.

1. **Catalog source is `catalog.illinois.edu/courses-of-instruction/<subject>/`.** 195 subject
   pages. Each course is a `<div class="courseblock">` with a title line (code, title, credit
   hours) and a description paragraph. Prerequisite references are real `<a>` links to other
   course codes, so the graph can be built from structure, not just prose.
2. **The catalog rate-limits.** Bursts of requests produced HTTP 404s on subjects that return
   200 when fetched individually. The ingester must be serial or low-concurrency with
   retry-and-backoff, and must treat a 404 as "retry later", not "missing".
3. **Offerings come from a different host,** `courses.illinois.edu/schedule/<term>/<subject>`,
   which lists course numbers offered that term. Terms go back years and forward at least to
   2027/spring. This is the only source for "is this course run, and when".
4. **Prerequisite text is a small, learnable grammar.** Sampled across CS, ECE, MATH, STAT,
   ECON: clauses are separated by `;` (AND), and within a clause alternatives appear as
   `A or B or C`, `One of A, B, C`, or occasionally `A and B`. Roughly 84% of prereq strings
   use only plain/or/and/semicolon connectors. This parses cleanly into AND-of-ORs. The
   remaining ~16% mix `one of`, `or`, and `and` in one string and will need care.
5. **The local LLM is a reasoning model.** `127.0.0.1:9931` is tabbyAPI serving
   `Qwen4-35B-A3B-exl3`, OpenAI-compatible chat completions. Measured: ~1500 tok/s prefill,
   ~59 tok/s decode. It emits a `reasoning_content` field alongside `content`; normal requests
   return the answer in `content` correctly, so read `content` and ignore the rest. Decode is
   the bottleneck: keep generated output bounded (structured JSON, tight limits), do not ask
   for essays. Passing `enable_thinking: false` is a trap — it nulls `content` and moves the
   answer into `reasoning_content`.
6. **The LLM server has no embeddings.** `/v1/embeddings` returns 503 "No embedding models are
   currently loaded." Embeddings must come from a separate local model.
7. **Embeddings run fine on CPU here.** fastembed `BAAI/bge-small-en-v1.5`, 384-dim ONNX:
   measured ~600 texts/sec. ~20k courses embeds in well under a minute.
8. **Qdrant local mode is sufficient.** `QdrantClient(path=...)` is embedded, no server
   process. 20k × 384 vectors upserts in ~90s and queries in ~0.15s with a payload filter.
   That is a one-time cost at ingest and negligible at query time.
9. **Python 3.12, no system pip.** Use `uv` for the environment and dependencies.

## Approaches considered

**Where the graph and requirements live.** (a) Scrape the catalog pages — chosen. (b) Use a
pre-existing dataset (GitHub scrapes, SIS dumps). Rejected: the SIS API needs Shibboleth auth,
and third-party scrapes go stale with no provenance. (c) Have the LLM infer prerequisites.
Rejected as the primary source — it would hallucinate edges — but retained as a fallback for
the ~16% of prereq strings the parser cannot resolve, clearly labelled as inferred.

**Vector store.** (a) Qdrant local mode — chosen, per request. (b) numpy cosine in process.
Simpler and faster to start, but no payload filtering, no persistence, and it would have to be
rewritten the moment filtering gets interesting. (c) A served Qdrant or another DB server —
rejected as unnecessary operational weight for one user on one machine.

**Orchestration.** (a) LangGraph — chosen, per request. The pipeline is genuinely a graph with
a cycle: retrieve → filter → rank → check credit total → if short, retrieve more. That is a
loop with a condition, which is what LangGraph models well and a linear script does not.
(b) Plain Python functions. Would work, and is what I would pick without the request, but the
credit-top-up loop and the "why did it choose this" trace are both clearer as nodes.

**Frontend.** (a) Server-rendered single page with vanilla JS fetching JSON — chosen. No build
step, no bundler, nothing to keep current. (b) React/Vite. Rejected: a build pipeline for one
page is overhead with no payoff.

## Architecture

```
uv project (Python 3.12)
├── ingest/          scrapers + parsers  →  data/courses.sqlite
│   ├── catalog      195 subject pages → course rows (code, title, credits, description,
│   │                gen-ed tags, prereq text)
│   ├── prereqs      prereq text → boolean expression → edges table
│   ├── offerings    courses.illinois.edu per term → (course, term) rows
│   └── programs     161 degree-program pages → requirement sections → requirements table
├── index/           course text → fastembed bge-small → Qdrant collection
│                    + SQLite FTS5 for lexical search
├── graph/           prereq satisfaction over a taken-set; transitive closure
├── pipeline/        LangGraph: profile → retrieve → filter → rank → budget → plan
├── llm/             tabbyAPI chat client, bounded JSON output
├── server/          FastAPI; serves the page and the JSON API
└── web/             single page, vanilla JS
```

### Data model (SQLite)

- `courses(code PK, subject, number, title, credits, level, description, gen_ed, prereq_text)`

### Profile: three course states

Taken courses are not a binary set. Each entry carries a status:

- `completed` — grade on record. Satisfies prereqs and corequisites fully.
- `in_progress` — enrolled right now. Satisfies prereqs and corequisites, because next
  semester's courses routinely depend on what you're sitting this semester. Marked visually so
  a wrong entry is visible rather than silent.
- `transfer` — credit awarded elsewhere but mapped by the student to the UIUC course it
  replaces. Treated as `completed` against that UIUC code. This is why transfer needs no
  free-text handling: the student declares the equivalent, and the graph stays entirely in
  catalog codes.

Anything that is not one of these three — "consent of instructor", AP credit with no declared
UIUC equivalent — never satisfies anything and is display-only.

Corequisites are only meaningful under this model: a course whose prereq is a corequisite is
satisfiable by a course in the same semester, which is what `in_progress` and same-term
placement both enable.
- `prereq_edges(course, depends_on, kind)` — kind is `required`, `corequisite`, or `inferred`
- `prereq_expr(course, expression_json)` — the parsed AND-of-ORs, so evaluation does not re-parse
- `offerings(course, term)` — term as `2027 spring`
- `term_frequency(course, season)` — derived: how often the course runs in fall/spring/summer/winter
- `programs(slug PK, school, name, min_hours, upper_div_min)`
- `requirements(id PK, program, section, kind, hours, course_codes_json)` — kind is
  `specific`, `minimum_count`, or `prose`
- FTS5 virtual table over `title || ' ' || description` for BM25

`expression_json` is the important one. Prereq satisfaction is evaluated against the AND-of-ORs
tree, which handles "one of CS 124, CS 125, ECE 220; one of MATH 220, MATH 221" correctly
instead of demanding all four.

### Prerequisite parsing

Split the prereq string on `;` → conjunction of clauses. Within a clause, detect `One of ...`
or a chain of `or` → disjunction. Emit AND-of-ORs. Course codes are lifted from the anchor
`title` attributes where present (reliable) and from a `\b[A-Z]{2,5}\s?\d{3}\b` regex otherwise.

Anything that does not parse — "consent of instructor", "restricted to X majors", "current
enrollment in the iCAN program" — is stored as an unmet-able soft constraint, not a course
edge. It is shown to the student as a note, never silently treated as satisfied.

Unparseable-but-course-bearing strings fall back to the LLM to propose an AND-of-ORs, flagged
`inferred`. The UI marks inferred edges differently from catalog-sourced ones.

### Retrieval (RAG)

Query construction: the interests statement, plus a centroid of the embeddings of courses
already taken (so "I've done these things" pulls similar things), plus the student's subject
affinities. Hybrid: Qdrant dense search fused with SQLite FTS5 BM25 via reciprocal rank fusion.
Top ~60 candidates go to the ranking step.

Filtering happens after retrieval, as a payload filter where possible and in-process otherwise:
drop already-taken courses, drop courses whose prereq expression is not satisfied, prefer
courses offered in the target term (but do not hard-drop courses that are simply not offered
yet — surface them as "plan for later").

### Recommendation

LangGraph nodes:

1. `load_profile` — taken set, interests, credit target, target term
2. `retrieve` — hybrid search, ~60 candidates with catalog text
3. `filter` — prereq satisfaction, taken-set exclusion, offering awareness
4. `rank` — LLM selects a subset with per-course reasons; returns strict JSON
5. `budget` — sum credits; if under target, loop back to `retrieve` with a widening net; if
   over, drop the lowest-ranked
6. `explain` — assemble the final list with reasons and the offering caveat

Bounded output is a hard requirement given ~59 tok/s decode: the rank node asks for JSON with
a fixed shape and a per-course reason capped at one sentence.

### Requirement tracking

The catalog publishes 161 undergraduate degree-program pages at
`catalog.illinois.edu/undergraduate/<school>/<program>/`, across all ten schools; ten sampled
at random parsed cleanly. Each carries `Minimum hours required for graduation: N` (observed
120, 126, 128), `Minimum of N hours of upper-division coursework`, and a sequence of
`<table class="sc_courselist">` blocks, each preceded by a section heading ("Computer Science
Technical Core", "Technical Electives", "Advanced Electives", GenEd categories). Rows are
either a course code with title and hours, or a `courselistcomment` stating a rule in prose.

Parsed into `requirements(program, section, kind, hours, course_codes)` where `kind` is
`specific` (these exact courses), `minimum_count` (take N from this list), or `prose` (a rule
we cannot evaluate, shown verbatim).

Evaluation is deliberately conservative. A `specific` row is met when any of its codes is
completed, in-progress, or mapped transfer. A `minimum_count` row is met when enough codes from
its list are satisfied. A `prose` row is never evaluated — displayed as-is with a link, because
guessing at "at least one of the CS courses used for technical electives must be at the
400-level" is exactly the claim that goes wrong quietly.

The UI shows per-section progress as met / partially met / not met, with prose rules listed
separately under "check with your advisor". This section is also what makes the graduation
projection concrete: `required_hours` and the upper-division minimum come from here.

### Terms the planner may use

Fall and spring are always available. Summer and winter are **opt-in toggles, off by default**.

- **Summer** is a real teaching term with real volume — 16 CS, 14 ECON, 18 PSYC courses in
  summer 2026. Enabling it lets the planner place prerequisite-chain courses that would
  otherwise stall a spring.
- **Winter** is a short online session; the site states plainly it is "open to all undergraduate
  students to enroll in only 1 class". Offerings are thin — zero CS courses in winter 2026,
  three ECON, four PSYC. Enabling it will usually find almost nothing, and the toggle says so
  before the student turns it on rather than silently producing empty semesters.

`term_frequency(course, season)` is computed over all observed terms regardless of the toggles,
so a course's offering pattern displays accurately even when the student has not opted into the
term it runs in.

### Expected graduation is computed, not assumed

The planner does not take a graduation date as input and does not fall back to a hardcoded
one. It derives the date from the coursework the student reports.

Inputs, all already in the profile:

- `earned_hours` — sum of credits over `completed` courses. `in_progress` hours are tracked
  separately and shown as "projected", not silently folded in.
- `required_hours` — parsed from the selected degree program's catalog page, which states
  "Minimum hours required for graduation: N". Observed values across programs: 120, 126, 128.
  With no program selected, use 120, the observed floor, and label the projection as assuming
  it. The same pages state the upper-division minimum ("Minimum of 40 hours of upper-division
  coursework"), which the planner uses as a pacing constraint.
- `credits_per_semester` — the student's target, default the midpoint of their 12–18 band.

Two projections, and the doc is explicit that they can disagree:

1. **Arithmetic** — `ceil((required_hours - earned_hours) / credits_per_semester)` semesters
   forward from the current term, stepping fall/spring (summer only if enabled). This is the
   optimistic floor: it assumes every semester is filled to target with nothing gated.
2. **Graph-constrained** — the planner actually runs, placing courses only where prereqs are
   met and offerings allow. Upper-division hours cannot be backloaded into the last two
   semesters if their prereqs take two years to clear, so this lands later.

When they disagree, the graph-constrained number is what the tool reports, and the arithmetic
one is shown beside it as the best case. Reporting only the optimistic figure would be the
same failure mode as a wrong "you're done": confidently wrong in the direction that hurts.

The student can still override the result. An override is stored and marked as an override, so
the tool never quietly presents a human guess as a computation.

### Plan through graduation

Greedy forward fill, semester by semester, from the target term to the student's expected
graduation term:

- Respect prereq ordering — a course is only eligible once its prereqs are placed in earlier
  semesters.
- Respect `term_frequency` — a course offered only in fall does not get placed in a spring-only
  slot.
- Winter slots are excluded unless the student enabled winter, and then capped at one course,
  which is the site's stated limit.
- Fill to the per-semester credit target.
- Prefer requirement-bearing courses when interest scores are close, since a plan that never
  touches the technical core is not a plan. Interest still dominates; this is a tiebreak.
- Stop at the projected graduation term or when nothing eligible remains, and say which.

Output is labelled tentative, and every course shows its offering pattern ("fall only",
"every term") so the student can see where the plan is fragile. This is explicitly a sketch,
not a registration plan.

### Server API

All computation is server-side. The wire carries only the profile in and the results out.

- `POST /api/profile` — set taken courses with status, interests, credit target, term toggles
- `GET /api/programs` — the 161 degree programs, for the onboarding picker
- `GET /api/requirements` — per-section progress for the selected program
- `POST /api/recommend` — run the graph for next semester; returns courses + reasons + caveats
- `POST /api/plan` — run the planner to graduation
- `GET /api/courses/<code>` — single course detail on demand
- `GET /` — the page

No endpoint returns a vector, an embedding, or a bulk course dump.

### Web UI

One page, three regions:

- **Profile** — degree program picker over the 161 programs; taken courses as typeahead chips
  with a completed / in-progress / transfer status each; interests textarea; credit-hours
  control defaulting to 12–18 with a manual override; target term; summer and winter toggles,
  both off, each with a one-line note about what that term actually offers.
- **Next semester** — recommended courses, each with credits, why (LLM reason), prereq status,
  requirement section if it fills one, and offering pattern. Running credit total that updates
  as courses are toggled.
- **Plan to graduation** — semester columns with placed courses and totals, marked tentative,
  plus the projected graduation term with both projections shown when they disagree.
- **Requirements** — per-section progress for the selected program, met / partially met /
  not met, prose rules listed separately for the advisor.

## What's left to the builder

- Exact FTS5 + dense fusion weights. Start with reciprocal rank fusion, k=60; tune only if
  results are visibly bad.
- Retry policy for the catalog scraper. Suggest serial with 1s spacing and 3 retries with
  exponential backoff on 404/429/5xx.
- Whether to cache raw HTML to disk. Suggest yes — ingest takes minutes and re-running a
  scraper because a parser changed is wasteful.
- Qdrant collection naming and migration when the embedding model changes.

## Decided

- **In-progress courses** are a first-class profile state, satisfying prereqs and corequisites.
- **Transfer credit** is entered as a UIUC course code the student says it replaces, and counts
  as completed. No free-text transfer entries.
- **Multi-year planner ordering** uses no LLM. Eligible courses are scored on interest
  similarity (precomputed embeddings) blended with feasibility — how many other courses the
  candidate unblocks, and how rarely it runs, so fall-only courses get placed before spring-only
  ones. The LLM ranks next semester only, where its judgment earns the latency.
- **GenEd tags** are parsed, displayed, and passed to the rank node as a soft signal. They never
  drive a requirement-complete claim.
- **Requirement tracking is in v1**, parsed from the 161 degree-program pages. Advisory only:
  gaps are surfaced, completion is never declared.
- **Summer and winter are opt-in toggles, off by default.** Winter is capped at one course per
  term because that is the site's stated limit.

## Open questions for the student

1. Should the planner avoid summer terms entirely, or use them when they unblock a prerequisite
   chain? Default: use them only when they unblock.