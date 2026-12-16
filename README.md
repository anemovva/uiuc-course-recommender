# UIUC Course Recommender

A localhost web app that recommends next-semester courses and a tentative plan to graduation for UIUC students. It ingests the full Illinois course catalog into SQLite, parses prerequisite prose into a prerequisite graph, and ranks courses with hybrid retrieval over local embeddings (fastembed `BAAI/bge-small-en-v1.5`, stored in qdrant) plus a local LLM at an OpenAI-compatible endpoint. Saved profiles are checked against degree requirements; prose requirements are surfaced for an advisor and never auto-evaluated, and the degree is never declared complete — gaps are only reported.

## Serving

`uv run crsrec ingest && uv run crsrec index && uv run crsrec serve` — then open http://127.0.0.1:8000 (ingest takes ~30 min on first run; it is cache-friendly and resumable).

The LLM endpoint and other settings live in `src/crsrec/config.py`. Tests: `uv run pytest -q`.