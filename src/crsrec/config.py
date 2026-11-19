"""Configuration constants and on-disk locations.

All paths are server-side. Nothing in this module is sent to a browser.
"""

from __future__ import annotations

import os
from pathlib import Path

# Repo root: .../<root>/src/crsrec/config.py
_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("CRSREC_DATA_DIR") or (_ROOT / "data"))
DB_PATH = DATA_DIR / "catalog.sqlite"
QDRANT_PATH = DATA_DIR / "qdrant"
CACHE_DIR = DATA_DIR / "cache"

# LLM endpoint (tabbyAPI / llama-server). Read choices[0].message.content.
# Never send enable_thinking:false -- it nulls content and moves the answer
# into reasoning_content. Ignore reasoning_content.
LLM_BASE_URL = "http://0.0.0.0:9931/v1/chat/completions"
LLM_MODEL = "Qwen4-35B-A3B-exl3"

# The LLM server has no /v1/embeddings (503), so embeddings come from fastembed.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384

DEFAULT_CREDITS_MIN = 12
DEFAULT_CREDITS_MAX = 18

# Candidates retrieved before LLM re-ranking.
RERANK_CANDIDATES = 60

# The catalog returns 404/429 under load for pages that would succeed on retry,
# and some endpoints reject non-browser clients outright.
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/127.0.0.0 Safari/537.36 crsrec/0.1 (course-planning; local)"
)

CATALOG_INDEX_URL = "https://catalog.illinois.edu/courses-of-instruction/"
SCHEDULE_BASE_URL = "https://courses.illinois.edu/schedule"
PROGRAM_INDEX_URL = "https://catalog.illinois.edu/undergraduate/"