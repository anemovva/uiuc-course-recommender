"""HTTP fetch with retry and a content-addressed disk cache.

The catalog serves 404/429 under load for pages that are genuinely 200, so a
transient failure must not be recorded as "this page does not exist". Retries
with backoff, and only a persistent failure raises.

``_get`` and ``_get_status`` are module-level indirections purely so tests can
monkeypatch them; production code always goes through :func:`fetch`.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import requests

from . import config

# Read at call time so tests can repoint the cache directory.
CACHE_DIR: Path = config.CACHE_DIR

RETRY_STATUSES = frozenset({404, 425, 429, 500, 502, 503, 504})
BACKOFF_SECONDS = (1, 2, 4)
TIMEOUT_SECONDS = 30


class FetchError(RuntimeError):
    """Raised when a URL could not be fetched after all retries."""


def _headers() -> dict[str, str]:
    # The catalog rejects the default python-requests UA.
    return {"User-Agent": config.USER_AGENT}


def _cache_path(url: str) -> Path:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    # Two-level sharding keeps any single directory from holding ~24k files.
    return CACHE_DIR / digest[:2] / digest


def _cache_read(url: str) -> str | None:
    path = _cache_path(url)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return None


def _cache_write(url: str, body: str) -> None:
    path = _cache_path(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _get(url: str) -> str:
    """Fetch a URL and return its body, raising on a non-2xx status."""
    response = requests.get(url, headers=_headers(), timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.text


def _get_status(url: str) -> int:
    """Return the HTTP status code for a URL without downloading the body."""
    response = requests.get(
        url, headers=_headers(), timeout=TIMEOUT_SECONDS, stream=True
    )
    try:
        return response.status_code
    finally:
        response.close()


def fetch(url: str, *, retries: int = 3) -> str:
    """Return the body for ``url``, serving from cache when possible.

    Retries on 404/429/5xx with 1s/2s/4s backoff, then raises
    :class:`FetchError`. Successful bodies are cached on disk so a re-run of
    ingest never re-downloads the catalog.
    """
    cached = _cache_read(url)
    if cached is not None:
        return cached

    attempts = max(1, retries)
    last_status: int | None = None
    for attempt in range(attempts):
        last_status = _get_status(url)
        if last_status == 200:
            body = _get(url)
            _cache_write(url, body)
            return body
        if last_status not in RETRY_STATUSES:
            # A 4xx that is not transient will not fix itself.
            raise FetchError(f"{url}: HTTP {last_status}")
        if attempt < attempts - 1:
            delay = BACKOFF_SECONDS[attempt] if attempt < len(BACKOFF_SECONDS) else BACKOFF_SECONDS[-1]
            time.sleep(delay)

    raise FetchError(f"{url}: last status {last_status} after {attempts} attempts")