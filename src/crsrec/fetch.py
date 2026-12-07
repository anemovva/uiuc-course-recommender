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


def _backoff(attempt: int) -> float:
    return (
        BACKOFF_SECONDS[attempt]
        if attempt < len(BACKOFF_SECONDS)
        else BACKOFF_SECONDS[-1]
    )


def fetch(url: str, *, retries: int = 3) -> str:
    """Return the body for ``url``, serving from cache when possible.

    Retries on 404/429/5xx with 1s/2s/4s backoff, then raises
    :class:`FetchError`. Transport failures (timeouts, resets) are transient
    too: they retry on the same schedule, and only a persistent failure
    escapes as :class:`FetchError` — a raw ``requests`` exception would slip
    past callers that catch :class:`FetchError`. Successful bodies are cached
    on disk so a re-run of ingest never re-downloads the catalog.
    """
    cached = _cache_read(url)
    if cached is not None:
        return cached

    attempts = max(1, retries)
    last_status: int | None = None
    last_error: str | None = None
    for attempt in range(attempts):
        try:
            status = _get_status(url)
            if status != 200:
                last_status, last_error = status, None
                if status not in RETRY_STATUSES:
                    # A 4xx that is not transient will not fix itself.
                    raise FetchError(f"{url}: HTTP {status}")
                if attempt < attempts - 1:
                    time.sleep(_backoff(attempt))
                continue
            body = _get(url)
        except requests.RequestException as error:
            last_status, last_error = None, f"{type(error).__name__}: {error}"
            if attempt < attempts - 1:
                time.sleep(_backoff(attempt))
            continue
        _cache_write(url, body)
        return body

    if last_error is not None:
        raise FetchError(f"{url}: {last_error} after {attempts} attempts")
    raise FetchError(f"{url}: last status {last_status} after {attempts} attempts")