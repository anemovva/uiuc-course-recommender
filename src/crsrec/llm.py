"""Chat-completions client with bounded JSON output.

Contract (spec / global constraints):

- POST the OpenAI-shaped body to ``config.LLM_BASE_URL`` — the config value
  is the full endpoint URL, ``/v1/chat/completions`` included.
- Read the answer from ``choices[0].message.content``; ignore
  ``reasoning_content``.
- **Never** send ``enable_thinking: false`` — on this server it nulls
  ``content`` and moves the answer into ``reasoning_content``. The key is
  simply not sent.
- Malformed JSON, a non-object JSON value, empty content, or a ``validate``
  callable that raises or returns ``False`` is a violation: the attempt is
  retried with the error appended to the prompt, and after the retries run
  out :class:`LLMError` is raised. A rejected response is never partially
  applied (Review Focus 5).
"""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx

from . import config

# A local model can think for a while on long ranking requests.
_TIMEOUT = 300.0


class LLMError(Exception):
    """Raised when the LLM response cannot be used as a JSON object."""


class _Violation(Exception):
    """Internal: one rejected attempt, carrying the reason for the retry."""


def _post(body: dict) -> dict:
    """One HTTP attempt; the seam tests monkeypatch."""
    response = httpx.post(config.LLM_BASE_URL, json=body, timeout=_TIMEOUT)
    response.raise_for_status()
    return response.json()


def chat_json(
    system: str,
    user: str,
    *,
    max_tokens: int,
    retries: int = 2,
    validate: Callable[[dict], object] | None = None,
) -> dict:
    """One chat-completions exchange that must return a JSON object.

    ``validate`` may signal a schema violation by raising or by returning
    ``False``; both trigger the retry path. Anything else (``True``,
    ``None``) passes. Raises :class:`LLMError` once the attempts run out.
    """
    prompt = user
    error = ""
    for _ in range(retries + 1):
        body = {
            "model": config.LLM_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        try:
            response = _post(body)
            return _accept(response, validate)
        except _Violation as violation:
            error = str(violation)
            prompt = (
                f"{user}\n\nThe previous attempt was rejected ({error}). "
                "Reply with only a single valid JSON object, no markdown fences."
            )
    raise LLMError(f"chat_json failed after {retries + 1} attempt(s): {error}")


def _accept(response: dict, validate: Callable[[dict], object] | None) -> dict:
    try:
        message = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise _Violation(f"unexpected response shape ({exc!r})") from exc
    content = message.get("content")
    if not content or not content.strip():
        # content nulls out when enable_thinking is misconfigured; never retry-blind
        raise _Violation("empty content field")
    try:
        parsed = _loads_unfenced(content)
    except json.JSONDecodeError as exc:
        raise _Violation(f"invalid JSON ({exc})") from exc
    if not isinstance(parsed, dict):
        raise _Violation("response is not a JSON object")
    if validate is not None:
        try:
            verdict = validate(parsed)
        except Exception as exc:  # noqa: BLE001 - any raise is a violation
            raise _Violation(f"validation raised {exc!r}") from exc
        if verdict is False:
            raise _Violation("validation returned False")
    return parsed


def _loads_unfenced(text: str):
    stripped = text.strip()
    if stripped.startswith("```"):
        # Drop the opening fence line (``` or ```json) and the closing fence.
        body = stripped[3:]
        if "\n" in body:
            body = body.split("\n", 1)[1]
        body = body.rstrip()
        if body.endswith("```"):
            body = body[:-3]
        stripped = body.strip()
    return json.loads(stripped)