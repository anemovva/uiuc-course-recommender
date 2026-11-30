import pytest

import crsrec.config
import crsrec.llm
from crsrec.llm import chat_json


def _resp(content):
    return {"choices": [{"message": {"content": content}}]}


def test_reads_content_not_reasoning_content(monkeypatch):
    # the model emits reasoning_content alongside content; content is the answer
    monkeypatch.setattr(
        crsrec.llm,
        "_post",
        lambda body: {
            "choices": [
                {"message": {"content": '{"a":1}', "reasoning_content": "thinking..."}}
            ]
        },
    )
    assert chat_json("s", "u", max_tokens=64) == {"a": 1}


def test_strips_leading_json_fence(monkeypatch):
    monkeypatch.setattr(
        crsrec.llm, "_post", lambda body: _resp('```json\n{"a": 1}\n```')
    )
    assert chat_json("s", "u", max_tokens=64) == {"a": 1}


def test_malformed_json_is_retried_then_raises(monkeypatch):
    # retries=2 means one initial attempt plus two retries
    seq = iter([_resp("not json") for _ in range(3)])
    monkeypatch.setattr(crsrec.llm, "_post", lambda body: next(seq))
    with pytest.raises(crsrec.llm.LLMError):
        chat_json("s", "u", max_tokens=64)


def test_zero_retries_attempts_once(monkeypatch):
    calls = []

    def _post(body):
        calls.append(body)
        return _resp("not json")

    monkeypatch.setattr(crsrec.llm, "_post", _post)
    with pytest.raises(crsrec.llm.LLMError):
        chat_json("s", "u", max_tokens=64, retries=0)
    assert len(calls) == 1


def test_retry_prompt_carries_the_parse_error(monkeypatch):
    bodies = []
    responses = iter([_resp("not json"), _resp('{"ok": true}')])

    def _post(body):
        bodies.append(body)
        return next(responses)

    monkeypatch.setattr(crsrec.llm, "_post", _post)
    assert chat_json("sys", "find courses", max_tokens=64, retries=1) == {
        "ok": True
    }
    first = bodies[0]["messages"][1]["content"]
    second = bodies[1]["messages"][1]["content"]
    assert first == "find courses"
    # the retry keeps the original ask and appends what went wrong
    assert "find courses" in second
    assert "Expecting value" in second


def test_invented_course_codes_are_rejected_wholesale(monkeypatch):
    # Review Focus 5: never partially apply a list containing a code that does not exist
    valid = {"CS 173", "CS 225"}
    monkeypatch.setattr(
        crsrec.llm,
        "_post",
        lambda body: _resp(
            '{"picks":[{"code":"CS 173"},{"code":"CS 999"}]}'
        ),
    )
    with pytest.raises(crsrec.llm.LLMError):
        chat_json(
            "s",
            "u",
            max_tokens=64,
            validate=lambda d: {p["code"] for p in d["picks"]} <= valid,
        )


def test_validate_raising_counts_as_a_violation(monkeypatch):
    def validate(d):
        raise ValueError("nope")

    monkeypatch.setattr(crsrec.llm, "_post", lambda body: _resp('{"a": 1}'))
    with pytest.raises(crsrec.llm.LLMError):
        chat_json("s", "u", max_tokens=64, validate=validate)


def test_valid_response_passes_validation_and_returns(monkeypatch):
    seen = []

    def validate(d):
        seen.append(d)
        return True

    monkeypatch.setattr(crsrec.llm, "_post", lambda body: _resp('{"a": 1}'))
    assert chat_json("s", "u", max_tokens=64, validate=validate) == {"a": 1}
    assert seen == [{"a": 1}]


def test_non_object_json_is_rejected(monkeypatch):
    monkeypatch.setattr(crsrec.llm, "_post", lambda body: _resp("[1, 2]"))
    with pytest.raises(crsrec.llm.LLMError):
        chat_json("s", "u", max_tokens=64, retries=0)


def test_body_never_disables_thinking_and_pins_model_and_temperature(monkeypatch):
    seen = {}

    def _post(body):
        seen.update(body)
        return _resp("{}")

    monkeypatch.setattr(crsrec.llm, "_post", _post)
    chat_json("s", "u", max_tokens=64)
    # never pass enable_thinking: false — it nulls content on this server
    assert seen.get("chat_template_kwargs", {}).get("enable_thinking") is not False
    assert seen["model"] == crsrec.config.LLM_MODEL
    assert seen["temperature"] == 0
    assert seen["max_tokens"] == 64