import pytest
import requests

import crsrec.fetch
from crsrec.fetch import fetch


def test_cache_hit_avoids_second_request(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(crsrec.fetch, "_get", lambda url: (calls.append(url), "<html>")[1])
    monkeypatch.setattr(crsrec.fetch, "_get_status", lambda url: 200)
    monkeypatch.setattr(crsrec.fetch, "CACHE_DIR", tmp_path)
    assert fetch("https://example.test/a") == "<html>"
    assert fetch("https://example.test/a") == "<html>"
    assert len(calls) == 1


def test_404_is_retried_not_returned(monkeypatch, tmp_path):
    # the catalog answers 404 under load for pages that are really 200
    seq = iter([404, 404, 200])
    monkeypatch.setattr(crsrec.fetch, "_get_status", lambda url: next(seq))
    monkeypatch.setattr(crsrec.fetch, "_get", lambda url: "<html>")
    monkeypatch.setattr(crsrec.fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(crsrec.fetch.time, "sleep", lambda s: None)
    assert fetch("https://example.test/b")


def test_persistent_failure_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(crsrec.fetch, "_get_status", lambda url: 503)
    monkeypatch.setattr(crsrec.fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(crsrec.fetch.time, "sleep", lambda s: None)
    with pytest.raises(crsrec.fetch.FetchError):
        fetch("https://example.test/c")


def test_cache_is_keyed_by_url_so_pages_do_not_collide(monkeypatch, tmp_path):
    monkeypatch.setattr(crsrec.fetch, "_get", lambda url: f"<{url}>")
    monkeypatch.setattr(crsrec.fetch, "_get_status", lambda url: 200)
    monkeypatch.setattr(crsrec.fetch, "CACHE_DIR", tmp_path)
    assert fetch("https://example.test/a") == "<https://example.test/a>"
    assert fetch("https://example.test/b") == "<https://example.test/b>"


def test_transport_error_is_retried_then_raises(monkeypatch, tmp_path):
    # a stalled connection must surface as FetchError, never a raw requests
    # exception the callers' `except FetchError` cannot catch
    def stalled(url):
        raise requests.exceptions.ReadTimeout("read timed out")

    monkeypatch.setattr(crsrec.fetch, "_get_status", stalled)
    monkeypatch.setattr(crsrec.fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(crsrec.fetch.time, "sleep", lambda s: None)
    with pytest.raises(crsrec.fetch.FetchError):
        fetch("https://example.test/stall")


def test_transient_transport_error_recovers_on_retry(monkeypatch, tmp_path):
    calls = []

    def flaky(url):
        calls.append(url)
        if len(calls) < 3:
            raise requests.exceptions.ConnectionError("connection reset")
        return 200

    monkeypatch.setattr(crsrec.fetch, "_get_status", flaky)
    monkeypatch.setattr(crsrec.fetch, "_get", lambda url: "<html>")
    monkeypatch.setattr(crsrec.fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(crsrec.fetch.time, "sleep", lambda s: None)
    assert fetch("https://example.test/flaky") == "<html>"
    assert len(calls) == 3