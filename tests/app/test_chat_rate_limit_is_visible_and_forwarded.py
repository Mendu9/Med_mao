"""SR-02 / D-04 on the Streamlit chat path.

The UI is the only thing the public Space exposes, so two things must hold there:

* the browser-facing ``X-Forwarded-For`` chain reaches the API **unchanged**, in
  ``X-MAO-Forwarded-For``, or the per-IP bucket sees only the loopback hop. The UI applies no hop
  rule and parses nothing; ``mao/api/client_address.py`` decides whether to believe the chain and
  applies ``MAO_TRUSTED_PROXY_HOPS`` to it exactly once (HIGH-A: applying it in both places made a
  2-hop deployment fall back to the loopback bucket for everyone);
* a 429 is shown as a rate-limit message. It used to fall through ``raise_for_status`` and reach
  the user as "Streaming error: 429 Client Error", which reads like a fault in the app.

There are **three** callers of ``/chat``, not two. The Report Analysis tab is the third: it posted
without ``headers=_chat_headers()``, so the browser's address never reached the API and every
report analysis was charged to the loopback bucket, and it went straight to ``raise_for_status``,
so a rate-limited user read "Analysis failed: 429 Client Error" (Tier B review HIGH-5).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from mao.api import client_address as ca
from mao.api.client_address import FORWARDED_FOR_HEADER


@pytest.fixture
def app(monkeypatch):
    """app/streamlit_app.py with `requests` and `streamlit` replaced by recorders."""
    import app.streamlit_app as module
    return module


class _Resp:
    def __init__(self, status: int, payload=None) -> None:
        self.status_code = status
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise AssertionError(f"raise_for_status reached for {self.status_code}")

    def iter_lines(self):
        return iter(())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_429_from_the_stream_route_is_shown_as_a_rate_limit(app, monkeypatch):
    monkeypatch.setattr(app.requests, "post",
                        lambda *a, **k: _Resp(429, {"detail": "Rate limit exceeded. Try again in 60 seconds."}))
    out = "".join(app._stream_response("q", "u", []))
    assert "rate limit" in out.lower()
    assert "error" not in out.lower() or "rate limit" in out.lower()


def test_a_429_from_the_blocking_route_is_shown_as_a_rate_limit(app, monkeypatch):
    monkeypatch.setattr(app.requests, "post",
                        lambda *a, **k: _Resp(429, {"detail": "Rate limit exceeded. Try again in 60 seconds."}))
    text, data = app._chat_fallback("q", "u", [])
    assert "rate limit" in text.lower()
    assert data == {}


def test_both_calls_forward_the_browser_chain(app, monkeypatch):
    seen: list[dict] = []

    def _post(url, **kwargs):
        seen.append(kwargs.get("headers") or {})
        return _Resp(200, {"response": "ok"})

    monkeypatch.setattr(app.requests, "post", _post)
    monkeypatch.setattr(app, "_browser_chain", lambda: "198.51.100.5, 203.0.113.9")
    list(app._stream_response("q", "u", []))
    app._chat_fallback("q", "u", [])
    assert len(seen) == 2
    for headers in seen:
        assert headers.get(FORWARDED_FOR_HEADER) == "198.51.100.5, 203.0.113.9"


def test_no_header_is_sent_when_the_address_is_unknown(app, monkeypatch):
    seen: list[dict] = []
    monkeypatch.setattr(app.requests, "post",
                        lambda url, **k: (seen.append(k.get("headers") or {}), _Resp(200, {"response": "ok"}))[1])
    monkeypatch.setattr(app, "_browser_chain", lambda: None)
    app._chat_fallback("q", "u", [])
    assert FORWARDED_FOR_HEADER not in seen[0]


# ---------------------------------------------------------------------------
# The UI forwards the browser-facing chain verbatim; the API applies the hop rule once (HIGH-A).
# ---------------------------------------------------------------------------

CHAIN = "198.51.100.5, 203.0.113.9, 192.0.2.1"


@pytest.mark.parametrize("raw", [
    "198.51.100.5, 10.0.0.1",
    "1.2.3.4,203.0.113.9",
    "203.0.113.9",
    "203.0.113.9, unknown",            # the UI parses nothing: the API is what refuses this entry
    "2001:db8::1 ,  198.51.100.5",
])
@pytest.mark.parametrize("name", ["X-Forwarded-For", "x-forwarded-for"])
def test_the_browser_chain_is_forwarded_byte_for_byte(app, monkeypatch, raw, name):
    monkeypatch.setattr(app, "_request_headers", lambda: {name: raw})
    assert app._browser_chain() == raw
    assert app._chat_headers() == {FORWARDED_FOR_HEADER: raw}
    assert app._chat_headers()[FORWARDED_FOR_HEADER].encode("utf-8") == raw.encode("utf-8")


def test_the_ui_applies_no_hop_rule(app, monkeypatch):
    """Whatever the hop count, the UI forwards the same unchanged chain (HIGH-A)."""
    monkeypatch.setattr(app, "_request_headers", lambda: {"X-Forwarded-For": CHAIN})
    for hops in ("1", "2", "3", "4"):
        monkeypatch.setenv(ca.TRUSTED_HOPS_ENV, hops)
        assert app._chat_headers() == {FORWARDED_FOR_HEADER: CHAIN}


def test_an_absent_header_source_is_not_an_error(app, monkeypatch):
    monkeypatch.setattr(app, "_request_headers", lambda: {})
    assert app._browser_chain() is None
    assert app._chat_headers() == {}


def test_an_empty_header_forwards_nothing(app, monkeypatch):
    monkeypatch.setattr(app, "_request_headers", lambda: {"X-Forwarded-For": ""})
    assert app._chat_headers() == {}


def test_a_chain_over_the_character_cap_forwards_nothing(app, monkeypatch):
    """Not truncated: cutting either end changes which entry sits at position -hops."""
    over = "198.51.100.5, " + "x" * ca.MAX_FORWARDED_CHAIN_CHARS + ", 203.0.113.9"
    assert len(over) > ca.MAX_FORWARDED_CHAIN_CHARS
    monkeypatch.setattr(app, "_request_headers", lambda: {"X-Forwarded-For": over})
    assert app._browser_chain() is None
    assert app._chat_headers() == {}


def test_a_chain_over_the_entry_cap_forwards_nothing(app, monkeypatch):
    over = ",".join(["203.0.113.9"] * (ca.MAX_FORWARDED_CHAIN_ENTRIES + 1))
    assert len(over) <= ca.MAX_FORWARDED_CHAIN_CHARS
    monkeypatch.setattr(app, "_request_headers", lambda: {"X-Forwarded-For": over})
    assert app._chat_headers() == {}


def test_a_chain_at_both_caps_is_forwarded(app, monkeypatch):
    at = ",".join(["1.2.3.4"] * ca.MAX_FORWARDED_CHAIN_ENTRIES)
    assert len(at) <= ca.MAX_FORWARDED_CHAIN_CHARS
    monkeypatch.setattr(app, "_request_headers", lambda: {"X-Forwarded-For": at})
    assert app._chat_headers() == {FORWARDED_FOR_HEADER: at}


# ---------------------------------------------------------------------------
# End to end: browser X-Forwarded-For -> _chat_headers -> effective_client_ip.
# ---------------------------------------------------------------------------


class _ApiRequest:
    def __init__(self, headers: dict[str, str]) -> None:
        self.client = type("C", (), {"host": "127.0.0.1"})()
        self.headers = headers


def _bucket_for(app, monkeypatch, browser_chain: str, hops: str) -> str | None:
    monkeypatch.setenv(ca.TRUST_LOOPBACK_ENV, "1")
    monkeypatch.setenv(ca.TRUSTED_HOPS_ENV, hops)
    monkeypatch.setattr(app, "_request_headers", lambda: {"X-Forwarded-For": browser_chain})
    return ca.effective_client_ip(_ApiRequest(app._chat_headers()))


@pytest.mark.parametrize("hops,expected", [
    ("1", "192.0.2.1"),
    ("2", "203.0.113.9"),
    ("3", "198.51.100.5"),
    ("4", "127.0.0.1"),          # chain shorter than the hop count: fail closed to the peer
])
def test_the_hop_rule_is_applied_once_end_to_end(app, monkeypatch, hops, expected):
    """HIGH-A: with hops=2 the API used to see a one-entry header and fall back to the peer."""
    assert _bucket_for(app, monkeypatch, CHAIN, hops) == expected


def test_a_caller_chosen_leftmost_entry_never_becomes_the_bucket_at_one_hop(app, monkeypatch):
    assert _bucket_for(app, monkeypatch, "1.2.3.4, 203.0.113.9", "1") == "203.0.113.9"
    assert _bucket_for(app, monkeypatch, "1.2.3.4, 9.9.9.9, 203.0.113.9", "1") == "203.0.113.9"


def test_an_unparsed_entry_at_the_trusted_hop_is_never_a_bucket(app, monkeypatch):
    assert _bucket_for(app, monkeypatch, "203.0.113.9, unknown", "1") == "127.0.0.1"


def test_an_over_cap_chain_end_to_end_is_the_peer(app, monkeypatch):
    over = ",".join(["203.0.113.9"] * (ca.MAX_FORWARDED_CHAIN_ENTRIES + 1))
    assert _bucket_for(app, monkeypatch, over, "1") == "127.0.0.1"


# ---------------------------------------------------------------------------
# The third caller: the Report Analysis tab (Tier B review HIGH-5).
# ---------------------------------------------------------------------------


def test_the_report_analysis_caller_forwards_the_browser_chain(app, monkeypatch):
    seen: list[dict] = []

    def _post(url, **kwargs):
        seen.append(kwargs.get("headers") or {})
        return _Resp(200, {"response": "ok"})

    monkeypatch.setattr(app.requests, "post", _post)
    monkeypatch.setattr(app, "_browser_chain", lambda: "198.51.100.5, 203.0.113.9")
    kind, value = app._post_report_analysis({"query": "q"})
    assert kind == "ok"
    assert seen[0].get(FORWARDED_FOR_HEADER) == "198.51.100.5, 203.0.113.9"


def test_a_429_in_the_report_analysis_tab_is_shown_as_a_rate_limit(app, monkeypatch):
    """Not "Analysis failed: 429 Client Error": raise_for_status must not be reached."""
    monkeypatch.setattr(app.requests, "post",
                        lambda *a, **k: _Resp(429, {"detail": "Rate limit exceeded. Try again in 60 seconds."}))
    kind, value = app._post_report_analysis({"query": "q"})
    assert kind == "rate_limited"
    assert "rate limit" in value.lower()
    assert "client error" not in value.lower()


def test_a_429_without_a_detail_body_still_reads_as_a_rate_limit(app, monkeypatch):
    class _Broken(_Resp):
        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr(app.requests, "post", lambda *a, **k: _Broken(429))
    kind, value = app._post_report_analysis({"query": "q"})
    assert kind == "rate_limited"
    assert value == app.RATE_LIMITED_MESSAGE


def test_a_400_in_the_report_analysis_tab_is_still_a_guardrail_rejection(app, monkeypatch):
    monkeypatch.setattr(app.requests, "post",
                        lambda *a, **k: _Resp(400, {"detail": "outside my clinical scope"}))
    kind, value = app._post_report_analysis({"query": "q"})
    assert kind == "rejected"
    assert "clinical scope" in value


def test_every_chat_caller_in_the_ui_source_carries_the_address_header(app):
    """A source-level census, so a fourth caller cannot reintroduce the same defect silently.

    Each `{API_URL}/chat` post must name `_chat_headers()` in the same call.
    """
    source = Path(app.__file__).read_text(encoding="utf-8")
    needle = '{API_URL}/chat'
    starts = [i for i in range(len(source)) if source.startswith(needle, i)]
    assert starts, "no /chat caller found in the UI source - has the call shape changed?"
    for start in starts:
        call = source[start:start + 200]
        assert "_chat_headers()" in call, (
            f"a /chat caller posts without the browser's forwarded chain:\n{call}"
        )
