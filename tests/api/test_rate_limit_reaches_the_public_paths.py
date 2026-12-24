"""SR-02 / D-04: the limit must bind on the public Space, where there is no Redis.

Two things are tested here, both about *where* the limit is applied rather than how it counts
(that is tests/core/test_rate_limiter_without_redis.py):

* a refused request gets 429 from `/chat` and `/chat/stream`, with no handler work done;
* the Space's loopback hop does not blind the per-IP bucket. Streamlit serves the browser and
  then calls the API over 127.0.0.1, so every caller looks like the same host. The UI forwards the
  browser-facing `X-Forwarded-For` chain unchanged in `X-MAO-Forwarded-For`, and the API applies
  the hop rule to it once - only when the peer is loopback and `MAO_TRUST_LOOPBACK_CLIENT_IP` is
  set: a header from any other peer is ignored, so nobody can choose their own bucket.
"""
from __future__ import annotations

import pytest

from mao.api.client_address import (
    FORWARDED_FOR_HEADER,
    MAX_FORWARDED_CHAIN_CHARS,
    MAX_FORWARDED_CHAIN_ENTRIES,
    TRUST_LOOPBACK_ENV,
    TRUSTED_HOPS_ENV,
    address_from_chain,
    effective_client_ip,
)


class _Peer:
    def __init__(self, host: str | None) -> None:
        self.host = host


class _Req:
    def __init__(self, host: str | None, headers: dict[str, str] | None = None) -> None:
        self.client = _Peer(host) if host else None
        self.headers = headers or {}


@pytest.fixture(autouse=True)
def _untrusted(monkeypatch):
    monkeypatch.delenv(TRUST_LOOPBACK_ENV, raising=False)


def test_the_peer_address_is_used_when_nothing_is_trusted():
    assert effective_client_ip(_Req("203.0.113.7")) == "203.0.113.7"


def test_a_forwarded_header_is_ignored_by_default():
    req = _Req("127.0.0.1", {FORWARDED_FOR_HEADER: "198.51.100.5"})
    assert effective_client_ip(req) == "127.0.0.1"


def test_a_forwarded_header_from_loopback_is_used_when_the_hop_is_trusted(monkeypatch):
    monkeypatch.setenv(TRUST_LOOPBACK_ENV, "1")
    req = _Req("127.0.0.1", {FORWARDED_FOR_HEADER: "198.51.100.5"})
    assert effective_client_ip(req) == "198.51.100.5"


def test_a_forwarded_header_from_a_remote_peer_is_never_used(monkeypatch):
    """Otherwise any caller could pick an empty bucket by naming an address."""
    monkeypatch.setenv(TRUST_LOOPBACK_ENV, "1")
    req = _Req("203.0.113.7", {FORWARDED_FOR_HEADER: "198.51.100.5"})
    assert effective_client_ip(req) == "203.0.113.7"


@pytest.mark.parametrize("value", ["not-an-ip", "", "   ", "198.51.100.5, 10.0.0.1", "::ffff:zzz"])
def test_a_malformed_forwarded_value_falls_back_to_the_peer(monkeypatch, value):
    monkeypatch.setenv(TRUST_LOOPBACK_ENV, "1")
    req = _Req("127.0.0.1", {FORWARDED_FOR_HEADER: value})
    got = effective_client_ip(req)
    assert got in {"127.0.0.1", "10.0.0.1"}
    if "," in value:
        # A chain is read from the right, one trusted hop in: the leftmost entry is whatever the
        # caller chose to send. Here the chain is two long, so one hop in is "10.0.0.1".
        assert got == "10.0.0.1"
    else:
        assert got == "127.0.0.1"


# ---------------------------------------------------------------------------
# The trusted hop is counted from the RIGHT of the chain (Tier B review HIGH-2).
#
# Under standard append semantics (nginx `proxy_add_x_forwarded_for`, which HF's router uses) the
# leftmost entry is caller-supplied. Choosing it let a caller pick its own bucket, hand itself
# unlimited buckets, spend the whole global daily cap - after which the Space 429s every legitimate
# user for the rest of the UTC day - or aim a forged value at a real user's address.
# ---------------------------------------------------------------------------

def test_the_chain_is_read_from_the_right_not_the_left():
    assert address_from_chain("198.51.100.5, 203.0.113.9") == "203.0.113.9"


def test_a_forged_leftmost_entry_cannot_choose_the_bucket():
    """What the caller sent is "1.2.3.4"; what HF's router observed is the entry after it."""
    assert address_from_chain("1.2.3.4, 203.0.113.9") == "203.0.113.9"
    assert address_from_chain("1.2.3.4, 9.9.9.9, 203.0.113.9") == "203.0.113.9"


def test_a_chain_of_exactly_the_hop_count_is_the_whole_chain():
    """Every entry was appended by a trusted proxy, so one hop in is the leftmost - legitimately."""
    assert address_from_chain("203.0.113.9") == "203.0.113.9"
    assert address_from_chain("203.0.113.9, 10.0.0.1", hops=2) == "203.0.113.9"


def test_a_chain_shorter_than_the_hop_count_fails_closed(monkeypatch):
    """Nothing in the chain was appended by a hop we trust, so no address is taken from it."""
    assert address_from_chain("203.0.113.9", hops=2) is None
    monkeypatch.setenv(TRUST_LOOPBACK_ENV, "1")
    monkeypatch.setenv(TRUSTED_HOPS_ENV, "3")
    req = _Req("127.0.0.1", {FORWARDED_FOR_HEADER: "198.51.100.5, 10.0.0.1"})
    assert effective_client_ip(req) == "127.0.0.1"


def test_the_hop_count_is_configurable_and_a_bad_value_is_the_default(monkeypatch):
    monkeypatch.setenv(TRUSTED_HOPS_ENV, "2")
    assert address_from_chain("203.0.113.9, 10.0.0.1") == "203.0.113.9"
    for bad in ("0", "-1", "two", ""):
        monkeypatch.setenv(TRUSTED_HOPS_ENV, bad)
        assert address_from_chain("203.0.113.9, 10.0.0.1") == "10.0.0.1"


def test_a_non_literal_at_the_trusted_hop_is_not_a_bucket_key():
    """The "IP literal or nothing" rule still holds; unparsed text must never become a key."""
    assert address_from_chain("203.0.113.9, unknown") is None
    assert address_from_chain("203.0.113.9, ") is None
    assert address_from_chain("") is None


@pytest.mark.parametrize("hops,expected", [("1", "192.0.2.1"), ("2", "203.0.113.9"),
                                           ("3", "198.51.100.5"), ("4", "127.0.0.1")])
def test_the_api_applies_the_hop_count_to_the_forwarded_browser_chain(monkeypatch, hops, expected):
    """The header carries the browser's chain verbatim, so position -hops is the right entry (HIGH-A)."""
    monkeypatch.setenv(TRUST_LOOPBACK_ENV, "1")
    monkeypatch.setenv(TRUSTED_HOPS_ENV, hops)
    req = _Req("127.0.0.1", {FORWARDED_FOR_HEADER: "198.51.100.5, 203.0.113.9, 192.0.2.1"})
    assert effective_client_ip(req) == expected


def test_an_over_cap_forwarded_chain_is_ignored(monkeypatch):
    """Not truncated, ignored: cutting either end would move the entry at position -hops."""
    monkeypatch.setenv(TRUST_LOOPBACK_ENV, "1")
    by_chars = "x" * MAX_FORWARDED_CHAIN_CHARS + ", 203.0.113.9"
    by_entries = ",".join(["203.0.113.9"] * (MAX_FORWARDED_CHAIN_ENTRIES + 1))
    for value in (by_chars, by_entries):
        assert effective_client_ip(_Req("127.0.0.1", {FORWARDED_FOR_HEADER: value})) == "127.0.0.1"


@pytest.mark.parametrize("value", ["198.51.100.5,\n203.0.113.9", "203.0.113.9\r", "203.0.113.9\x00"])
def test_a_forwarded_chain_with_a_control_character_is_ignored(monkeypatch, value):
    monkeypatch.setenv(TRUST_LOOPBACK_ENV, "1")
    assert effective_client_ip(_Req("127.0.0.1", {FORWARDED_FOR_HEADER: value})) == "127.0.0.1"


def test_a_request_with_no_peer_has_no_address():
    assert effective_client_ip(_Req(None)) is None


def test_ipv6_loopback_is_loopback(monkeypatch):
    monkeypatch.setenv(TRUST_LOOPBACK_ENV, "1")
    req = _Req("::1", {FORWARDED_FOR_HEADER: "2001:db8::1"})
    assert effective_client_ip(req) == "2001:db8::1"


def test_both_chat_routes_apply_the_limit_before_any_work():
    """The 429 must come from the route itself, not from a provider call that already happened."""
    import inspect

    from mao.api import main

    for route in (main.chat, main.chat_stream_endpoint):
        source = inspect.getsource(route)
        head = source.split("check_rate_limit", 1)
        assert len(head) == 2, f"{route.__name__} does not call check_rate_limit"
        before = head[0]
        for forbidden in ("apply_input_guardrails", "graph.invoke", "_call_llm", "make_initial_state"):
            assert forbidden not in before, (
                f"{route.__name__} does {forbidden} before the rate limit"
            )
        assert "effective_client_ip" in source, f"{route.__name__} does not use the real address"
        assert "429" in source
