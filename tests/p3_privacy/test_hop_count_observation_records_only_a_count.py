"""The post-deploy hop-count observation records a count, and nothing else.

`MAO_TRUSTED_PROXY_HOPS` is a fact about the deployment, not about this code: how many proxies
HuggingFace puts in front of the Space cannot be known from inside it. Guessing it too high reads
a caller-supplied entry as the client address; too low discards the entry a proxy vouched for.
Owner-approved: one post-deploy observation, so the constant is set from a real measurement.

The observation is deliberately the weakest one that answers the question. **A count of entries in
the forwarded chain is not personal data; an address is** - and so is anything else a caller can
put in that header. This file is therefore the test that no value from the header can reach the
output: not an entry, not an address, not a hostname, not a token someone pasted there, not the
header's own text, under any header a caller can send.

Synthetic addresses only (RFC 5737 / RFC 3849 documentation ranges).
"""
from __future__ import annotations

import logging

import pytest

from mao.api import client_address as ca

# Each case: a header a caller could send, and the number of entries in it. Every probe token is
# at least four characters, so a substring match in the log cannot be a coincidence with the count.
HEADERS = [
    ("203.0.113.9", 1),
    ("198.51.100.5, 203.0.113.9", 2),
    ("198.51.100.5, 192.0.2.44, 203.0.113.9", 3),
    ("2001:db8::dead, 203.0.113.9", 2),
    ("nhs-9434765919, 203.0.113.9", 2),
    ("harold.nkemdirim@nhs.example.org, 203.0.113.9", 2),
    ("<script>alert(1138)</script>, 203.0.113.9", 2),
    ("Bearer sk-live-4821deadbeef, 203.0.113.9", 2),
    ("unknown, unknown, 203.0.113.9", 3),
    ("x" * 4096 + ", 203.0.113.9", 2),
]


class _Rendered(logging.Handler):
    """A root handler with a formatter: what a real deployment's handler would write."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


@pytest.fixture
def rendered():
    """A handler on the ROOT logger, so a record that propagates is covered too."""
    handler = _Rendered()
    root = logging.getLogger()
    previous = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield handler
    root.removeHandler(handler)
    root.setLevel(previous)


@pytest.fixture(autouse=True)
def fresh(monkeypatch, caplog):
    """A process that has not observed yet, and every log record captured."""
    ca.reset_hop_observation()
    monkeypatch.delenv(ca.TRUSTED_HOPS_ENV, raising=False)
    caplog.set_level(logging.DEBUG)
    yield
    ca.reset_hop_observation()


def _everything_a_handler_could_emit(records, rendered) -> str:
    """Every attribute of every record (so `extra=` values count), each record as a formatter renders
    it (so `exc_info` / `stack_info` count), and what the root handler actually wrote."""
    parts: list[str] = []
    for record in records:
        parts.append(record.getMessage())
        parts.append(str(record.msg))
        parts.extend(f"{key}={value!s}" for key, value in vars(record).items())
        parts.append(logging.Formatter().format(record))
    parts.extend(rendered.lines)
    return "\n".join(parts)


def _probe_tokens(header: str) -> list[str]:
    return [token.strip() for token in header.split(",") if len(token.strip()) >= 4]


@pytest.mark.parametrize("header,entries", HEADERS)
def test_the_observation_is_the_number_of_entries(header, entries):
    assert ca.observe_chain_length(header) == entries


@pytest.mark.parametrize("header,entries", HEADERS)
def test_the_observation_returns_an_integer_and_nothing_else(header, entries):
    observed = ca.observe_chain_length(header)
    assert type(observed) is int


@pytest.mark.parametrize("header,entries", HEADERS)
def test_no_part_of_the_header_reaches_the_output(header, entries, caplog, rendered):
    """The whole point of the check: a count may be recorded, a value may not.

    Inspects everything a handler could emit, not only the message: a value passed through
    `extra=`, `exc_info` or `stack_info` would otherwise leak past this test.
    """
    ca.observe_chain_length(header)

    records = caplog.records
    assert records, "the observation must produce exactly one record, not none"
    assert rendered.lines, "the record did not propagate to the root handler"
    emitted = _everything_a_handler_could_emit(records, rendered)

    for token in _probe_tokens(header):
        assert token not in emitted, f"the header value {token!r} reached the log: {emitted!r}"
    assert header not in emitted

    # Nothing derived from the header may be interpolated either: every argument is a number.
    for record in records:
        for arg in record.args or ():
            assert isinstance(arg, int) and not isinstance(arg, bool), (
                f"a non-numeric value was interpolated into the observation: {arg!r}"
            )

    # And the count itself is there, so the owner can actually read it.
    assert str(entries) in emitted


@pytest.mark.parametrize("header,entries", HEADERS)
def test_the_character_length_of_the_header_is_not_recorded(header, entries, caplog):
    """A count of entries answers the question. The header's size is not part of it."""
    ca.observe_chain_length(header)
    emitted = "\n".join(r.getMessage() for r in caplog.records)
    assert str(len(header)) not in emitted.replace(str(entries), "", 1) or len(header) == entries


def test_it_records_at_most_once_per_process(caplog):
    """A log line per request would be a per-request record of chain shapes. One is enough."""
    for _ in range(50):
        ca.observe_chain_length("198.51.100.5, 203.0.113.9")
    assert len([r for r in caplog.records if "forwarded chain" in r.getMessage()]) == 1


def test_it_keeps_counting_after_the_record_is_made():
    """The count is the return value; only the logging is once-per-process."""
    assert ca.observe_chain_length("198.51.100.5, 203.0.113.9") == 2
    assert ca.observe_chain_length("1.1.1.1, 2.2.2.2, 198.51.100.5") == 3


@pytest.mark.parametrize("header", ["", "   ", ",", " , , "])
def test_nothing_is_observed_when_there_is_nothing_to_observe(header, caplog):
    assert ca.observe_chain_length(header) is None
    assert not [r for r in caplog.records if "forwarded chain" in r.getMessage()]


def test_the_record_names_the_constant_the_owner_has_to_set(caplog):
    ca.observe_chain_length("198.51.100.5, 203.0.113.9")
    emitted = "\n".join(r.getMessage() for r in caplog.records)
    assert ca.TRUSTED_HOPS_ENV in emitted


# ---------------------------------------------------------------------------
# The observation has to be reachable from one real request, not only from a unit test.
# ---------------------------------------------------------------------------


class _Request:
    def __init__(self, peer: str, headers: dict[str, str]) -> None:
        self.client = type("C", (), {"host": peer})()
        self.headers = headers


def test_a_single_request_through_the_api_produces_the_observation(monkeypatch, caplog):
    monkeypatch.setenv(ca.TRUST_LOOPBACK_ENV, "1")
    request = _Request("127.0.0.1",
                       {ca.FORWARDED_FOR_HEADER: "198.51.100.5, 203.0.113.9"})
    assert ca.effective_client_ip(request) == "203.0.113.9"
    observations = [r for r in caplog.records if "forwarded chain" in r.getMessage()]
    assert len(observations) == 1
    assert "2 entries" in observations[0].getMessage()
    assert "198.51.100.5" not in observations[0].getMessage()
    assert "203.0.113.9" not in observations[0].getMessage()


def test_the_observation_counts_the_browser_chain_not_a_single_address(monkeypatch, caplog):
    """HIGH-B: the UI used to forward ONE address, so the observation always said 1 entry.

    The count must be of the browser-facing `X-Forwarded-For`, which is what tells the owner how
    many proxies HF puts in front of the Space. Driven through the UI's own header builder.
    """
    import app.streamlit_app as ui

    monkeypatch.setenv(ca.TRUST_LOOPBACK_ENV, "1")
    monkeypatch.setenv(ca.TRUSTED_HOPS_ENV, "2")
    monkeypatch.setattr(ui, "_request_headers",
                        lambda: {"X-Forwarded-For": "198.51.100.5, 203.0.113.9, 192.0.2.1"})
    assert ca.effective_client_ip(_Request("127.0.0.1", ui._chat_headers())) == "203.0.113.9"
    observations = [r for r in caplog.records if "forwarded chain" in r.getMessage()]
    assert len(observations) == 1
    message = observations[0].getMessage()
    assert "3 entries" in message
    for address in ("198.51.100.5", "203.0.113.9", "192.0.2.1"):
        assert address not in message


def test_an_over_cap_chain_is_not_observed(monkeypatch, caplog):
    monkeypatch.setenv(ca.TRUST_LOOPBACK_ENV, "1")
    over = ",".join(["203.0.113.9"] * (ca.MAX_FORWARDED_CHAIN_ENTRIES + 1))
    assert ca.effective_client_ip(_Request("127.0.0.1", {ca.FORWARDED_FOR_HEADER: over})) == "127.0.0.1"
    assert not [r for r in caplog.records if "forwarded chain" in r.getMessage()]


def test_a_request_with_no_forwarded_header_observes_nothing(monkeypatch, caplog):
    monkeypatch.setenv(ca.TRUST_LOOPBACK_ENV, "1")
    assert ca.effective_client_ip(_Request("127.0.0.1", {})) == "127.0.0.1"
    assert not [r for r in caplog.records if "forwarded chain" in r.getMessage()]
