"""P11 M-1 and OD-P11-3: the PubMed client reports each request to `mao.core.capacity`, and an outage it knows of
is not retried by every visitor. On a PubMed failure, an outage or a full NCBI queue the route still answers, with
the library results and the fixed line "PubMed cannot be reached right now"; nothing is refused for it.
"""
from __future__ import annotations

import httpx
import pytest

from mao.core import capacity
from mao.public_search import display, pubmed
from tests.public_search.test_public_routes import NEAR, QUERY, _text, public, site  # noqa: F401 - fixtures

ROUTES = ("/chat", "/chat/stream")


@pytest.fixture
def ncbi(monkeypatch):
    """The NCBI transport, failing with 503 until told otherwise; each call is counted."""
    state = {"calls": 0, "status": 503}

    def respond(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        return httpx.Response(state["status"], content=b'{"esearchresult": {"idlist": []}}')

    monkeypatch.setattr(pubmed, "_transport", httpx.MockTransport(respond))
    monkeypatch.setattr(pubmed, "_wait_your_turn", lambda: None)
    capacity.reset()
    yield state
    capacity.reset()


def _get() -> None:
    pubmed.http_get(f"{pubmed.ESEARCH_URL}?db=pubmed&term=aspirin")


def test_two_failed_requests_and_pubmed_is_not_asked_again_for_a_while(ncbi) -> None:
    for _ in range(capacity.FAILURES_TO_MARK):
        with pytest.raises(pubmed.PubMedUnavailable):
            _get()
    assert ncbi["calls"] == capacity.FAILURES_TO_MARK and not capacity.pubmed_reachable()
    with pytest.raises(pubmed.PubMedUnavailable):
        _get()
    assert ncbi["calls"] == capacity.FAILURES_TO_MARK          # the outage is known: nothing was sent


def test_a_success_in_between_keeps_pubmed_reachable(ncbi) -> None:
    with pytest.raises(pubmed.PubMedUnavailable):
        _get()
    ncbi["status"] = 200
    _get()
    ncbi["status"] = 503
    with pytest.raises(pubmed.PubMedUnavailable):
        _get()
    assert capacity.pubmed_reachable()


def test_a_full_queue_or_a_foreign_host_is_not_counted_as_pubmed_down(ncbi, monkeypatch) -> None:
    def full():
        raise pubmed.PubMedUnavailable("busy")

    monkeypatch.setattr(pubmed, "_wait_your_turn", full)
    for _ in range(3):
        with pytest.raises(pubmed.PubMedUnavailable):
            _get()
        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed.http_get("https://example.org/esearch.fcgi")
    assert ncbi["calls"] == 0 and capacity.pubmed_reachable()


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("cause", ["outage", "queue"])
def test_the_library_is_shown_with_the_fixed_line_not_a_refusal(site, route, cause, monkeypatch) -> None:
    client, network, _ = site
    if cause == "outage":
        for _ in range(capacity.FAILURES_TO_MARK):
            capacity.note_pubmed(False)
    else:
        def full():
            raise pubmed.PubMedUnavailable("busy")

        monkeypatch.setattr(pubmed, "_wait_your_turn", full)
    response = client.post(route, json={"query": QUERY})
    assert response.status_code == 200
    text = _text(route, response)
    assert display.PUBMED_DOWN in text and NEAR in text
    assert network.hosts == []                                  # nothing was sent to NCBI
