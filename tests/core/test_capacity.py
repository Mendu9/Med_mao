"""P11 1.2: the public demo's capacity. Owner, 2026-12-13 (OD-P11-3): when PubMed fails or NCBI's pace is full, the
library results are shown with "PubMed cannot be reached right now"; a question is never refused for it.

What is left to refuse: an operator's pause, and one client holding more than its share. PubMed's reachability is
kept here, from what the PubMed client reports, so that an outage is not retried by every visitor.
Driven with a fake clock; no request leaves.
"""
from __future__ import annotations

import pytest

from mao.core import capacity
from mao.providers.registry import PUBLIC_DEMO_REVIEWS, REVIEW_MODELS_ENV


@pytest.fixture(autouse=True)
def public_demo(monkeypatch):
    monkeypatch.setenv(REVIEW_MODELS_ENV, PUBLIC_DEMO_REVIEWS)
    monkeypatch.delenv(capacity.CHECK_ENV, raising=False)
    monkeypatch.delenv(capacity.PAUSE_ENV, raising=False)
    clock = {"now": 1_000.0}
    monkeypatch.setattr(capacity, "_clock", lambda: clock["now"])
    capacity.reset()
    yield clock
    capacity.reset()


def test_two_failures_in_a_row_mark_pubmed_unreachable_for_a_minute(public_demo) -> None:
    capacity.note_pubmed(False)
    assert capacity.pubmed_reachable()                       # one failure is not an outage
    capacity.note_pubmed(False)
    assert not capacity.pubmed_reachable()
    public_demo["now"] += capacity.UNREACHABLE_SECONDS + 1
    assert capacity.pubmed_reachable()


def test_a_success_clears_the_outage() -> None:
    capacity.note_pubmed(False)
    capacity.note_pubmed(False)
    capacity.note_pubmed(True)
    assert capacity.pubmed_reachable()


def test_neither_an_outage_nor_many_visitors_refuses_a_question() -> None:
    capacity.note_pubmed(False)
    capacity.note_pubmed(False)
    tickets = [capacity.admit(client=f"198.51.100.{n}") for n in range(30)]
    for ticket in tickets:
        ticket.release()


def test_one_client_cannot_hold_every_place() -> None:
    held = [capacity.admit(client="203.0.113.9") for _ in range(capacity.MAX_PER_CLIENT)]
    with pytest.raises(capacity.CapacityRefused) as refused:
        capacity.admit(client="203.0.113.9")
    assert refused.value.kind == "busy" and refused.value.message == capacity.BUSY_MESSAGE
    other = capacity.admit(client="198.51.100.4")            # another visitor still gets in
    held[0].release()
    held[0].release()                                         # a second release frees nothing more
    again = capacity.admit(client="203.0.113.9")             # and a released place is the client's again
    for ticket in (*held, other, again):
        ticket.release()


def test_new_searches_can_be_paused_by_the_operator(monkeypatch) -> None:
    monkeypatch.setenv(capacity.PAUSE_ENV, "1")
    with pytest.raises(capacity.CapacityRefused) as refused:
        capacity.admit()
    assert refused.value.kind == "paused"
    assert "saved searches" in refused.value.message and refused.value.retry_after == 3_600
    monkeypatch.setenv(capacity.PAUSE_ENV, "0")
    capacity.admit().release()


def test_off_the_public_demo_nothing_is_refused(monkeypatch) -> None:
    monkeypatch.delenv(REVIEW_MODELS_ENV)
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE"):
        monkeypatch.delenv(name, raising=False)
    for _ in range(20):
        capacity.admit(client="203.0.113.9")


def test_the_check_is_on_wherever_the_process_is_a_public_space(monkeypatch) -> None:
    monkeypatch.setenv(REVIEW_MODELS_ENV, "safeguard")
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE"):
        monkeypatch.delenv(name, raising=False)
    assert capacity.check_enabled() is False
    monkeypatch.setenv("SPACE_ID", "owner/space")
    assert capacity.check_enabled() is True


def test_every_message_offers_the_saved_searches_and_carries_nothing_of_the_question() -> None:
    for kind in ("busy", "day", "paused"):
        refused = capacity.CapacityRefused(kind)
        assert "saved searches" in refused.message and str(refused) == refused.message
    for gone in ("unreachable", "minute"):
        with pytest.raises(ValueError):
            capacity.CapacityRefused(gone)
