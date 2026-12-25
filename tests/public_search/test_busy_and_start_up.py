"""Owner rulings on the eighth run, 2026-12-18, point 4.

A busy reranker shows a true busy message ("Many people are searching right now. Please try again in a minute."),
not "PubMed cannot be reached" (review MEDIUM-1). The reranker is loaded at start-up, not on the first question
(review MEDIUM-2); start-up time and memory are measured in the in-image test.
"""

from __future__ import annotations

import threading

import pytest

from mao.public_search import display, pubmed, rerank, respond

BUSY_TEXT = "Many people are searching right now. Please try again in a minute."


def _studies(n: int) -> list[pubmed.Study]:
    return [pubmed.Study(str(i), f"Dabigatran in atrial fibrillation {i}.", "J", "2020", ("Randomized Controlled Trial",),
                         (("CONCLUSIONS", "It helped."),), ()) for i in range(n)]


def _answer_when(monkeypatch, error: Exception) -> dict:
    def chosen(question, studies, *_):
        raise error

    monkeypatch.setattr(rerank, "chosen", chosen)
    monkeypatch.setattr(respond, "_pubmed_section", lambda query: (_studies(2), display.SHOWN))
    monkeypatch.setattr(respond, "_library_section", lambda query: ([], display.EMPTY))
    return respond.answer("Does dabigatran prevent stroke in atrial fibrillation?")


def test_the_busy_message_is_the_owners_wording():
    assert display.BUSY == BUSY_TEXT


def test_a_busy_reranker_says_many_people_are_searching_not_that_pubmed_is_down(monkeypatch):
    result = _answer_when(monkeypatch, rerank.RerankBusy("busy"))
    assert BUSY_TEXT in result["response"]
    assert display.PUBMED_DOWN not in result["response"]
    assert result["metadata"]["evidence_search"]["pubmed"] == display.BUSY_STATE
    assert result["metadata"]["evidence_search"]["studies"] == []


def test_a_reranker_that_cannot_run_still_shows_nothing_and_says_pubmed_is_down(monkeypatch):
    result = _answer_when(monkeypatch, rerank.RerankUnavailable("the scorer cannot be loaded"))
    assert display.PUBMED_DOWN in result["response"] and BUSY_TEXT not in result["response"]
    assert result["metadata"]["evidence_search"]["pubmed"] == display.UNAVAILABLE


def test_busy_is_a_kind_of_unavailable_so_any_other_handler_still_fails_closed():
    assert issubclass(rerank.RerankBusy, rerank.RerankUnavailable)


def test_a_third_question_and_a_wait_past_the_bound_are_both_busy(monkeypatch):
    monkeypatch.setattr(rerank, "MAX_WAIT_SECONDS", 0.05)
    with rerank._turn:
        with pytest.raises(rerank.RerankBusy):
            rerank.chosen("q", _studies(3))
    taken = [rerank._slots.acquire(blocking=False) for _ in range(1 + rerank.MAX_WAITING)]
    try:
        assert all(taken)
        with pytest.raises(rerank.RerankBusy):
            rerank.chosen("q", _studies(3))
    finally:
        for _ in taken:
            rerank._slots.release()


def test_warm_loads_the_scorer_once_and_scores_once(monkeypatch):
    loads, scores = [], []
    monkeypatch.setattr(rerank, "_load", lambda: loads.append(1) or (None, None, None))
    monkeypatch.setattr(rerank, "_score", lambda question, texts: scores.append(list(texts)) or [0.0] * len(texts))
    seconds = rerank.warm()
    assert loads == [1] and len(scores) == 1 and seconds >= 0.0


def test_warm_fails_closed_without_raising_when_the_scorer_cannot_load(monkeypatch):
    def broken():
        raise rerank.RerankUnavailable("the scorer cannot be loaded")

    monkeypatch.setattr(rerank, "_load", broken)
    assert rerank.warm() is None


def test_the_api_loads_the_public_reranker_at_start_up_on_a_public_space(monkeypatch):
    from mao.api import main

    warmed = threading.Event()
    monkeypatch.setattr(main, "on_public_space", lambda: True)
    monkeypatch.setattr(rerank, "warm", lambda: warmed.set() or 1.0)
    main._warm_public_reranker()
    assert warmed.is_set()


def test_the_api_does_not_load_the_public_reranker_off_a_public_space(monkeypatch):
    from mao.api import main

    monkeypatch.setattr(main, "on_public_space", lambda: False)
    monkeypatch.setattr(rerank, "warm", lambda: pytest.fail("loaded off a public Space"))
    main._warm_public_reranker()
