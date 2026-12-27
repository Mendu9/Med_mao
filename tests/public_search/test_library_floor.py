"""A library passage is shown only when the ranking model says it fits the question (ruling of 2026-12-27)."""
import math

import pytest

from mao.public_search import display, library, pubmed, rerank, respond

QUESTION = "does exercise lower blood pressure"
GOOD, POOR = "Exercise lowered blood pressure in adults.", "Blood pressure cuffs come in several sizes."


@pytest.fixture
def scores(monkeypatch):
    """The library finds both passages, PubMed nothing; the scorer gives what the test says."""
    given = {GOOD: rerank.PASSAGE_FLOOR, POOR: rerank.PASSAGE_FLOOR - 0.1}
    monkeypatch.setattr(pubmed, "search", lambda *_a, **_k: [])
    monkeypatch.setattr(library, "passages", lambda *_a, **_k: [library.Passage(t, "Reviewed library", 0.9) for t in given])
    monkeypatch.setattr(rerank, "_score", lambda _question, texts: [given[t] for t in texts])
    return given


def _shown(result):
    search = result["metadata"]["evidence_search"]
    return [p["text"] for p in search["passages"]], search["library"], result["response"]


def test_only_a_passage_at_the_floor_is_shown(scores):
    texts, state, page = _shown(respond.answer(QUESTION))
    assert (texts, state) == ([GOOD], display.SHOWN)
    assert "cuffs" not in page


def test_with_none_left_the_page_says_that_nothing_matches(scores):
    scores[GOOD] = 0.0
    texts, state, page = _shown(respond.answer(QUESTION))
    assert (texts, state) == ([], display.EMPTY)
    assert display.NO_MATCH in page and display.LIBRARY_HEADING not in page


@pytest.mark.parametrize("fault", [rerank.RerankBusy("busy"), rerank.RerankUnavailable("down"), math.nan])
def test_an_unchecked_passage_is_never_shown(scores, monkeypatch, fault):
    def score(_question, texts):
        if isinstance(fault, Exception):
            raise fault
        return [fault for _ in texts]

    monkeypatch.setattr(rerank, "_score", score)
    texts, state, page = _shown(respond.answer(QUESTION))
    assert (texts, state) == ([], display.UNCHECKED)
    assert display.LIBRARY_NOT_CHECKED in page and GOOD[:-1] not in page


def test_a_question_refused_its_turn_does_not_wait_again(scores, monkeypatch):
    def busy(*_a, **_k):
        raise rerank.RerankBusy("busy")

    asked = []
    monkeypatch.setattr(rerank, "chosen", busy)
    monkeypatch.setattr(rerank, "fitting", lambda *a: asked.append(a))
    texts, state, page = _shown(respond.answer(QUESTION))
    assert (texts, state, asked) == ([], display.UNCHECKED, [])
    assert display.BUSY in page


def test_the_passages_take_the_same_turn_as_the_studies(scores, monkeypatch):
    monkeypatch.setattr(rerank, "MAX_WAIT_SECONDS", 0.05)
    with rerank._my_turn(), pytest.raises(rerank.RerankBusy):
        rerank.fitting(QUESTION, [GOOD])
    assert rerank.fitting(QUESTION, [GOOD, POOR]) == [True, False]
