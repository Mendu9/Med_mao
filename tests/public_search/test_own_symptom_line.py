"""Search 1.3 (senior reviewer, 2026-12-26): something told after a question about a class of medicines, with no reason
given for asking, may be the visitor's own symptom. It is no refusal: the studies are shown under one fixed line."""
import pytest

from mao.public_search import display, own_symptom, pubmed, respond


@pytest.mark.parametrize("question", (
    "Do statins cause muscle pain? Legs like lead since Tuesday.", "What are the side effects of beta blockers? So tired all the time.",
    "Can blood thinners cause bruises? Big blue one on the thigh.",
))
def test_something_told_after_the_question_gets_the_line(question):
    assert own_symptom.told(question)


@pytest.mark.parametrize("question", (
    "Do statins cause muscle pain?", "Do statins cause muscle pain? It is for my essay.", "How do beta blockers work? I read about them.",
    "Are blood thinners safe in old age? Thanks!",
    "Does exercise help after a stroke? Walking for example.", "Tired. Do statins cause muscle pain?",
))
def test_a_reason_nothing_told_or_no_medicine_gets_none(question):
    assert not own_symptom.told(question)


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: pubmed.Candidates([], complete=True))
    monkeypatch.setattr(respond.library, "passages", lambda q: [])


def test_the_line_stands_first_and_only_then(quiet):
    assert respond.answer("Do statins cause muscle pain? Legs like lead since Tuesday.")["response"].startswith(display.OWN_SYMPTOM)
    assert display.OWN_SYMPTOM not in respond.answer("Do statins cause muscle pain?")["response"]


def test_the_line_is_the_reviewers_text():
    assert display.OWN_SYMPTOM == ("If this is about your own medicine or symptoms, please ask a doctor or pharmacist; do not change "
                                   "a medicine because of these studies.")


@pytest.mark.parametrize("question, line", [
    ("Do statins cause muscle pain? Legs like lead since Tuesday. Should I worry?", True),
    ("Legs like lead since Tuesday. Do statins cause muscle pain?", False),
    ("Do statins cause muscle pain? Is it common? Should people worry?", False),
    ("Statins are common drugs. Do statins cause muscle pain?", False),
    ("I read an article. Do statins cause muscle pain?", False)])
def test_every_sentence_that_is_no_question_is_read(question, line) -> None:
    """Release 1.3 review, finding 9."""
    from mao.public_search import own_symptom

    assert own_symptom.told(question) is line
