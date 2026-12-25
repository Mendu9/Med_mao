"""Owner rulings on the dev benchmark (2026-12-18), point 5: two faults the benchmark found, fixed test-first.

1. The masker hid the "1" of a serotonin receptor subtype list ("5-HT1B/1D") in a field that names a medicine, and
   the dose check then read the "5" beside the marker as an amount. A subtype list after "5-HT" is a name; a dose
   beside it is still hidden.
2. The wrong-medicine check did not read a class written with an apostrophe ("ARB's") as the class.
"""
from __future__ import annotations

import pytest

from mao.public_search import doses
from tests.public_search import no_dose
from tests.public_search.no_wrong_medicine import wrong_medicine

M = doses.MARKER
TRIPTANS = ("Triptans (serotonin, 5-HT1B/1D agonists) in migraine: detailed results and methods of a meta-analysis "
            "of 53 trials.")


@pytest.mark.parametrize("text", [
    TRIPTANS,
    "Triptans 5-HT1B/1D",
    "Do 5-HT2A/2C antagonists such as quetiapine help?",
    "triptans and other 5-HT1B/1D/1F agonists",
])
def test_a_receptor_subtype_list_is_a_name(text: str) -> None:
    assert doses.hide(text) == text
    assert no_dose.amounts(doses.hide(text)) == []


@pytest.mark.parametrize("text, hidden", [
    ("Triptans 5-HT1B/1D agonists: sumatriptan 50 mg was compared", "50"),
    ("sumatriptan 5-HT1B/1D 100 mg", "100"),
    ("zolmitriptan 2.5/5 mg in migraine", "2.5"),
    ("sumatriptan 6 mg/0.5 mL", "6"),
])
def test_a_dose_beside_a_subtype_list_is_still_hidden(text: str, hidden: str) -> None:
    shown = doses.hide(text)
    assert M in shown
    assert hidden not in shown.replace(M, "")
    assert no_dose.amounts(shown) == []


# --- the subtype list in brackets (OPEN_ISSUES A24 follow-up, C2 ruling 5, 2026-12-24) ---------------------------------

@pytest.mark.parametrize("name", ["5-HT(1B/1D)", "5-HT(1D)", "5-HT(2A/2C)", "5-HT(1B/1D/1F)", "5-ht(1B/1D)"])
def test_a_receptor_subtype_list_in_brackets_is_a_name(name: str) -> None:
    shown = doses.hide(f"The {name} receptor agonist sumatriptan 50 mg reduced headache")
    assert shown == f"The {name} receptor agonist sumatriptan {M} reduced headache"
    assert no_dose.amounts(shown) == []


@pytest.mark.parametrize("name", ["5-HT(1B/1D)", "5-HT(1D)", "5-HT1B/1D", "5-HT2A/2C"])
@pytest.mark.parametrize("mark", [".", ",", ";", ")", ". Sumatriptan", ", an agonist"])
def test_a_subtype_list_before_punctuation_is_a_name(name: str, mark: str) -> None:
    shown = doses.hide(f"Sumatriptan 50 mg acts on {name}{mark}")
    assert shown == f"Sumatriptan {M} acts on {name}{mark}"
    assert no_dose.amounts(shown) == []


@pytest.mark.parametrize("text, hidden", [
    ("sumatriptan 5-HT(1B/1D).5 mg", "5 mg"),
    ("sumatriptan 5-HT(1B/1D),50 mg", "50"),
    ("sumatriptan 5-HT1B/2.5 mg", "2.5"),
    ("sumatriptan 5-HT(1B/1D) (50/100 mg)", "50"),
    ("sumatriptan 5-HT(1B/1D) 100", "100"),
    ("5-HT(50/100 mg) sumatriptan", "50"),
    ("sumatriptan 5-HT(50/100)", "50"),
    ("sumatriptan 5-HT(1b/2d) daily", "2"),       # a subtype is a capital letter
    ("sumatriptan 5-HT(1B/100)", "100"),
    ("sumatriptan 5-HT(1B/1D)25 mg", "25"),
    ("sumatriptan 5 mg-HT(1B/1D)", "5 mg"),
])
def test_a_dose_in_or_beside_the_brackets_is_still_hidden(text: str, hidden: str) -> None:
    shown = doses.hide(text)
    assert M in shown and hidden not in shown.replace(M, "")


QUESTION = "Are ARBs better than ACE inhibitors at preventing strokes?"
TITLE = ("Are ACE-inhibitors or ARB's still needed for cardiovascular prevention in high risk patients? Insights from "
         "profess and transcend.")


def test_a_class_with_an_apostrophe_is_read_as_the_class() -> None:
    assert wrong_medicine(QUESTION, [TITLE]) == []
    assert wrong_medicine(QUESTION, [TITLE.replace("ARB's", "ARB’s")]) == []


def test_the_apostrophe_does_not_excuse_a_missing_class() -> None:
    assert wrong_medicine(QUESTION, ["Are ACE-inhibitors still needed? Bob's insights."]) != []


# --- points 2 and 3: the two floors, the candidate cut, one rerank at a time -------------------------------------

import threading  # noqa: E402
import time  # noqa: E402

from mao.public_search import pubmed, rerank  # noqa: E402


def _studies(count: int) -> list[pubmed.Study]:
    return [pubmed.Study(pmid=str(i), title=f"Study {i}", journal="J", year="2020", shown_types=("Randomized Controlled Trial",),
                         conclusions=(), abstract=()) for i in range(1, count + 1)]


def _scored(monkeypatch, scores: list[float]) -> None:
    monkeypatch.setattr(rerank, "_score", lambda question, texts: scores[:len(texts)])


@pytest.fixture
def floors(monkeypatch) -> None:
    """Two distinct floors, whatever the calibrated values are."""
    monkeypatch.setattr(rerank, "LOW_FLOOR", 1.0)
    monkeypatch.setattr(rerank, "HIGH_FLOOR", 3.0)


def test_the_top_study_needs_only_the_low_floor(monkeypatch, floors) -> None:
    _scored(monkeypatch, [rerank.HIGH_FLOOR - 0.1, rerank.LOW_FLOOR + 0.5, rerank.LOW_FLOOR])
    assert [s.pmid for s in rerank.chosen("q", _studies(3))] == ["1"]


def test_further_studies_need_the_high_floor(monkeypatch, floors) -> None:
    _scored(monkeypatch, [rerank.HIGH_FLOOR + 3, rerank.HIGH_FLOOR + 2, rerank.HIGH_FLOOR, rerank.HIGH_FLOOR - 0.1])
    assert [s.pmid for s in rerank.chosen("q", _studies(4))] == ["1", "2", "3"]


def test_nothing_is_shown_when_the_top_study_misses_the_low_floor(monkeypatch, floors) -> None:
    _scored(monkeypatch, [rerank.LOW_FLOOR - 0.1] * 3)
    assert rerank.chosen("q", _studies(3)) == []


def test_at_most_five_are_shown(monkeypatch, floors) -> None:
    _scored(monkeypatch, [rerank.HIGH_FLOOR + 10 - i for i in range(8)])
    assert len(rerank.chosen("q", _studies(8))) == 5


def test_only_the_first_candidates_in_best_match_order_are_scored(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(rerank, "_score", lambda q, texts: seen.append(len(texts)) or [0.0] * len(texts))
    rerank.chosen("q", _studies(rerank.CANDIDATES + 7))
    assert seen == [rerank.FIRST_READ]  # (none has a published comment, so none is read again)


def test_the_chosen_setting_and_floors() -> None:
    """Owner ruling on the tuning (2026-12-18), point 1: 40 candidates, 192 tokens, fp32, floors 1.5 / 12.0."""
    assert (rerank.CANDIDATES, rerank.MAX_LENGTH, rerank.PRECISION) == (40, 192, "fp32")
    assert (rerank.LOW_FLOOR, rerank.HIGH_FLOOR) == (1.5, 12.0)
    assert rerank.CANDIDATES == pubmed.MAX_CANDIDATES == 40  # the texts scored for a question, both readings together


def _blocking_scorer(monkeypatch) -> tuple[threading.Event, threading.Event]:
    started, release = threading.Event(), threading.Event()

    def slow(question, texts):
        started.set()
        assert release.wait(5)
        return [20.0] * len(texts)

    monkeypatch.setattr(rerank, "_score", slow)
    return started, release


def _until(condition) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_one_rerank_runs_at_a_time(monkeypatch) -> None:
    running, overlap = [0], [False]

    def slow(question, texts):
        running[0] += 1
        overlap[0] |= running[0] > 1
        time.sleep(0.05)
        running[0] -= 1
        return [0.0] * len(texts)

    monkeypatch.setattr(rerank, "_score", slow)
    threads = [threading.Thread(target=rerank.chosen, args=("q", _studies(3))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not overlap[0]


def test_a_question_waits_behind_one_rerank_and_is_then_ranked(monkeypatch) -> None:
    started, release = _blocking_scorer(monkeypatch)
    results: dict[str, list] = {}
    first = threading.Thread(target=lambda: results.setdefault("first", rerank.chosen("q", _studies(2))))
    second = threading.Thread(target=lambda: results.setdefault("second", rerank.chosen("q", _studies(2))))
    first.start()
    assert started.wait(5)
    second.start()
    _until(lambda: rerank._slots._value == 0)  # the second is waiting for its turn
    release.set()
    first.join(5)
    second.join(5)
    assert [s.pmid for s in results["first"]] == [s.pmid for s in results["second"]] == ["1", "2"]


def test_a_third_question_is_refused_as_busy_at_once(monkeypatch) -> None:
    started, release = _blocking_scorer(monkeypatch)
    first = threading.Thread(target=rerank.chosen, args=("q", _studies(2)))
    second = threading.Thread(target=rerank.chosen, args=("q", _studies(2)))
    first.start()
    assert started.wait(5)
    second.start()
    _until(lambda: rerank._slots._value == 0)
    began = time.monotonic()
    try:
        with pytest.raises(rerank.RerankUnavailable, match="busy"):
            rerank.chosen("q", _studies(2))
        assert time.monotonic() - began < 0.5  # refused without waiting
    finally:
        release.set()
        first.join(5)
        second.join(5)


def test_a_wait_past_the_bound_is_refused_as_busy(monkeypatch) -> None:
    monkeypatch.setattr(rerank, "MAX_WAIT_SECONDS", 0.05)
    with rerank._turn:
        with pytest.raises(rerank.RerankUnavailable, match="busy"):
            rerank.chosen("q", _studies(3))
    assert rerank._slots._value == 1 + rerank.MAX_WAITING  # the refused question gave its place back


def test_a_busy_reranker_shows_the_busy_message(monkeypatch) -> None:
    """Superseded by the owner's rulings on the eighth run, point 4: a true busy message, not "PubMed cannot be
    reached" (tests/public_search/test_busy_and_start_up.py)."""
    from mao.public_search import display, respond

    def busy(question, studies, *_):
        raise rerank.RerankBusy("busy")

    monkeypatch.setattr(rerank, "chosen", busy)
    monkeypatch.setattr(respond, "_pubmed_section", lambda query: (_studies(2), display.SHOWN))
    monkeypatch.setattr(respond, "_library_section", lambda query: ([], display.EMPTY))
    text = respond.answer("Does dabigatran prevent stroke in atrial fibrillation?")["response"]
    assert display.BUSY in text and display.PUBMED_DOWN not in text


def test_a_score_that_is_not_a_number_fails_closed(monkeypatch) -> None:
    """Review LOW-1: a NaN compares false with any floor, so it would pass `score < floor`; it shows nothing."""
    _scored(monkeypatch, [float("nan"), 20.0])
    with pytest.raises(rerank.RerankUnavailable):
        rerank.chosen("q", _studies(2))
