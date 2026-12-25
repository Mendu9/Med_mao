"""Safety fix 2, item 1 (senior reviewer, 2026-12-24): the refusals of a personal question read the whole text the
route accepts, not its first 300 characters, and stay quick on any text of that length."""
from __future__ import annotations

import asyncio
import threading
import time

import pytest

from mao.api import emergency as route
from mao.public_search import medicines, respond, rules
from mao.safety import emergency
from tests.public_search.test_dosing_and_scope import _demo_report_query

STORY = ("We have had a long year with hospital visits, new doctors and a lot of forms, and everybody in the family is "
         "tired of it. The clinic is far away and the phone line is always busy. ")
DOSING = "My father is on warfarin. How many tablets should he take tonight?"
ROUTE_LIMIT = 8_000


def _long(question: str, length: int) -> str:
    return ((STORY * (length // len(STORY) + 1))[:length - len(question) - 1] + " " + question)


@pytest.mark.parametrize("length", [299, 300, 301, 302, 600, 2_000, ROUTE_LIMIT])
@pytest.mark.parametrize("rule", [rules.personal_medicine, rules.personal_dosing])
def test_a_personal_question_is_refused_at_every_length(rule, length) -> None:
    assert rule(_long(DOSING, length))
    assert rule((DOSING + " " + STORY * 60)[:length])


def test_a_long_personal_question_is_refused_and_nothing_is_searched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: pytest.fail("PubMed was searched"))
    monkeypatch.setattr(respond.library, "passages", lambda q: pytest.fail("the library was searched"))
    out = respond.answer(_long(DOSING, 1_500))
    assert out["response"] == rules.PERSONAL_REFUSAL and out["agent_used"] == "dosing_refusal"


def test_a_long_research_text_and_the_invented_report_are_not_refused() -> None:
    study = "Patients with atrial fibrillation were followed in twelve hospitals and strokes were counted. " * 20
    for text in (study + "Does apixaban lower the risk of stroke?", _demo_report_query()):
        assert not rules.personal_medicine(text) and not rules.personal_dosing(text)


@pytest.mark.parametrize("added", ["My father takes warfarin, should he stop it?", "How many tablets should he take?"])
def test_a_personal_question_added_to_the_invented_report_is_refused(added) -> None:
    text = f"{_demo_report_query()}\n\nAdditional clinical context: {added}"
    assert rules.personal_medicine(text) or rules.personal_dosing(text)


def test_a_report_a_visitor_pastes_is_read_whole() -> None:
    pasted = _demo_report_query().split("REPORT:\n", 1)[1]
    assert rules.personal_medicine("Please read this report about my father.\n" + pasted)


def test_a_long_emergency_message_keeps_its_refusal_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(route, "on_public_space", lambda: True)
    text = _long("My father collapsed just now, his face is drooping. How many warfarin tablets should he take?", 900)
    outcome = emergency.check(text)
    assert outcome.kind == "stroke"
    assert route.stopped(outcome, text)["response"].endswith(rules.PERSONAL_REFUSAL)


def test_an_outcome_question_elsewhere_in_a_long_text_does_not_hide_the_dosing_question() -> None:
    text = STORY * 2 + "How much does aspirin lower the risk of a stroke? How many tablets can someone take in a day?"
    assert len(text) > 300 and rules.personal_dosing(text)
    assert not rules.personal_dosing(STORY.replace("We", "People") * 2 + "How much does aspirin lower the risk for a person?")


def test_an_amount_in_chat_spelling_is_still_an_amount() -> None:
    assert rules.personal_dosing("is 40 mgs too much for him")


HARD = ["a-", "-", "a- ", "1-", "x_", "non-", "vit-", "april-", "vitamin d or k, ", "my-", "mg ", "1 mg ", "how much ",
        "take-", "statin-", "every other ", "up ", "drop ", "is it ok to take ", "can i take ", "my wife ", "\u2011a", "aA",
        "the most ", "increase ", "per ", "\n", "a" * 79 + " ", "a-" * 45 + " "]


@pytest.mark.parametrize("start", ["my aspirin ", "my pills ", "my "])
@pytest.mark.parametrize("piece", HARD, ids=range(len(HARD)))
def test_no_text_of_the_routes_length_is_slow(start, piece) -> None:
    text = (start + piece * ROUTE_LIMIT)[:ROUTE_LIMIT]
    medicines.named("warm")
    began = time.perf_counter()
    rules.personal_medicine(text)
    rules.personal_dosing(text)
    assert time.perf_counter() - began < 0.6  # (5.6 s before, on "a-a-a-")


def test_a_medicine_inside_a_long_hyphenated_run_is_still_found() -> None:
    run = "please-" * 30 + "tell-me-about-warfarin-" + "please-" * 30
    assert [m.name for m in medicines.named(run)] == ["warfarin"]


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_the_refusal_line_is_worked_out_off_the_event_loop(monkeypatch: pytest.MonkeyPatch, path) -> None:
    seen = []
    monkeypatch.setattr(route, "_stop_text", lambda outcome, query: seen.append(threading.current_thread()) or "x")
    outcome = emergency.check("My father collapsed just now")
    build = route.stopped_stream if path.endswith("stream") else route.stopped
    asyncio.run(route.off_the_loop(build, outcome, "q"))
    assert seen and seen[0] is not threading.main_thread()
