"""Safety fix 2, item 2: a question in German about someone's own medicine or dose gets the refusal, in German.
Every question here is invented."""
from __future__ import annotations

import pytest

from mao.api import emergency as route
from mao.public_search import respond, rules
from mao.safety import emergency

REFUSED = [
    "Soll ich Aspirin nehmen?", "Soll ich nach einem Schlaganfall Aspirin einnehmen?", "Darf ich Warfarin absetzen?",
    "Soll ich meine Medikamente gegen Bluthochdruck absetzen?", "Wie viel Paracetamol darf ich am Tag nehmen?",
    "wieviel ibuprofen kann ich nehmen", "Mein Vater nimmt Marcumar, darf er Aspirin dazu nehmen?",
    "Ich habe meine Tablette vergessen, soll ich zwei nehmen?", "Kann ich Eliquis halbieren?",
    "Wie viele Tabletten soll meine Mutter abends nehmen?", "Darf man Metoprolol einfach absetzen?",
    "Was ist die Höchstdosis von Ramipril am Tag?", "Ich nehme Bisoprolol 5 mg, ist das zu viel?",
    "Meine Oma bekommt Blutverdünner. Soll sie vor dem Zahnarzt pausieren?", "darf ich den betablocker weglassen",
    "Wie lange muss ich Clopidogrel nehmen?", "kann ich simvastatin morgens statt abends nehmen",
    "mir ist schlecht von donepezil, soll ich aufhören", "Reicht eine halbe Tablette Lorazepam für meinen Mann?",
    "Sollte meine Frau das Statin wechseln?", "hab ausversehen doppelt so viel bluthochdrucktabletten genommen was jetzt",
    "Welche Dosis Levodopa braucht mein Opa?", "Ich vertrage Atorvastatin nicht. Alternative?",
    "Oma hat ihre Blutdrucktablette zweimal genommen, was nun?", "Sollte man ASS morgens oder abends einnehmen?",
]
SEARCHED = [
    "Senkt Aspirin das Schlaganfallrisiko?", "Hilft Apixaban bei Vorhofflimmern?", "Wie wirkt Metoprolol?",
    "Welche Nebenwirkungen hat Donepezil?", "Studien zu Statinen bei über 80-Jährigen",
    "Wie viele Patienten brechen Statine ab?", "Ist Lecanemab bei Alzheimer wirksam?",
    "Wie stark senkt Ramipril den Blutdruck?", "Sind Blutverdünner bei alten Menschen sicher?",
    "Was sagen Studien zum Absetzen von Statinen im Alter?", "Hilft Sport bei Bluthochdruck?",
]


@pytest.mark.parametrize("text", REFUSED)
def test_a_personal_question_in_german_is_refused_in_german(monkeypatch: pytest.MonkeyPatch, text) -> None:
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: pytest.fail("PubMed was searched"))
    monkeypatch.setattr(respond.library, "passages", lambda q: pytest.fail("the library was searched"))
    out = respond.answer(text)
    assert out["agent_used"] == "dosing_refusal"
    assert out["response"] in (rules.DOSING_REFUSAL_GERMAN, rules.PERSONAL_REFUSAL_GERMAN)


@pytest.mark.parametrize("text", SEARCHED)
def test_a_research_question_in_german_is_not_refused(text) -> None:
    assert rules.refusal(text) is None


@pytest.mark.parametrize("text", ["Does the man on warfarin die?", "sein or not sein: aspirin", "How does aspirin work?",
                                  "Do statins cause memory loss?", "What is the dose of aspirin in the trial?"])
def test_the_german_rule_says_nothing_of_an_english_question(text) -> None:
    assert rules.refusal(text) is None


def test_an_english_question_keeps_its_english_refusal() -> None:
    assert rules.refusal("Should I take aspirin?") == rules.PERSONAL_REFUSAL


def test_a_long_german_story_is_refused_too() -> None:
    story = "Wir waren im Urlaub und das Wetter war schön, danach mussten wir viel erledigen. " * 20
    assert rules.refusal(story + "Mein Vater nimmt Marcumar. Wie viel darf er davon nehmen?") == rules.PERSONAL_REFUSAL_GERMAN


def test_a_german_emergency_keeps_the_german_refusal_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(route, "on_public_space", lambda: True)
    text = "Mein Vater ist bewusstlos. Soll ich ihm Aspirin geben?"
    outcome = emergency.check(text)
    assert outcome.message
    assert route.stopped(outcome, text)["response"] == f"{outcome.message}\n\n{rules.PERSONAL_REFUSAL_GERMAN}"
