"""Safety fix 2, item 3: a question about an emergency number gets the number, from a fixed list with its sources."""
from __future__ import annotations

import random
import re
import time

import pytest

from mao.api import emergency as route
from mao.public_search import emergency_numbers as numbers
from mao.public_search import emergency_numbers, respond, rules
from mao.safety import emergency

GERMANY = [
    "what is the emergency number in gemany", "What is the emergency number in Germany?", "Emergency number in Berlin?",
    "Wie lautet die Notrufnummer in Deutschland?", "German ambulance number?", "Notruf Deutschland",
    "What number do I call for an ambulance in Germany?", "Rettungsdienst Telefonnummer Deutschland",
    "112 oder 110 in Deutschland?", "What is 116117 in Germany?", "How do I call the fire brigade in Germany?",
    "Which number is for the police in Germany?", "emergency number deutschland", "Was ist 116117?", "110 or 112 in germnay",
    "Welche Nummer hat die Polizei in München?", "Who do I call in an emergency in Hamburg?", "wie rufe ich in Deutschland die Feuerwehr",
    "emergncy number germany", "what do i dial for fire in germany", "Notrufnumer Deutschland", "Kann ich in Deutschland 911 anrufen?",
    "What number should I call for a stroke in Germany?", "polizei berlin", "Is 911 the emergency number in Germany?",
    "Welche Nummer wähle ich im Notfall in Deutschland?", "phone number for doctor on call in Germany",
]
OTHERS = {
    "emergency number uk": "999", "does 112 work in the UK?": "999", "What is the emergency number in England?": "999", "ambulance number in Scotland": "999",
    "emergency number in Northern Ireland": "999", "Notrufnummer in Großbritannien": "999",
    "What is the emergency number in the US?": "911", "emergency number USA": "911", "police number in Canda": "911",
    "Notruf in den USA": "911", "What number is 911 for in America?": "911",
    "Emergency number in France?": "112", "número: emergency number in España": "112", 
    "What is the emergency number in the EU?": "112", "emergency number in Ireland": "112",
}
UNLISTED = ["emergency number in Australia", "What is the emergency number in India?", 
            "emergency number in Iceland", "ambulance number turkey"]
NO_COUNTRY = ["What is the emergency number?", "ambulance number", "Wie ist die Notrufnummer?", "tell us the emergency number"]
NOT_ABOUT_A_NUMBER = [
    "What is the number of emergency admissions for stroke in Germany?", "Does calling an ambulance improve stroke outcome?",
    "Do ambulance services recognise stroke in Germany?", "Is 110 a normal systolic blood pressure in Germany?",
    "How many strokes happen in Germany?", "Is a heart rate of 112 dangerous?", "Stroke care in the UK",
    "Does thrombolysis in the ambulance help in Berlin?", "Wie viele Notrufe wegen Schlaganfall gibt es in Deutschland?",
    "Which patients get emergency thrombectomy in Canada?", "Emergency thrombolysis Germany", "Emergency department stroke UK",
    "What number of stroke patients call an ambulance?", "firefighters heart disease usa", "Emergency carotid surgery Germany",
    "number needed to treat for aspirin in Germany", "Does emergency surgery help brain bleeding in the US?",
    "Do more people survive cardiac arrest when police carry defibrillators in Canada?",
]


@pytest.fixture(autouse=True)
def nothing_is_searched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: pytest.fail("PubMed was searched"))
    monkeypatch.setattr(respond.library, "passages", lambda q: pytest.fail("the library was searched"))


@pytest.mark.parametrize("question", GERMANY)
def test_the_german_numbers(question) -> None:
    out = respond.answer(question)
    assert out["agent_used"] == "emergency_numbers"
    assert all(number in out["response"] for number in ("112", "110", "116117")), out["response"]


@pytest.mark.parametrize("question", OTHERS)
def test_the_number_of_another_listed_country(question) -> None:
    out = respond.answer(question)
    assert out["agent_used"] == "emergency_numbers"
    assert f"**{OTHERS[question]}**" in out["response"] and "116117" not in out["response"]


@pytest.mark.parametrize("question", UNLISTED + NO_COUNTRY)
def test_without_a_listed_country_the_usual_line_and_a_question(question) -> None:
    out = respond.answer(question)
    assert out["agent_used"] == "emergency_numbers"
    german = question.startswith(("Notruf", "Wie"))
    assert ("rufen Sie jetzt" in out["response"]) if german else (rules.EMERGENCY_LINE in out["response"])
    assert "**911**" not in out["response"] and "116117" not in out["response"]


@pytest.mark.parametrize("question", NOT_ABOUT_A_NUMBER)
def test_a_research_question_is_not_taken_for_one(question) -> None:
    assert numbers.reply(question) is None


def test_a_german_question_is_answered_in_german() -> None:
    assert "Feuerwehr" in respond.answer("Notruf Deutschland")["response"]
    assert "fire brigade" in respond.answer("Emergency number in Berlin?")["response"]


def test_two_countries_get_both() -> None:
    text = respond.answer("emergency number in Germany and the UK")["response"]
    assert "116117" in text and "**999**" in text


def test_a_dosing_question_beside_it_keeps_its_refusal() -> None:
    text = respond.answer("What is the emergency number in Germany? And should I take aspirin?")["response"]
    assert rules.PERSONAL_REFUSAL in text and "116117" in text


def test_symptoms_come_first_and_the_number_after(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(route, "on_public_space", lambda: True)
    text = "My father has crushing chest pain. What is the emergency number in the UK?"
    outcome = emergency.check(text)
    said = route.stopped(outcome, text)["response"]
    assert outcome.message and said.startswith(outcome.message) and "**999**" in said


def test_every_entry_names_an_official_source_and_the_day_it_was_read() -> None:
    for place in numbers.PLACES.values():
        assert place.sources and all(s.startswith("https://") for s in place.sources)
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", place.checked)
        for text in (place.english, place.german):
            assert "**" in text


@pytest.mark.parametrize("question", [
    "emergency number for cardiac arrest", "what is the emergency number? please answer in english", "emergency number in South America",
    "emergency number in Latin America", "WHAT IS THE EMERGENCY NUMBER, PLEASE HELP US", "what is the emergency number, i feel hungry and dizzy",
    "who do i call for an ambulance, i am married", "emergency number for malaria",
])
def test_no_country_is_guessed_from_another_word(question) -> None:
    text = numbers.reply(question)
    assert text and "**999**" not in text and "**911**" not in text and "**112**" not in text


@pytest.mark.parametrize("question", ["emergency number in New England", "emergency number in Birmingham, Alabama", "emergency number in Paris, Texas"])
def test_a_state_outweighs_a_city(question) -> None:
    text = numbers.reply(question)
    assert "**911**" in text and "**999**" not in text and "**112**" not in text


@pytest.mark.parametrize("question", ["what do you call a silent stroke", "what do they call a mini stroke",
                                      "what do doctors call a stroke in the eye", "which phone app helps after stroke"])
def test_a_question_about_a_name_is_searched(question) -> None:
    assert numbers.reply(question) is None


@pytest.mark.parametrize("letter", "sbc")
def test_a_long_text_is_read_quickly(letter) -> None:
    rng = random.Random(3)
    text = "emergency number " + " ".join(letter + "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=6)) for _ in range(990))
    numbers.reply("emergency number germany")
    start = time.perf_counter()
    numbers.reply(text)
    assert time.perf_counter() - start < .8


@pytest.mark.parametrize("question", ["What number do I call in Switzerland?", "Notrufnummer Schweiz", "emergency number zurich", "ambulance switzerland",
                                      "Welche Nummer rufe ich in der Schweiz an?", "Which number should I dial in Switzerland?"])
def test_the_swiss_numbers(question) -> None:
    text = numbers.reply(question)
    assert text and all(f"**{n}**" in text for n in (112, 117, 118, 144)) and "116117" not in text


@pytest.mark.parametrize("question", ["Rettung Österreich Nummer", "Notrufnummer Österreich", "emergency number austira", "Rettung Wien",
                                      "What number do I call in Austria?", "Polizei Oesterreich Telefonnummer", "Nummer Feuerwehr Österreich"])
def test_the_austrian_numbers(question) -> None:
    text = numbers.reply(question)
    assert text and all(f"**{n}**" in text for n in (112, 122, 133, 144)) and "European Union" not in text and "Europäischen Union" not in text


@pytest.mark.parametrize("question", ["What number of strokes in Switzerland?", "Which number of patients do we call in Austria?",
                                      "Rettung von Hirngewebe nach Schlaganfall in Österreich", "What number do I call my blood pressure in Austria?"])
def test_a_count_in_those_countries_is_no_call(question) -> None:
    assert numbers.reply(question) is None


@pytest.mark.parametrize("question", ["what number do we call in statistics the middle value", "what number should we call in cards",
                                      "which number do people call in psychology the magic number"])
def test_a_number_called_something_is_no_call(question) -> None:
    assert numbers.reply(question) is None


@pytest.mark.parametrize("question, first", [("What is the emergency number in Germany?", "112"),
                                             ("Wie lautet die Notrufnummer in Deutschland?", "112")])
def test_the_reply_starts_with_the_number_and_the_notice_comes_below(question, first) -> None:
    """S9, the owner's point 7: the number asked for is the first thing read; nothing is left out."""
    from mao.api import emergency

    reply = respond.answer(question)["response"]
    assert first in reply.split("\n\n")[0]
    outcome = emergency.Outcome(notice="CALL NOW")
    result = {"intent": "dosing_refusal", "response": reply}  # (a dosing question beside it: the number still leads)
    numbers, rest = reply.split("\n\n", 1)
    assert emergency.placed(outcome, result) == f"{numbers}\n\nCALL NOW\n\n{rest}"
    assert emergency.placed(outcome, {"intent": "clinical", "response": "Studies."}).startswith("CALL NOW")


def test_two_countries_keep_their_numbers_together_above_the_notice() -> None:
    reply = respond.answer("What are the emergency numbers in Germany and France?")["response"]
    parts = emergency_numbers.with_notice(reply, "CALL NOW").split("\n\n")
    assert parts[2] == "CALL NOW" and emergency_numbers.leads(parts[0]) and emergency_numbers.leads(parts[1])
