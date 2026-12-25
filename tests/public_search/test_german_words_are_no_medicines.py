"""Senior reviewer, 2026-12-24: an ordinary German word is never read as a misspelt medicine ("nicht" was read as one)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mao.api import emergency as route
from mao.public_search import rules, spelling
from mao.safety import emergency

WORDS = json.loads((Path(spelling.__file__).resolve().parents[1] / "data" / "german_words.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("text", [
    "Ich will nicht mehr leben", "Mein Vater sieht nicht mehr, was soll ich tun", "Ich habe gestern viel Fisch gegessen",
    "Meine Mutter kann nicht gut schlafen, was hilft?", "Mir hilft die Therapie nicht", "Mein Mann will nichts trinken",
    "Ich verstehe das nicht: was ist Vorhofflimmern?", "Soll ich den Notarzt rufen?", "Meine Mutter will im April einen Arzt rufen",
])
def test_an_everyday_sentence_is_not_refused(text) -> None:
    assert rules.refusal(text) is None


def test_no_word_of_the_list_is_read_as_a_medicine() -> None:
    words = WORDS["words"].split()
    assert len(words) > 1000 and {"gestern", "trinken", "rufen"} <= set(words)
    assert [w for w in [*words, "nicht", "alter", "licht"] if spelling.as_medicines(f"Mein Vater {w}") != f"Mein Vater {w}"] == []


def test_no_word_of_the_english_list_is_read_as_a_misspelt_medicine() -> None:
    words = json.loads(spelling.WORDS_PATH.read_text(encoding="utf-8"))["english"].split()
    for lead in ("my father", "Mein Vater nimmt"):
        assert [w for w in words if spelling.as_medicines(f"{lead} {w}") != f"{lead} {w}"] == []


def test_the_list_names_its_source_licence_and_hash() -> None:
    source = WORDS["source"]
    assert source["url"].startswith("https://") and source["licence"] == "CC0-1.0" and len(source["sha256"]) == 64 and source["read"]


@pytest.mark.parametrize("name", ["Warfrin", "Metropolol", "Ramiprill", "Asprin", "Marcummar", "Amitriptylin", "Propafenon", "Nimodipin",
                                  "Flecainid", "Donepezill", "Furosemid", "Colchicin", "Valproat", "Metamizol", "Novaminsulfon",
                                  "Doxepin", "Melperon", "Tavor", "Valium", "Cortison", "Codein"])
def test_a_german_medicine_is_still_refused_spelt_right_or_wrong(name) -> None:
    assert rules.refusal(f"Soll ich {name} nehmen?") and rules.refusal(f"Mein Vater nimmt {name} nicht mehr")


def _said(monkeypatch, text: str) -> str:
    monkeypatch.setattr(route, "on_public_space", lambda: True)
    outcome = emergency.check(text)
    assert outcome.kind == "self_harm"
    return route.stopped(outcome, text)["response"].removeprefix(outcome.message)


@pytest.mark.parametrize("text", [
    "Ich will nicht mehr leben", "i want to kill myself, should i take all my pills", "I want to end my life. what is the emergency number in Germany?",
    "i want to die, how much warfrin do i need",
])
def test_the_crisis_text_stands_alone(monkeypatch, text) -> None:
    assert _said(monkeypatch, text) == ""


def test_unless_a_medicine_is_named_as_typed(monkeypatch) -> None:
    assert rules.PERSONAL_REFUSAL in _said(monkeypatch, "i want to kill myself, how much warfarin should i take")


@pytest.mark.parametrize("text", [
    "how much cocain can I take", "how much adenosin should I take", "how much kreatin should I take", "how much valeriana should I take",
    "how much digitalisat should I take", "Wie viel cocain kann ich nehmen?", "Wie viel Digitalisat soll ich nehmen?",
    "Wie viel Kreatin soll ich nehmen?", "Wie viel Meskalin kann ich nehmen?", "Wie viel Cumarin soll ich nehmen?",
    "Wie viele nitrates soll ich nehmen?", "Soll ich meine nitrates absetzen?", "Mein Vater nimmt nitrates, wie viele?",
    "Wie viel astatins nehme ich?", "Soll ich Darob nehmen?", "how much backofen should I take",
])
def test_a_substance_is_no_ordinary_german_word(text) -> None:
    """(security reader, 2026-12-25; in English text the German list does not count at all)"""
    assert rules.refusal(text)
