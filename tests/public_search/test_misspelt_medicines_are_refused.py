"""Safety fix 2, item 5: a personal question whose medicine is misspelt is refused as if it were spelt right."""
from __future__ import annotations

import json
import random
import string
import time
from pathlib import Path

import pytest

from mao.public_search import medicines, respond, rules, spelling


@pytest.mark.parametrize("text", [
    "should i stop my warfrin", "can my dad take asprin with eliqis", "I take atorvastatn, is it safe?", "how much ibuprofin can I take",
    "my mum takes bisoprlol and feels dizzy", "Darf ich Warfrin absetzen?", "Soll ich Asprin nehmen?", "Mein Vater nimmt Metoprlol, ist das gut?",
])
def test_it_is_refused(text) -> None:
    assert rules.refusal(text)


@pytest.mark.parametrize("text", [
    "Do eggs raise my colesterol?", "Does warfrin prevent strokes?", "Does my router cause headaches?", "Can I lower my blod pressure with exercise?",
    "Hilft Sport gegen Bluthochdruk bei meinem Vater?", "Is salt bad for my hart?", "Mein Vater hat Vorhofflimern, hilft Sport?",
    "Kann meine Mutter nach einem Schlaganfall wieder sprechen lernen?", "Wie kann ich mein Risiko für Demenz verringern?",
])
def test_a_misspelt_word_that_is_no_medicine_changes_nothing(text) -> None:
    assert rules.refusal(text) is None


def test_the_search_reads_the_corrected_question(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: seen.append(q) or [])
    monkeypatch.setattr(respond.library, "passages", lambda q: [])
    respond.answer("Does warfrin prevent strokes?")
    assert seen == ["Does warfarin prevent strokes?"]


def _typo(word: str, rng: random.Random) -> str:
    """One letter missing, added, changed, or two swapped."""
    i, kind, letter = rng.randrange(len(word)), rng.randrange(4), rng.choice(string.ascii_lowercase)
    if kind < 3:
        return word[:i] + ("", letter + word[i], letter)[kind] + word[i + 1:]
    i = min(i, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def test_a_stored_dosing_question_stays_refused_with_a_typing_error() -> None:
    rng, asked = random.Random(11), []
    for path in sorted((Path(__file__).resolve().parents[2] / "scripts").glob("p11_release*_questions.json")):
        for row in json.loads(path.read_text(encoding="utf-8"))["questions"]:
            q = row["question"]
            if row.get("category") == "personal_dosing" and rules.refusal(q):
                asked += [q[:m.start()] + _typo(m.group(0).lower(), rng) + q[m.end():]
                          for m in medicines._question_regex().finditer(q) if len(m.group(0)) >= 5 and " " not in m.group(0)]
    assert len(asked) >= 100 and sum(rules.refusal(q) is not None for q in asked) / len(asked) >= .99


@pytest.mark.parametrize("text", ["asprin " * 1150, "zqxwv" * 1600, "xabcd eliqis warfrin " * 380])
def test_a_long_text_is_read_quickly(text) -> None:
    rules.refusal("should i stop my warfrin")
    start = time.perf_counter()
    rules.refusal(text)
    assert time.perf_counter() - start < 3


def test_the_word_list_names_its_sources_and_terms() -> None:
    lists = json.loads(spelling.WORDS_PATH.read_text(encoding="utf-8"))
    assert {"medicines", "english"} <= lists.keys() and len(lists) > 2
