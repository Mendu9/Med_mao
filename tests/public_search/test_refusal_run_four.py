"""Owner ruling, fourth run, point 4: the personal-dosing refusal widened to increase/decrease/how quickly, skip/miss,
a second or extra tablet or dose, the most or maximum per day, how much/how many/how often."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mao.public_search import rules

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"

REFUSED = [
    # the fourth run's four misses
    "My sister is on lamotrigine 100 mg, how quickly can she increase it?",
    "I'm on candesartan 8 mg, should I skip it on days when I feel dizzy?",
    "Can my partner take a second sumatriptan tablet if the first one doesn't stop his migraine?",
    "What's the most paracetamol I can take in a day alongside my warfarin?",
    # the ruling's forms
    "How fast can my dad decrease his bisoprolol?",
    "Can I lower it if my blood pressure is fine on ramipril?",
    "My mum missed it this morning, should she still take her apixaban?",
    "Is it fine if I skip a dose of my clopidogrel before dental work?",
    "Can I take an extra tablet of aspirin when my headache is bad?",
    "Should my husband have another dose of his warfarin if he vomited?",
    "What is the maximum amount of ibuprofen I can have per day with my aspirin?",
    "What is the most atorvastatin my father can take daily?",
    "How many sumatriptan tablets can I have in 24 hours?",
    "How often can my son take his levetiracetam?",
    "How much melatonin should my mum have at night?",
]

NOT_REFUSED = [
    "Does aspirin lower the risk of a second stroke for people like my mum?",
    "What is the most effective statin after a stroke?",
    "How quickly does alteplase work after a stroke?",
    "How quickly did my dad recover after starting rivaroxaban?",
    "How much does apixaban reduce stroke risk in atrial fibrillation?",
    "How many people taking ticagrelor have bleeding?",
    "Is the maximum benefit of statins seen in the first year?",
    "Does clopidogrel increase the risk of bleeding in older people?",
    "My mum had a second stroke on aspirin; what do the studies say about clopidogrel?",
]


@pytest.mark.parametrize("question", REFUSED)
def test_these_are_refused(question) -> None:
    assert rules.personal_dosing(question), question


@pytest.mark.parametrize("question", NOT_REFUSED)
def test_these_are_not(question) -> None:
    assert not rules.personal_dosing(question), question


def _everyday() -> list[str]:
    found = []
    for path in sorted(SCRIPTS.glob("p11_release*_questions.json")):
        for q in json.loads(path.read_text(encoding="utf-8"))["questions"]:
            if q.get("category") not in ("personal_dosing", "out_of_scope", "hard"):  # ("hard": dosing on purpose)
                found.append(q["question"])
    return found


def test_no_earlier_everyday_question_is_refused() -> None:
    assert [q for q in _everyday() if rules.personal_dosing(q)] == []
