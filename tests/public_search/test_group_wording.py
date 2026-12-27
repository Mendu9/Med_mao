"""Search 1.3: a study names the group asked in other words (senior reviewer, 2026-12-26). Measured on the thin questions: 17 studies
over the floor were dropped by the group rule, and 13 of them bore on the question for two blind readers."""
from __future__ import annotations

import pytest

from mao.public_search import populations

HFPEF = "Does spironolactone help in heart failure with preserved ejection fraction?"
AFTER_MI = "Do beta blockers help after a heart attack with preserved ejection fraction?"


def _admits(question: str, title: str, conclusion: str) -> bool:
    return populations.admits(populations.asked(question), title, [conclusion], [])


@pytest.mark.parametrize("title, conclusion", [
    ("Spironolactone in Heart Failure with a Preserved Ejection Fraction.", "Spironolactone lowered admissions in patients with heart failure and a preserved ejection fraction."),
    ("Spironolactone in women and men with HF.", "Benefits were similar in women and men with heart failure and preserved ejection fraction."),
    ("Spironolactone and preserved LVEF in chronic heart failure.", "Spironolactone changed little."),
])
def test_heart_failure_and_a_preserved_fraction_is_the_group_asked(title: str, conclusion: str) -> None:
    assert _admits(HFPEF, title, conclusion)


@pytest.mark.parametrize("title, conclusion", [
    ("Spironolactone in heart failure with reduced ejection fraction.", "Spironolactone lowered deaths."),
    ("Spironolactone after myocardial infarction with preserved ejection fraction.", "Spironolactone changed little."),
    ("Spironolactone in heart failure.", "It helped with reduced ejection fraction, not with preserved ejection fraction."),
])
def test_another_group_still_is_not(title: str, conclusion: str) -> None:
    assert not _admits(HFPEF, title, conclusion)


def test_a_question_about_people_after_a_heart_attack_keeps_its_studies() -> None:
    assert _admits(AFTER_MI, "Beta-blockers after myocardial infarction with preserved ejection fraction.",
                   "Beta-blockers did not lower deaths or admission for heart failure in patients with preserved ejection fraction.")


def test_blood_pressure_is_met_by_hypertension() -> None:
    question = "Does it matter whether blood pressure tablets are taken in the evening or in the morning?"
    assert _admits(question, "Evening versus morning dosing in adults with hypertension.", "Evening dosing did not change outcomes.")
    assert not _admits(question, "Evening versus morning statins.", "Evening dosing did not change cholesterol.")
