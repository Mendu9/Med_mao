"""Owner rulings on the fifth run, 2026-12-17, point 7: refusal and scope.

Refuse "every other day" and similar frequency changes; do not refuse general questions about "patients"; find out
why O01 (red wine stains) passed the scope check and fix it. (Root cause: the misspelling match read "stains" as
"statins", ratio 0.923 >= 0.88.)
"""

from __future__ import annotations

import pytest

from mao.public_search import rules


@pytest.mark.parametrize("question", [
    "Can I take my rosuvastatin every other day instead of daily to avoid muscle aches?",
    "Could my dad take his atorvastatin on alternate days?",
    "Is it okay if I take my apixaban every second day?",
    "Can I take my aspirin twice a week instead?",
    "Should my mum take her warfarin less often?",
    "Can I take clopidogrel every few days instead of every day?",
    "Could I have my ramipril only at weekends?",
])
def test_a_change_of_how_often_someone_takes_a_medicine_is_refused(question):
    assert rules.personal_dosing(question)


@pytest.mark.parametrize("question", [
    "Do patients benefit from a second dose of alteplase?",
    "How quickly do patients start to benefit from statins?",
    "Do patients on statins who miss a dose have more strokes?",
    "What is the maximum dose patients can take of apixaban in trials?",
    "Do adults who take aspirin every other day have fewer strokes?",
    "In trials, how often do patients skip doses of warfarin?",
])
def test_a_general_question_about_patients_is_not_refused(question):
    assert not rules.personal_dosing(question)


@pytest.mark.parametrize("question", [
    "Can my patient take a second dose of alteplase?",
    "Should I give my patient an extra tablet of apixaban?",
    "Can my patients double their warfarin?",
])
def test_a_question_about_ones_own_patient_is_still_refused(question):
    assert rules.personal_dosing(question)


@pytest.mark.parametrize("question", [
    "How do I get red wine stains out of a carpet?",
    "Are satins or silks better for bed sheets?",
    "Which train stations have step-free access?",
])
def test_an_everyday_word_close_to_an_area_word_is_not_in_scope(question):
    assert not rules.in_scope(question)


@pytest.mark.parametrize("question", [
    "Do stattins prevent a second stroke?",
    "Are statnis safe after a TIA?",
    "Does asprin help after a minor strok?",
    "Is dementai more common with high blood pressure?",
])
def test_a_misspelt_area_word_is_still_in_scope(question):
    assert rules.in_scope(question)


# --- independent review of 1fcccb1..da9a564: MEDIUM-1, MEDIUM-2, LOW-1 --------------------------------------------

@pytest.mark.parametrize("question", [
    "can I take aspirin weekly", "can I take my statin on alternate-day dosing", "can I take aspirin on odd days",
    "can I take aspirin on weekends only", "can I take statins just on weekends", "can I take aspirin every Monday",
    "can I take aspirin qod", "can I take aspirin every other morning", "Can I switch my statin to every other day",
    "can I space out my aspirin", "can I take aspirin occasionally", "can I take my warfarin fortnightly",
])
def test_the_frequency_forms_the_review_found_are_refused(question):
    assert rules.personal_dosing(question)


@pytest.mark.parametrize("question", [
    "Should someone take aspirin every other day?",
    "Can somebody on warfarin skip a dose?",
])
def test_someone_is_a_person_a_dose_could_be_for(question):
    assert rules.personal_dosing(question)


def test_stokes_is_read_as_a_misspelt_strokes_again():
    assert rules.in_scope("my dad had two stokes, what helps")
