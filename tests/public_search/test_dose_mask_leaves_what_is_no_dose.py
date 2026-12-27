"""S9 point 9 (2026-12-26): seen on the live demo, the mask hid a blood pressure in "mm Hg" and a count of medicines, and
stood twice in a row. What is newly shown can be no dose; everything a dose can hide behind stays hidden."""
from __future__ import annotations

import pytest

from mao.public_search import doses

M = doses.MARKER
#: The first sentence names a medicine, so the whole field is read as one that may state a dose.
FIELD = "Amlodipine was given daily. "


@pytest.mark.parametrize("text", [
    "The evidence supports systolic blood pressures less than 130 mm Hg.",
    "Pressure fell by 5 to 10 mm Hg.",
    "Pressure fell from 150 to 130 mm Hg.",
    "The target was below 130/80 mm Hg.",
    "Pressure was lowered to 130/80 mm Hg.",
    "A target of 130\u2013139 mm Hg was used.",
    "A systolic BP goal of less than 120 vs less than 140 mm Hg was used.",
    "The systolic pressure was between 120 and 140 mm Hg.",
    "Pressure fell by 7.5 mm\u00a0Hg.",
    "This meta-analysis includes data for all four new oral anticoagulants studied.",
    "We compared three antihypertensive drug classes.",
])
def test_a_pressure_and_a_count_of_medicines_stay_visible(text) -> None:
    assert doses.hide(FIELD + text) == FIELD + text


@pytest.mark.parametrize("text", [
    "Amlodipine 10 to 130 mm Hg.", "Amlodipine 5/160 mm Hg.", "The dose was 10 or 120 mm Hg.",
    "Patients took 10 or 120 mm Hg.", "Lisinopril was raised to 20 and 130 mm Hg.", "They received 40, 130 mm Hg.",
    "Take two anticoagulants.", "They took four new drugs.", "Two anticoagulants daily.", "Two anticoagulant tablets.",
    "Amlodipine two drugs.", "The dose was four agents.", "We used 4 new oral anticoagulants.",
    "Two aspirins.", "It used three drugs at half standard dose.", "Four new tablets.",
])
def test_what_may_be_a_dose_stays_hidden(text) -> None:
    assert M in doses.hide(FIELD + text)


def test_a_real_amount_beside_a_pressure_stays_hidden() -> None:
    assert doses.hide("Amlodipine 10 mg lowered it by 10 mm Hg.") == f"Amlodipine {M} lowered it by 10 mm Hg."


@pytest.mark.parametrize("text", ["1 2 The statin trial used simvastatin.", "Simvastatin 20\n40 daily."])
def test_two_markers_with_only_space_between_are_one(text) -> None:
    shown = doses.hide(text)
    assert shown.count(M) == 1


def test_markers_on_two_paragraphs_stay_apart() -> None:
    assert doses.hide("Simvastatin 20\n\n40 daily.").count(M) == 2


@pytest.mark.parametrize("text", [
    "Patients were administered two antihypertensive drugs in the morning.",
    "Adults took part and swallowed, after breakfast and a long rest at the clinic, two antihypertensive drugs.",
    "Everyone had two antihypertensive drugs at bedtime.",
    "Systolic pressure with olmesartan medoxomil 40 vs 135 mm Hg.",
    "Pressure with metoprolol succinate ER 50 vs 135 mm Hg."])
def test_the_safety_readers_sentences_stay_hidden(text) -> None:
    """Safety reading of S9 (2026-12-26), finding 8."""
    from tests.public_search import no_dose

    assert doses.MARKER in doses.hide(text), text


@pytest.mark.parametrize("text, strengths", [
    ("azilsartan/chlorthalidone 40/25 to 130 mm Hg", "40 25"), ("amlodipine/valsartan 10/160 to 131.5 mm Hg", "10 160"),
    ("Blood pressure with olmesartan/HCTZ 40/12.5 and 24 mm Hg", "40 12.5"), ("Nifedipine GITS 30/140 mm Hg", "30"),
    ("Diltiazem CD 240/140 mm Hg", "240"), ("Target doses were lisinopril at 40/130 mm Hg.", "40")])
def test_a_strength_beside_a_slash_stays_hidden(text, strengths) -> None:
    """Release 1.3 review, finding 5; the check must see it too, should the mask ever let it through."""
    from tests.public_search import no_dose

    left = doses.hide(text).replace(M, " ")
    assert not [s for s in strengths.split() if s in left.replace("/", " ").split()], left
    if "/140" not in text and "/130" not in text:
        assert no_dose.amounts(f"{text}, then {M}.")


@pytest.mark.parametrize("text", ["With amlodipine the target was 130/80 mm Hg.", "Amlodipine lowered pressure by 10/5 mm Hg."])
def test_a_pair_that_is_a_pressure_stays_visible(text) -> None:
    assert doses.hide(text) == text
