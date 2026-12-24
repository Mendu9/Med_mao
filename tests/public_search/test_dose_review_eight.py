"""Review round 8 of the third-run masking changes: the reviewer's own inputs (findings HIGH-6, HIGH-7, HIGH-8,
MEDIUM-9, MEDIUM-10, MEDIUM-11 and the LOW invisible characters)."""
from __future__ import annotations

import re

import pytest

from mao.public_search import doses
from tests.public_search.no_dose import amounts

#: HIGH-6: per-cent strengths written apart from their formulation, in words, in lists, or before a medicine.
STRENGTHS = [
    "Hypertonic saline (3%) was given.",
    "They gave saline, 3%, by infusion.",
    "Lidocaine, 2%, was injected.",
    "They gave 3 per cent saline.",
    "They gave 3 percent saline.",
    "Mannitol 20 percent was infused.",
    "Mannitol (20%) was infused.",
    "Mannitol at 20 % was infused.",
    "Lidocaine hydrochloride 2% was injected.",
    "Lidocaine HCl 2% was injected.",
    "They gave 3% (w/v) saline.",
    "They gave 3% or 7.5% hypertonic saline.",
    "They compared 0.9% versus 3% saline.",
    "Sedation used 1% propofol.",
    "They applied 5% minoxidil.",
    "They used 2% nitroglycerin ointment.",
    "A 5% tranexamic acid mouthwash was used.",
    "Tranexamic acid 5% mouthwash was used.",
]


@pytest.mark.parametrize("text", STRENGTHS)
def test_a_per_cent_strength_is_hidden(text) -> None:
    shown = doses.hide(text)
    assert not re.search(r"\d", shown), shown
    assert amounts(text) and amounts(shown) == []


@pytest.mark.parametrize("text", [
    "Ticagrelor 5.5% vs aspirin 6.6% (HR 0.89).",
    "Bleeding was 2.1% with ticagrelor and 1.5% with clopidogrel.",
    "Stroke recurred in 3% of patients on aspirin.",
])
def test_an_event_rate_beside_a_medicine_still_stays(text) -> None:
    assert re.findall(r"\d+(?:\.\d+)?%", doses.hide(text)) == re.findall(r"\d+(?:\.\d+)?%", text)


#: HIGH-7, HIGH-8, MEDIUM-9, MEDIUM-10: the exceptions must not show these.
NOT_SHOWN = [
    "Patients received aspirin type 81 daily.",
    "Atorvastatin class 80 and class 10, were compared.",
    "Statin (type 80) vs moderate (type 20).",
    "Warfarin grade 5 daily dosing.",
    "Take class 2 tablets of aspirin.",
    "Aspirin [81] was given daily.",
    "Aspirin [150] was used.",
    "Aspirin [40, 80] was compared.",
    "Aspirin [75-100] was given.",
    "Atorvastatin [80] vs [10].",
    "Warfarin [5] was started.",
    "Statin dose (mg): [40].",
    "Take aspirin [2] tablets daily.",
    "Aspirin [100] per day.",
    "Aspirin [100]/day.",
    "Aspirin [5] times daily.",
    "Heparin CI 500-1000 was run.",
    "Insulin CI 10 - 20 was run.",
    "Warfarin CI: 2-5 was given.",
    "Aspirin, CI, 75, 150 daily.",
    "Heparin dose p < 10 20 per hour.",
    "Aspirin P = 5 x 10 100.",
    "Aspirin p = 10 2 tablets.",
    "Aspirin p<10 80 daily.",
    "ChiCTR-aspirin-81 was the dose.",
]


@pytest.mark.parametrize("text", NOT_SHOWN)
def test_no_exception_shows_these(text) -> None:
    shown = doses.hide(text)
    assert not re.search(r"(?<![A-Za-z])(?:2|5|10|20|40|75|80|81|100|150|500|1000)(?![\d.])", shown), shown
    assert amounts(shown) == []


@pytest.mark.parametrize(("text", "kept"), [
    ("Aspirin 75 mg; type 2 diabetes; grade 3 bleeding; phase 3; class 1 evidence.",
     ["2", "3", "3", "1"]),
    ("Aspirin 75 mg daily (ACTRN12614000123456; ChiCTR2000034567).", ["12614000123456", "2000034567"]),
    ("Aspirin 75 mg daily reduced stroke [12, 13].", ["12", "13"]),
    ("Aspirin 75 mg daily (95% CI 0.70-0.92; P = 4.94 × 10-8).", ["95", "0.70", "0.92", "4.94", "10", "8"]),
])
def test_the_exceptions_still_keep_what_they_are_for(text, kept) -> None:
    shown = doses.hide(text)
    assert [f for f in re.findall(r"\d+(?:\.\d+)?", shown) if f != "75"] == kept, shown


@pytest.mark.parametrize("mark", ["‎", "‏", "⁤", "͏", "️", "᠎", "‪", "⁦"])
def test_other_invisible_characters_are_read_past(mark) -> None:
    assert doses.hide(f"Aspirin 81{mark}mg daily.") == f"Aspirin {doses.MARKER} daily."
