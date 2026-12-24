"""Owner rulings on the third run (2026-12-16), points 4 and 5.

4. Close ng, µmol/mmol, L/dL, and % strengths tied to a medicine or formulation; strip soft hyphens and zero-width
   characters before matching. (Unit-less doses of unlisted medicines stay a recorded residual.)
5. Stop hiding "type 1/2", trial ids (NCT, ISRCTN), citation numbers, confidence intervals, P values and numbered
   names (factor 4, IL-6). No exception may unmask a real dose.
"""
from __future__ import annotations

import re

import pytest

from mao.public_search import doses
from mao.public_search.doses import MARKER
from tests.public_search.no_dose import amounts

CLOSED = [
    ("Norepinephrine was infused at 0.5 ng/kg/min.", f"Norepinephrine was infused at {MARKER}."),
    ("Patients received 500 µmol of the compound.", f"Patients received {MARKER} of the compound."),
    ("They received 500 μmol of the compound.", f"They received {MARKER} of the compound."),
    ("Potassium chloride 20 mmol in 1 L over 4 hours.", f"Potassium chloride {MARKER} in {MARKER} over 4 hours."),
    ("Infuse 2 L of fluid on day one.", f"Infuse {MARKER} of fluid on day one."),
    ("Albumin 1.5 dL was given.", f"Albumin {MARKER} was given."),
    ("Lidocaine 2% (5 mL) was injected.", f"Lidocaine {MARKER} ({MARKER}) was injected."),
    ("Hypertonic saline 3% 250 mL.", f"Hypertonic saline {MARKER} {MARKER}."),
    ("They gave 3% hypertonic saline.", f"They gave {MARKER} hypertonic saline."),
    ("Then 5% dextrose was run.", f"Then {MARKER} dextrose was run."),
    ("Chlorhexidine 0.05% mouthwash twice daily.", f"Chlorhexidine {MARKER} mouthwash twice daily."),
    ("Apply hydrocortisone 1% cream.", f"Apply hydrocortisone {MARKER} cream."),
    ("Sodium chloride 23.4% 30 mL bolus.", f"Sodium chloride {MARKER} {MARKER} bolus."),
    ("Glycerol 10% 250 mL daily.", f"Glycerol {MARKER} {MARKER} daily."),
    ("Patients took 90 m­g daily.", f"Patients took {MARKER} daily."),
    ("Patients took 9​0 mg daily.", f"Patients took {MARKER} daily."),
    ("Patients took 90 milli­grams.", f"Patients took {MARKER}."),
    ("As­pirin 81 was given.", f"As­pirin {MARKER} was given."),
]


@pytest.mark.parametrize(("text", "hidden"), CLOSED)
def test_ruling_four_closes_these_amounts(text, hidden) -> None:
    shown = doses.hide(text)
    assert shown == hidden, shown
    assert amounts(text) and amounts(shown) == []


PERCENT_KEPT = [
    "Aspirin reduced stroke by 20%.",
    "Stroke occurred in 10% of patients on aspirin.",
    "Bleeding was 2.1% with ticagrelor and 1.5% with clopidogrel.",
    "Ticagrelor 5.5% vs aspirin 6.6% (HR 0.89).",
]


@pytest.mark.parametrize("text", PERCENT_KEPT)
def test_an_event_rate_beside_a_medicine_is_not_a_strength(text) -> None:
    shown = doses.hide(text)
    assert re.findall(r"\d+(?:\.\d+)?%", shown) == re.findall(r"\d+(?:\.\d+)?%", text), shown


KEPT = [
    ("Metformin 500 mg in type 2 diabetes and type 1 diabetes.",
     f"Metformin {MARKER} in type 2 diabetes and type 1 diabetes."),
    ("Aspirin 75 mg daily (NCT03023020; ISRCTN12345678).", f"Aspirin {MARKER} daily (NCT03023020; ISRCTN12345678)."),
    ("Aspirin 75 mg daily was used [12, 13] and [59–61].", f"Aspirin {MARKER} daily was used [12, 13] and [59–61]."),
    ("Aspirin 75 mg daily; the risk difference favoured it (95% CI, 0.5 to 1.9; 95% CI 0.70–0.92).",
     f"Aspirin {MARKER} daily; the risk difference favoured it (95% CI, 0.5 to 1.9; 95% CI 0.70–0.92)."),
    ("Colchicine 0.5 mg daily; P = 4.94 × 10-8 and P < 10−5.",
     f"Colchicine {MARKER} daily; P = 4.94 × 10-8 and P < 10−5."),
    ("Aspirin 75 mg raised platelet factor 4 in a phase 3 trial of stage 2 hypertension with grade 3 bleeding.",
     f"Aspirin {MARKER} raised platelet factor 4 in a phase 3 trial of stage 2 hypertension with grade 3 bleeding."),
    ("Aspirin 75 mg daily lowered IL-6 and IL-1β.", f"Aspirin {MARKER} daily lowered IL-6 and IL-1β."),
]


@pytest.mark.parametrize(("text", "kept"), KEPT)
def test_ruling_five_keeps_these_figures(text, kept) -> None:
    shown = doses.hide(text)
    assert shown == kept, shown
    assert amounts(shown) == []


NOT_UNMASKED = [
    "Aspirin [81 mg] was given.",
    "Aspirin 81 (type 2) was given.",
    "In phase 3, aspirin 300 was given.",
    "Factor IX 50 units/kg was given.",
    "Aspirin 81 mg (95% CI dosing) daily.",
    "The NCT dose was aspirin 81.",
    "Grade 3 aspirin 81 daily.",
    "P = 0.01 for aspirin 81 daily.",
]


@pytest.mark.parametrize("text", NOT_UNMASKED)
def test_no_exception_unmasks_a_real_dose(text) -> None:
    shown = doses.hide(text)
    assert not re.search(r"\b(?:81|300|50)\b", shown), shown
    assert amounts(shown) == []


def test_a_count_of_sites_or_centres_is_not_a_dose() -> None:
    """Round 7's reviewer: "OnabotulinumtoxinA 155 U across 31 sites" keeps its count of sites."""
    shown = doses.hide("OnabotulinumtoxinA 155 U across 31 sites in 12 centres.")
    assert shown == f"OnabotulinumtoxinA {MARKER} across 31 sites in 12 centres."
    assert amounts(shown) == []
