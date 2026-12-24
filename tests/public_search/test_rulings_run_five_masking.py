"""Owner rulings on the fifth run, 2026-12-17, point 6: over-masking.

Names glued to digits (ACE2, GDF-15, IL-6, NT-proBNP) and counts before study nouns ("two large cohorts",
"147 randomised trials", "n = ") stay visible. Whole-field masking applies only in a field that itself states a
dose. Zero new leaks on the 693-sentence set and all dose tests.
"""

from __future__ import annotations

import pytest

from mao.public_search import doses
from mao.public_search.pubmed import Study
from tests.public_search import no_dose

M = doses.MARKER


@pytest.mark.parametrize("text", [
    "ACE2 expression in patients on ramipril",
    "GDF-15 and IL-6 levels in patients taking apixaban 5 mg",
    "NT-proBNP and GDF-15 in patients taking warfarin daily",
    "IL-18 and GDF-15 after dabigatran 150 mg",
    "CD40 ligand after clopidogrel 75 mg",
])
def test_a_name_glued_to_digits_stays_visible_even_in_a_dose_field(text):
    shown = doses.hide(text)
    for name in ("ACE2", "GDF-15", "IL-6", "IL-18", "CD40", "NT-proBNP"):
        if name in text:
            assert name in shown


@pytest.mark.parametrize("text, hidden", [
    ("ASA81 after stroke", "ASA81"),
    ("A80 versus A10 in the SPARCL trial", "A80"),
    ("aspirin-81 or aspirin-325 daily", "aspirin-81"),
])
def test_medicine_shorthand_glued_to_digits_is_still_hidden(text, hidden):
    assert hidden not in doses.hide(text)


@pytest.mark.parametrize("text, kept", [
    ("Two Phase 3 Trials of Gantenerumab in Early Alzheimer's Disease.", "Two Phase 3 Trials"),
    ("Apixaban 5 mg in two large cohorts of patients", "two large cohorts"),
    ("Statins at 40 mg: a meta-analysis of 147 randomised trials", "147 randomised trials"),
    ("Atorvastatin 80 mg daily; n = 4731", "n = 4731"),
    ("Clopidogrel 75 mg in 3 independent registries", "3 independent registries"),
])
def test_a_count_before_a_study_noun_stays_visible_in_a_dose_field(text, kept):
    assert kept in doses.hide(text)


@pytest.mark.parametrize("text", [
    "aspirin 300 versus placebo trials after TIA",
    "two 75 mg tablets of clopidogrel",
    "aspirin 81 or 325 randomised trials",
])
def test_an_amount_before_a_study_noun_is_still_hidden(text):
    assert not no_dose.amounts(doses.hide(text))
    assert "300" not in doses.hide(text) and "325" not in doses.hide(text)


@pytest.mark.parametrize("text", [
    "Two Phase 3 Trials of Gantenerumab in Early Alzheimer's Disease.",
    "Dabigatran versus warfarin in 18113 patients with atrial fibrillation",
    "Ramipril and 12-month outcomes in two large cohorts",
    "GDF-15 and ACE2 in 147 randomised trials of statins",
])
def test_a_field_naming_a_medicine_keeps_the_figures_a_rule_explains(text):
    assert doses.hide(text) == text


@pytest.mark.parametrize("text, gone", [
    ("aspirin 75 versus 300 after TIA", ("75", "300")),
    ("Aspirin 75 mg daily", ("75",)),
    ("clopidogrel 75 once after stroke", ("75",)),
])
def test_a_field_that_states_a_dose_is_still_masked_whole(text, gone):
    shown = doses.hide(text)
    assert all(figure not in shown for figure in gone)


@pytest.mark.parametrize("text", [
    "Atorvastatin was increased to 80 in everyone.",
    "Rosuvastatin R20",
    "Intensive (A80) versus moderate (A20) statin therapy reduced LDL.",
])
def test_a_figure_nothing_explains_in_a_field_naming_a_medicine_is_still_hidden(text):
    assert not no_dose.amounts(doses.hide(text))
    assert M in doses.hide(text)


def test_a_record_field_is_judged_by_itself_not_by_the_record():
    study = Study(pmid="1", title="Lowering systolic blood pressure to less than 130 mm Hg after stroke",
                  journal="J", year="2020", shown_types=("Randomized Controlled Trial",),
                  conclusions=(("RESULTS", "Patients took amlodipine 5 mg once daily."),), abstract=())
    shown = doses.hide_study(study)
    assert shown.title == study.title
    assert "5 mg" not in shown.conclusions[0][1]


def test_two_bare_figures_set_against_each_other_in_a_title_are_read_with_a_dosed_text():
    study = Study(pmid="1", title="Low versus standard: 0.6 versus 0.9 in Asian patients", journal="J", year="2020",
                  shown_types=("Randomized Controlled Trial",),
                  conclusions=(("RESULTS", "Alteplase 0.6 mg/kg was non-inferior."),), abstract=())
    assert "0.9" not in doses.hide_study(study).title


def test_the_independent_check_does_not_read_a_list_number_before_a_marker_as_an_amount():
    assert not no_dose.amounts(f"1. {M} Phase 3 Trials of Gantenerumab")
    assert no_dose.amounts("1. 75 mg aspirin")


@pytest.mark.parametrize("line", [
    "**1. Two Phase 3 Trials of Gantenerumab in Early Alzheimer's Disease.**",
    "**3. Ticagrelor and Aspirin in Carriers: A Secondary Analysis of the CHANCE-2 Randomized Clinical Trial.**",
    "**4. Tenecteplase versus alteplase (TRACE-2): a phase 3, multicentre, open-label trial.**",
    f"> Later trials including ATTEST, {M} TEMPO-1 and EXTEND-IA TNK used tenecteplase.",
    "> Apixaban was studied in two large cohorts and 147 randomised trials of anticoagulants.",
    "> GDF-15 and IL-18 rose in patients on dabigatran.",
])
def test_the_independent_check_accepts_what_ruling_six_keeps_visible(line):
    assert not no_dose.amounts(line)


@pytest.mark.parametrize("line", [
    "> Patients took ASA81 after stroke.",
    "> A80 versus A10 in patients on atorvastatin.",
    "> Atorvastatin was increased to 80 in everyone.",
    "> Aspirin 81 or 325 randomised trials.",
    "> Aspirin 300 versus placebo trials after TIA.",
    "> Patients on tenecteplase received TNK-25 or TNK-40.",
    "> Rosuvastatin R20 in two cohorts.",
])
def test_the_independent_check_still_finds_doses_near_those_forms(line):
    assert no_dose.amounts(line)


@pytest.mark.parametrize("text", [
    "Patients on tenecteplase received TNK-25 or TNK-40.",
    "Patients on alteplase received TPA-90.",
])
def test_medicine_abbreviations_glued_to_digits_are_hidden(text):
    assert not no_dose.amounts(doses.hide(text))


# --- independent review of 1fcccb1..da9a564: MEDIUM-3 and MEDIUM-4 ------------------------------------------------

@pytest.mark.parametrize("text, figures", [
    ("Aspirin 81 mg or 325 randomised trials", ("325",)),
    ("patients on clopidogrel at 75 and 150 double-blind trials", ("75", "150")),
    ("Aspirin at 100 randomised trials", ("100",)),
    ("Warfarin dose of 5 population-based cohorts", ("5",)),
    ("The dose was titrated to 10 randomised trials", ("10",)),
    ("Participants on aspirin took 81 placebo-controlled trials", ("81",)),
    ("Compared with 40, 80 randomised trials of atorvastatin", ("40", "80")),
])
def test_a_figure_after_a_dose_word_a_unit_or_in_a_pair_is_not_kept_as_a_count(text, figures):
    shown = doses.hide(text)
    assert all(f" {figure} " not in f" {shown} " for figure in figures), shown
    assert not no_dose.amounts(shown)


@pytest.mark.parametrize("text, figure", [
    ("Metoprolol MET50 in heart failure", "50"),
    ("Prednisone Pred-20 after stroke", "20"),
    ("Lisinopril ACE-20 in hypertension", "20"),
    ("Amlo-10 in hypertension, taken daily", "10"),
    ("Fluox-20 after stroke, taken daily", "20"),
    ("Metformin XR-500 in diabetes", "500"),
    ("Lasix LAS40 in heart failure", "40"),
    ("Apixaban AF5 in atrial fibrillation", "5"),
])
def test_glued_shorthand_near_a_medicine_or_shaped_like_one_is_hidden(text, figure):
    shown = doses.hide(text)
    assert figure not in shown.replace(M, ""), shown
    assert no_dose.amounts(text)


@pytest.mark.parametrize("text, kept", [
    ("Ticagrelor and Aspirin in Carriers: A Secondary Analysis of the CHANCE-2 Randomized Clinical Trial.", "CHANCE-2"),
    ("GDF-15 and IL-18 rose in patients on dabigatran 150 mg.", "GDF-15"),
    ("ACE2 and TEMPO-1 in stroke", "TEMPO-1"),
])
def test_names_glued_to_digits_far_from_a_medicine_stay_visible(text, kept):
    assert kept in doses.hide(text)
