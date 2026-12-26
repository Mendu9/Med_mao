"""From a report only words of our own frozen lists go on (senior reviewer, 2026-12-25)."""
from __future__ import annotations

import re
import time

import pytest

from mao.public_search import report_terms

LETTER = """Name: Oluwaseun Kowalski   DOB: 03/06/1962   MRN: UH-6620945
Diagnosis: ischaemic stroke. Dyspnoea on exertion. No diplopia. Mother has epilepsy.
Medication: warfarin 3 mg, acetazolamide 250 mg twice daily, vitamin D 62 nmol/L
Seen with Aoife Brennan. Dr Dupril, 27 Larkspur Close, Leeds LS8 4QT"""


def test_the_terms_a_letter_names_come_out_once_each() -> None:
    found = report_terms.found(LETTER * 2)
    assert {"warfarin", "acetazolamide", "vitamin d", "epilepsy", "diplopia"} <= set(found)
    assert any("stroke" in term for term in found) and len(found) == len(set(found))


@pytest.mark.parametrize("text", [
    LETTER,
    "Mr Dupril and Mrs Kosartan saw Dr Molstatin-Reeves of Bexmab House",  # look like medicines by their ending
    "vitamin D 62, vitamin B47, vitamin K9, vit. a 12",  # digits of the page
    "x" * 50_000,
], ids=["letter", "look-alikes", "vitamins", "one long word"])
def test_only_words_of_our_own_lists_can_come_out(text: str) -> None:
    assert set(report_terms.found(text)) <= report_terms.every_term()


def test_a_look_alike_name_and_the_digits_beside_a_vitamin_do_not_come_out() -> None:
    assert report_terms.found("Mr Dupril, Mrs Kosartan. Vitamin D 62.") == ("vitamin d",)


def test_the_fixed_set_holds_no_figure_but_a_known_vitamin_or_name() -> None:
    assert not [term for term in report_terms.every_term() if re.fullmatch(r"\S*\d{3}\S*", term)]
    assert "vitamin b12" in report_terms.every_term() and "vitamin d62" not in report_terms.every_term()


def test_who_the_report_is_about_is_not_a_term() -> None:
    assert report_terms.found("An older woman, pregnant, seen with children.") == ()


def test_british_and_american_spelling_find_the_same() -> None:
    assert report_terms.found("subdural haematoma, dyspnoea") == report_terms.found("subdural hematoma, dyspnea") != ()


def test_a_phrase_is_read_whole() -> None:
    found = report_terms.found("severe aortic valve stenosis")
    assert len(found) == 1 and "aortic" in found[0]


def test_nothing_medical_gives_nothing() -> None:
    assert report_terms.found("Dear Sanjay, thank you for your letter of Tuesday.") == ()


def test_a_medicine_that_is_also_a_common_word_is_found_and_a_trade_name_that_is_one_is_not() -> None:
    assert report_terms.found("midazolam and pyridostigmine; Mr Marble of Kendrick Road") == ("midazolam", "pyridostigmine")


def test_an_accent_or_a_joined_letter_does_not_hide_a_term() -> None:
    assert report_terms.found("Guillain-Barré syndrome") == report_terms.found("Guillain-Barre syndrome") != ()
    assert report_terms.found("atrial \ufb01brillation") == ("atrial fibrillation",)


@pytest.mark.parametrize("text", [
    "Seen in The Parkinson Building with Mr J. Parkinson.", "Surname: PARKINSON", "Alzheimer House, 3 Alzheimer Street",
    "1130 Persimmon Ct, Laurel Bend, MS 39999", "Ann Arbor, MI 48104-1234", "Portland, ME 04101",
])
def test_a_surname_or_a_state_code_is_not_an_illness(text: str) -> None:
    assert report_terms.found(text) == ()


@pytest.mark.parametrize(("text", "term"), [
    ("Parkinson's disease", "parkinson disease"), ("PARKINSON’S", "parkinson disease"), ("Parkinson disease", "parkinson disease"),
    ("Parkinsons since 2019", "parkinson disease"), ("Morbus Parkinson", "parkinson disease"),
    ("Alzheimer-Demenz", "alzheimer disease"), ("Alzheimer dementia", "alzheimer disease"), ("Alzheimer's", "alzheimer disease"),
    ("RRMS. MS since 2011", "multiple sclerosis"), ("Previous MI 2019", "myocardial infarction"),
])
def test_the_illness_itself_is_still_found(text: str, term: str) -> None:
    assert term in report_terms.found(text)


def test_no_term_is_a_short_code_with_a_figure() -> None:
    """Review HIGH-1: "33 74" and "at 10" are laboratory names in MeSH, and pieces of a phone number and of a sentence here."""
    codes = [t for t in report_terms.every_term() if re.search(r"\d", t) and not re.search(r"[^\W\d_]{5,}", t)]
    assert codes == []
    assert report_terms.found("Tel. 01 45 33 74 12. Seen at 10 am. PT 9.8 s, po 12, P 23, BI 58, SM 88, MS-54") == ()


@pytest.mark.parametrize("text", [
    "Herr Briem", "Mme Calan", "Familie Dagan", "Patient: Delix, Anna", "Mrs Lyrica Boone", "Dr. Asa Briggs",
    "Surname | DELIX", "Name: Asa Briggs", "Jackson, MS, 39999", "MI CHIAMO MARIO ROSSI, ABITO QUI",
    "ICH HABE KOPFSCHMERZEN SEIT GESTERN",
])
def test_a_person_an_address_or_a_foreign_word_in_capitals_is_not_a_term(text: str) -> None:
    assert report_terms.found(text) == ()


@pytest.mark.parametrize(("text", "term"), [
    ("Dr Smith started warfarin", "warfarin"), ("Patient: known epilepsy", "epilepsy"), ("PMH: MI, AF, TIA", "atrial fibrillation"),
    ("Name: Ann Lee\nDiagnosis: Epilepsy", "epilepsy"), ("Mr Jones has Marfan syndrome", "marfan syndrome"),
    ("DIAGNOSIS: ATRIAL FIBRILLATION, WARFARIN CONTINUED", "warfarin"), ("Mild MR. Aortic Stenosis", "aortic stenosis"),
    ("MR Carotid Stenosis", "carotid stenosis"), ("Drug name: Warfarin", "warfarin"), ("Medication name | Apixaban", "apixaban"),
    ("Patient: Hypertension, Diabetes", "hypertension"), ("Sig Aspirin 75 mg", "aspirin"),
])
def test_what_stands_beside_a_name_is_still_found(text: str, term: str) -> None:
    assert term in report_terms.found(text)


def test_a_text_full_of_terms_is_read_in_time() -> None:
    names = sorted(report_terms.every_term())
    start = time.monotonic()
    report_terms.found("\n".join(names * 3)[:200_000])
    assert time.monotonic() - start < 8


def test_one_line_without_an_end_is_read_whole() -> None:
    assert set(report_terms.found("x " * 3000 + "warfarin " + "y " * 3000 + "epilepsy")) == {"warfarin", "epilepsy"}
