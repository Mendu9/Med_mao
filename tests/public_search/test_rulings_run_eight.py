"""Owner rulings on the eighth run, 2026-12-18, point 1: a range is always hidden whole.

A per-cent or other range ("lidocaine 0.5%-2%", "5 mg-10 mg", "between 0.5% and 2%") is never shown by halves: if any
part of it is hidden, all of it is. The automatic dose check flags any range left half hidden. An interval that is not
a dose stays whole and visible; one in a dose field is shown whole or hidden whole, never by halves.
"""

from __future__ import annotations

import re

import pytest

from mao.public_search import doses
from tests.public_search import no_dose

M = doses.MARKER
#: The E08 sentence of the eighth run (PMID 40638504), whose source writes the bound as "0.85%-2.86".
E08 = ("DOACs did not significantly reduce recurrent stroke (HR: 0.95; 95% CI: 0.81-1.09; p=0.44), or major bleeding "
       "(HR: 1.56; 95% CI: 0.85%-2.86; p=0.15) compared to aspirin.")


def _figures(text: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)*", text.replace(M, ""))


@pytest.mark.parametrize("text", [
    "lidocaine 0.5%-2% was used",
    "a 1%-2% solution",
    "3%-7.5% hypertonic saline",
    "lidocaine 0.5% to 2% was used",
    "lidocaine 0.5 %–2 % was infiltrated",
    "between 0.5% and 2% lidocaine",
    "took 5 mg-10 mg daily",
    "metformin 500mg-1000mg",
    "aspirin 75 mg to 150 mg",
    "apixaban 2.5-5 mg twice daily",
])
def test_a_range_of_strengths_or_amounts_is_hidden_whole(text):
    shown = doses.hide(text)
    assert shown.count(M) == 1, shown
    assert _figures(shown) == [], shown
    assert no_dose.amounts(shown) == [], shown


def test_the_eighth_run_interval_is_never_shown_by_halves():
    shown = doses.hide(E08)
    assert "0.85%-2.86" in shown or ("0.85" not in shown and "2.86" not in shown), shown
    assert no_dose.amounts(shown) == [], shown


@pytest.mark.parametrize("text", [
    "major bleeding 0.85%-2.86% in both groups",
    "bleeding 1.2%-3.4% with warfarin and 1.0%-2.9% with apixaban",
    "HR 0.80 (95% CI 0.65-0.85)",
    "rates ranged from 2% to 4% across trials",
])
def test_an_interval_or_rate_that_is_not_a_dose_stays_whole(text):
    assert doses.hide(text) == text


@pytest.mark.parametrize("text", [
    f"lidocaine {M}-2% was used",
    f"a 1%-{M} solution",
    f"lidocaine 0.5% to {M} was used",
    f"lidocaine {M} to 2% was used",
    f"between {M} and 2% lidocaine",
    f"between 0.5% and {M} lidocaine",
    f"95% CI: 0.85%-{M}; p=0.15",
    f"apixaban {M}–5 twice daily",
])
def test_the_dose_check_flags_a_range_left_half_hidden(text):
    assert no_dose.amounts(text) != [], text


@pytest.mark.parametrize("text", [
    f"lidocaine {M} was used",
    f"apixaban {M} twice daily for 12 months",
    f"aspirin {M} (HR 0.80; 95% CI 0.65-0.85)",
])
def test_the_dose_check_still_passes_a_whole_marker(text):
    assert no_dose.amounts(text) == [], text


@pytest.mark.parametrize("text", [
    f"Serious adverse event rates were {M} per 100 person-years in those given apixaban and {M} per 100 person-years "
    "in those given aspirin.",
    f"bleeding with apixaban {M}: 2.1 per 1000 patient-years",
])
def test_the_dose_check_reads_a_rate_per_person_years_as_a_rate(text):
    """Eighth run, E08 (PMID 38320511): "per 100 person-years" is a rate's denominator, not an amount."""
    assert no_dose.amounts(text) == [], text


def test_the_dose_check_still_flags_an_amount_before_person_years_words():
    assert no_dose.amounts(f"apixaban {M} or 100 mg per person") != []


# Review of ebbad1b..85d07cd, MEDIUM-1: ranges joined by other words and marks are hidden whole too.
@pytest.mark.parametrize("text", [
    "lidocaine 0.5% up to 2% was used",
    "lidocaine 0.5% through 2% was used",
    "lidocaine 0.5%~2% was used",
    "lidocaine 0.5%--2% was used",
    "apixaban 2.5 mg up to 5 mg twice daily",
])
def test_a_range_joined_by_up_to_through_or_a_tilde_is_hidden_whole(text):
    shown = doses.hide(text)
    assert _figures(shown) == [], shown
    assert no_dose.amounts(shown) == [], shown


@pytest.mark.parametrize("text", [
    f"lidocaine {M} up to 2% was used",
    f"lidocaine {M} through 2% was used",
    f"lidocaine {M}~2% was used",
    f"lidocaine 0.5% up to {M} was used",
])
def test_the_dose_check_flags_these_half_hidden_ranges(text):
    assert no_dose.amounts(text) != [], text


@pytest.mark.parametrize("text", [f"lidocaine {M} to {M} was used", f"lidocaine {M}-{M} was used",
                                  f"lidocaine between {M} and {M} was used", f"days {M} – {M}"])
def test_a_range_hidden_as_two_joined_markers_is_reported_as_split(text):
    """MEDIUM-4: nothing is shown, so it is no amount, but the masker hides a range as one marker."""
    assert no_dose.split_ranges(text) != [] and no_dose.amounts(text) == [], text


@pytest.mark.parametrize("text", ["lidocaine 0.5%-2% was used", "took 5 mg-10 mg daily", "between 0.5% and 2% lidocaine",
                                  "days 1-7 of apixaban 5 mg to 10 mg", "lidocaine 0.5% up to 2% was used"])
def test_the_masker_never_leaves_a_split_range(text):
    assert no_dose.split_ranges(doses.hide(text)) == [], doses.hide(text)


# MEDIUM-2: a comparator strength after a hidden one ("0.5% bupivacaine versus 0.25%") is a strength too.
@pytest.mark.parametrize("text", [
    "0.5% bupivacaine versus 0.25% for nerve block",
    "2% lidocaine or 1% for infiltration",
    "3% hypertonic saline compared with 0.9%",
])
def test_a_comparator_strength_after_a_hidden_one_is_hidden(text):
    shown = doses.hide(text)
    assert _figures(shown) == [], shown
    assert no_dose.amounts(shown) == [], shown


@pytest.mark.parametrize("text", [
    f"{M} bupivacaine versus 0.25% for nerve block",
    f"{M} lidocaine or 1% for infiltration",
])
def test_the_dose_check_flags_a_comparator_strength_left_after_a_hidden_one(text):
    assert no_dose.amounts(text) != [], text
