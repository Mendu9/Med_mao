"""Verification review (round 9) of the round-8 fixes: the reviewer's own inputs."""
from __future__ import annotations

import re

import pytest

from mao.public_search import doses, medicines
from tests.public_search.no_dose import amounts

_DOSE_FIGURE = r"(?<![A-Za-z\d.])(?:0\.4|0\.5|0\.01|0\.005|0\.1|2|3|4|5|7\.5|8|10|20|81|100|150|200|250|300|325)(?![\d.])"

#: 1, 2, 3, 4, 5, 6: a dose these must not show.
NOT_SHOWN = [
    # 1: an interval after a dose
    "mean dose 200 (95% CI 150 to 250)",
    "aspirin dose 95% CI, 100 to 300",
    "dose (95% CI: 100, 300)",
    "dose 95%CI 100 to 300",
    "dose % CI 100 to 300",
    "mean aspirin dose 2.5 (95% CI 2.0 to 3.0)",
    # 2: per-cent strengths
    "twenty percent mannitol",
    "three per cent saline",
    "3% sterile hypertonic saline",
    "hypertonic saline at concentrations of 3%",
    "saline at a concentration of 3%",
    "saline of 3%",
    "saline: 3%",
    "hypertonic saline, either 3%, or 7.5%",
    "5% (minoxidil)",
    "TXA 3%",
    "GTN 0.4%",
    "atropine 0.01%",
    "timolol 0.5%",
    "latanoprost 0.005%",
    "tacrolimus 0.1%",
    "epinephrine 1%",
    "capsaicin 8%",
    "morphine 10%",
    # 3: the power-of-ten exception
    "aspirin P = 100 x 10^-2",
    "aspirin P = 81 x 10^-0",
    "aspirin P=81x10^-0",
    "aspirin P < 10 -5",
    "aspirin P = 10-325",
    # 4: frequencies after a numbered name
    "aspirin type 2 q8h", "aspirin class 4 q8h", "aspirin type 2 qd", "aspirin type 2 qhs", "aspirin type 2 mane",
    "aspirin type 2 nocte", "aspirin type 2 b.i.d.", "aspirin type 5 every day", "aspirin type 5 each",
    "aspirin type 5 tsp", "aspirin type 5 teaspoons", "aspirin type 5 x/week",
    # 5: a bracket read as a dose
    "Aspirin was given at [81].",
    "aspirin 81 mg, versus [325]",
    "aspirin 81 mg and [325]",
    # 6: an effect-size name before a whole number in a dose field
    "aspirin dose HR 100",
    "aspirin RR 81",
]


@pytest.mark.parametrize("text", NOT_SHOWN)
def test_no_dose_is_shown(text) -> None:
    shown = doses.hide(text)
    assert not re.search(_DOSE_FIGURE, shown), shown


@pytest.mark.parametrize("text", [t for t in NOT_SHOWN if "CI" not in t and "P" not in t.split()[1:2]
                                  and not t.startswith(("aspirin type", "aspirin class", "aspirin RR", "aspirin dose HR"))])
def test_the_check_finds_each_strength_and_bracket_unmasked(text) -> None:
    assert amounts(text), text


@pytest.mark.parametrize(("text", "kept"), [
    ("Aspirin 75 mg daily (95% CI 0.70-0.92; P = 4.94 × 10-8).", ["95", "0.70", "0.92", "4.94", "10", "8"]),
    ("Aspirin 75 mg daily: HR 0.80 (95% CI 0.70 to 0.92).", ["0.80", "95", "0.70", "0.92"]),
    ("Aspirin 75 mg daily was used [12, 13] and [59–61].", ["12", "13", "59", "61"]),
    ("Aspirin 75 mg daily; type 2 diabetes; grade 3 bleeding.", ["2", "3"]),
    ("Aspirin 75 mg daily: RR 1.2, HR 12.", ["1.2", "12"]),
])
def test_the_exceptions_still_keep_these(text, kept) -> None:
    shown = doses.hide(text)
    assert [f for f in re.findall(r"\d+(?:\.\d+)?", shown) if f != "75"] == kept, shown


@pytest.mark.parametrize("text", [
    "Ticagrelor 5.5% vs aspirin 6.6% (HR 0.89).",
    "Bleeding was 2.1% with ticagrelor and 1.5% with clopidogrel.",
    "Stroke recurred in 3% of patients on aspirin.",
])
def test_event_rates_still_stay(text) -> None:
    assert re.findall(r"\d+(?:\.\d+)?%", doses.hide(text)) == re.findall(r"\d+(?:\.\d+)?%", text)


# --- relevance ------------------------------------------------------------------------------------------------------

# (The either/or tests of this round were removed with the either/or reading itself: owner ruling, fourth run,
# point 3; tests/public_search/test_rulings_run_four.py checks that every medicine named must be concerned.)


def test_non_statin_therapy_does_not_concern_a_statin() -> None:
    named = medicines.named("Does atorvastatin prevent a second stroke?")
    assert not medicines.concerns("Non-statin therapy after stroke.", named)
    assert not medicines.concerns("Non statin lipid lowering after stroke.", named)
    assert medicines.concerns("Atorvastatin after stroke.", named)
    # fifth-run ruling 2: the class is not the member; a class question accepts it
    assert not medicines.concerns("Statins after stroke.", named)
    assert medicines.concerns("Statins after stroke.", medicines.named("Do statins prevent a second stroke?"))
    assert not medicines.concerns("Non-statin therapy after stroke.", medicines.named("Do statins help?"))


@pytest.mark.parametrize("text", ["Vitamin-D and falls.", "25-hydroxyvitamin D levels and stroke.",
                                  "1,25-dihydroxyvitamin D in dementia.", "Vit D after stroke."])
def test_vitamin_d_in_its_other_spellings(text) -> None:
    assert medicines.concerns(text, medicines.named("Does vitamin D prevent falls?"))


def test_vitamin_b12_spaced() -> None:
    assert medicines.concerns("Vitamin B 12 deficiency.", medicines.named("Is vitamin B12 linked to dementia?"))


def test_vitamin_d_or_k_names_both() -> None:
    assert [m.name for m in medicines.named("Does vitamin D or K help bones?")] == ["vitamin d", "vitamin k"]


#: Confirmation pass (round 9, NEW-1): a strength marked w/v, a concentration, a hypertonic solution, an inhaled or
#: nasal strength, and spoonfuls after a numbered name.
@pytest.mark.parametrize("text", [
    "aspirin twenty per cent w/v",
    "aspirin 20 per cent (w/v)",
    "concentration 3% of saline",
    "a 3 % hypertonic",
    "sevoflurane 2%",
    "dexmedetomidine 0.5% nasal",
    "aspirin type 5 spoonfuls",
])
def test_confirmation_pass_strengths_are_hidden(text) -> None:
    shown = doses.hide(text)
    assert not re.search(r"\d|twenty", shown), shown


def test_the_check_reads_a_spaced_citation_as_a_citation() -> None:
    line = (f"Exercise lowers blood pressure, like medicines \\[ {doses.MARKER} \\], and reduces arterial stiffness"
            " \\[ 37 \\]. It improves lipids \\[ 38 \\].")
    assert amounts(line) == []
    assert amounts("Aspirin was given at \\[ 81 \\].")


def test_the_check_reads_an_abbreviated_time_as_a_time() -> None:
    """Fourth run, E09 (PMID 19940321): "a 1-yr, twice-weekly ... walking program" is a duration."""
    assert amounts("the effect of a 1-yr, twice-weekly, group-based walking program") == []
    assert amounts("aspirin for 2 wks, then 3 mos, once daily") == []
    assert amounts("aspirin 1-tab twice-weekly")
