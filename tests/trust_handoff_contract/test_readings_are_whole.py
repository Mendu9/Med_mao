"""SLICE-F1: a vital sign or laboratory value is read whole or not at all, in a note and in the caller's fields, and what is not read is counted."""
from __future__ import annotations

import time

import pytest

from mao.trust.handoff.effective import _stated_readings, stated_readings
from mao.trust.handoff.extract import _LABS, _VITALS, extract

UM, MU = "\u00b5mol/L", "\u03bcmol/L"


@pytest.mark.parametrize(("text", "name", "number", "unit"), [
    ("HbA1c 7.5%", "hba1c", "7.5", "%"), ("HbA1c 7,5 %", "hba1c", "7.5", "%"), ("HbA1c of 8.2%.", "hba1c", "8.2", "%"),
    ("HbA1c: 7.5", "hba1c", "7.5", ""), ("HbA1c 58 mmol/mol", "hba1c", "58", "mmol/mol"), ("HbA1c 7.5% (58 mmol/mol)", "hba1c", "7.5", "%"),
    ("HbA1c 7.5%, metformin increased to 1000 mg", "hba1c", "7.5", "%"), ("eGFR 42ml/min", "egfr", "42", "mL/min"),
    ("eGFR 48 mL/min/1.73 m\u00b2", "egfr", "48", "mL/min/1.73m2"), ("creatinine 1.2 mg/dL", "creatinine", "1.2", "mg/dL"),
    (f"creatinine 120 {UM}", "creatinine", "120", "umol/L"), (f"creatinine 1200 {MU}", "creatinine", "1200", "umol/L"),
    ("glucose 7.8 mmol/L", "glucose", "7.8", "mmol/L"), ("INR 10.5", "inr", "10.5", ""), ("TSH 0,45", "tsh", "0.45", ""),
    ("sodium 128.5", "sodium", "128.5", ""), ("MMSE 22/30", "mmse", "22", ""), ("temperature 38.25", "temperature", "38.25", ""),
    ("Weight: 72,5kg", "weight", "72.5", ""), ("BP 128/76, HR 36", "blood_pressure", "128/76", "")])
def test_a_value_is_read_whole_with_its_unit(text: str, name: str, number: str, unit: str) -> None:
    facts = extract(text)
    assert (name, number, unit) in facts.readings and name not in dict(facts.unread_readings)
    if name != "glucose":                                    # its line is a finding, with the unit
        assert dict(facts.vitals + facts.labs)[name] == number


@pytest.mark.parametrize(("text", "name", "why"), [
    ("HbA1c < 7 %", "hba1c", "comparison"), ("HbA1c <(7) %", "hba1c", "comparison"), ("eGFR >60", "egfr", "comparison"), ("target HbA1c 7 %", "hba1c", "comparison"),
    ("HbA1c goal below 8", "hba1c", "comparison"), ("HbA1c 7 % target", "hba1c", "comparison"), ("HbA1c 7 % or less", "hba1c", "comparison"),
    ("HR \u2265 100", "heart_rate", "comparison"), ("HbA1c 7.0-7.5 %", "hba1c", "several"), ("HbA1c 7.0 % to 7.5 %", "hba1c", "several"),
    ("INR 2\u20133", "inr", "several"), ("sodium 138 140 139", "sodium", "several"), ("HbA1c 1,200", "hba1c", "form"),
    ("HbA1c 12/03/2024: 7.5%", "hba1c", "form"), ("HbA1c 7.5 g/L", "hba1c", "form"), ("HbA1c 7.5 mmol/L", "hba1c", "form"), ("RR 0.50", "respiratory_rate", "form"),
    ("HbA1c 75 %", "hba1c", "outside"), ("creatinine 5000 umol/L", "creatinine", "outside"), (f"creatinine 1.2 {UM}", "creatinine", "outside"),
    ("HbA1c 9.1 % in March, now 7.4 %", "hba1c", "contradictory"), ("HbA1c 9.1 %\nHbA1c 7.4 %", "hba1c", "contradictory"),
    ("creatinine 1.2 mg/dL\ncreatinine 200 umol/L", "creatinine", "contradictory")])
def test_what_is_not_one_value_is_not_used_and_counted_without_the_value(text: str, name: str, why: str) -> None:
    facts = extract(text)
    assert name not in dict(facts.vitals + facts.labs) and name not in {n for n, _, _ in facts.readings}
    assert (name, why) in facts.unread_readings


@pytest.mark.parametrize(("text", "name", "why"), [
    ("TSH .05", "tsh", "form"), ("HbA1c 7 .5%", "hba1c", "form"), ("HbA1c 7. 5%", "hba1c", "form"), ("HbA1c 12 March 7.5%", "hba1c", "form"),
    ("HbA1c 12th March 7.5%", "hba1c", "form"), ("HbA1c 9.1%, 7.4%", "hba1c", "contradictory"), ("HbA1c 9.1% March, 7.4% June", "hba1c", "contradictory"),
    ("eGFR 42 (previous 55)", "egfr", "contradictory"), ("MMSE 24/30 (2022), 21/30 (2024)", "mmse", "contradictory"), ("MMSE 12 months ago 21", "mmse", "form"),
    ("MMSE 45/30", "mmse", "outside"), ("Vitamin B12 1000 mcg injection", "b12", "form"), ("Sodium 500 mg", "sodium", "form"),
    ("glucose at 2 h 11.2", "glucose", "form"), ("HR 95% CI", "heart_rate", "form"), ("weight up 10 kg", "weight", "form"), ("weight +10 kg", "weight", "form"),
    ("SpO2 940", "oxygen_saturation", "outside"), ("HbA1c 6 monthly", "hba1c", "form"), ("INR 3 weekly", "inr", "form"), ("glucose 4 hourly", "glucose", "form"),
    ("INR 2 times a week", "inr", "form"), ("B12 1000 micrograms", "b12", "form"), ("B12 12 injections", "b12", "form"), ("HbA1c 7\u00b75%", "hba1c", "form"),
    ("creatinine 1'200", "creatinine", "form"), ("HbA1c 9.1% fell to 7.4%", "hba1c", "contradictory"), ("HbA1c 9.1%, repeat 7.4%", "hba1c", "contradictory"),
    ("HbA1c 9.1%; now 7.4%", "hba1c", "contradictory"), ("weight 80kg, now 72kg", "weight", "contradictory"), ("BP 128/76 mmHg, 150/90 mmHg", "blood_pressure", "contradictory"), ("weight 72 kg (was 80 kg)", "weight", "contradictory")])
def test_a_number_that_is_not_the_value_is_not_read_as_one(text: str, name: str, why: str) -> None:
    facts = extract(text)
    assert name not in dict(facts.vitals + facts.labs) and name not in {n for n, _, _ in facts.readings}
    assert (name, why) in facts.unread_readings


@pytest.mark.parametrize(("text", "name", "number"), [
    ("TSH 0.45 (0.4-4.0)", "tsh", "0.45"), ("sodium 138 mmol/L", "sodium", "138"), ("MMSE 24/30 12 months ago", "mmse", "24"), ("HR 72, RR 16", "heart_rate", "72"),
    ("HbA1c 7.5% (2024)", "hba1c", "7.5"), ("HbA1c 7.5%, 7.5% in June", "hba1c", "7.5"), ("eGFR 42, BP 128/76", "egfr", "42"), ("HR 72 bpm, BP 128/76", "heart_rate", "72"),
    ("HR 72 (regular)", "heart_rate", "72"), ("HR - 72", "heart_rate", "72"), ("BP 128/76 on 12/03", "blood_pressure", "128/76"), ("eGFR 42 on 12 March", "egfr", "42"),
    ("SpO2 96%; FiO2 40%", "oxygen_saturation", "96"), ("SpO2 96 % on FiO2 40 %", "oxygen_saturation", "96"), ("HR 72, 12 breaths", "heart_rate", "72"),
    ("HR 72, 12 breaths/min", "heart_rate", "72"), ("RR 12 breaths per minute", "respiratory_rate", "12"), ("RR 12 breaths", "respiratory_rate", "12"),
    ("RR 12 breaths/min", "respiratory_rate", "12"), ("glucose 7.8 mmol/L, LDL 2.1 mmol/L", "glucose", "7.8"), ("glucose 7.8 mmol/L, HDL 1.1 mmol/L", "glucose", "7.8"),
    ("HR 72 at 10:30", "heart_rate", "72"), ("HbA1c 7.5%, SpO2 94%", "hba1c", "7.5"), ("HbA1c 7.5 %; oxygen saturation 14 %", "hba1c", "7.5"), ("INR 2.5 on warfarin 3 mg", "inr", "2.5"), ("HbA1c 7.5 %, metformin up to 500 mg", "hba1c", "7.5")])
def test_a_number_of_something_else_beside_it_does_not_hide_the_value(text: str, name: str, number: str) -> None:
    facts = extract(text)
    assert {n: v for n, v, _ in facts.readings}[name] == number and name not in dict(facts.unread_readings)


@pytest.mark.parametrize(("text", "number", "unit"), [
    ("HbA1c 7.0% (53 mmol/mol)", "7.0", "%"), ("HbA1c 58 mmol/mol (7.5%)", "58", "mmol/mol"), ("HbA1c 7.5% / 58 mmol/mol", "7.5", "%"),
    ("HbA1c 7.5% (59 mmol/mol)", "7.5", "%"), ("HbA1c 7.4% (58 mmol/mol)", "7.4", "%"), ("HbA1c 7,5 %\nHbA1c 58 mmol/mol", "7.5", "%"), ("HbA1c 6.5% (48 mmol/mol)", "6.5", "%")])
def test_hba1c_in_both_units_is_one_reading_if_they_agree_by_the_formula(text: str, number: str, unit: str) -> None:
    facts = extract(text)
    assert ("hba1c", number, unit) in facts.readings and facts.is_complete()


def test_hba1c_in_both_units_agrees_over_the_whole_range_and_only_within_rounding() -> None:
    for ifcc in range(20, 150):
        percent = 0.09148 * ifcc + 2.152
        assert dict(extract(f"HbA1c {percent:.1f}% ({ifcc} mmol/mol)").labs), ifcc
        for off in (-0.2, 0.2):
            assert extract(f"HbA1c {percent + off:.1f}% ({ifcc} mmol/mol)").unread_readings == (("hba1c", "contradictory"),), ifcc
    for text in ("HbA1c 7.5% (53 mmol/mol)", "HbA1c 7.5% (57 mmol/mol)", "HbA1c 53 mmol/mol (7.5%)"):
        assert extract(text).readings == () and extract(text).unread_readings == (("hba1c", "contradictory"),)


def test_a_long_note_of_readings_is_read_in_a_moment() -> None:
    for text in (("HbA1c 7.5 % " * 4000)[:40_000], "HbA1c 7.5 %\n" * 3500, "\n".join(f"HbA1c {n / 100} %" for n in range(300, 2000)),
                 "INR " + "2.5 " * 9000, "hba1c" + " " * 40_000 + "7", "target " * 5000 + "HbA1c 7"):
        start = time.perf_counter()
        extract(text)
        assert time.perf_counter() - start < 3
    for line in ("hba1c" + " " * 40_000 + "7", "target " * 5000 + "HbA1c 7", "hba1c -" * 5000):
        start = time.perf_counter()
        for reader in (*_VITALS, *_LABS):
            reader.all(line)
        assert time.perf_counter() - start < 1


def test_the_place_of_a_reading_is_its_place_in_the_whole_line() -> None:
    line = "word " * 60 + "HR 72 and rest"
    (read,) = _VITALS[0].all(line)
    assert line[read.start:read.end] == "HR 72"


def test_a_medicine_given_per_litre_is_a_medicine() -> None:
    for text in ("Heparin 5 units/l flush", "Dextrose 50 g/L iv", "Potassium chloride 20 mg/L infusion", "Sodium chloride 9 g/L iv", "Calcium gluconate 10 mg/L iv"):
        assert extract(text).medications == (text,)


def test_the_account_says_that_an_unread_value_is_missing() -> None:
    assert extract("HbA1c 7.5%").is_complete()
    for text in ("HbA1c 7.0-7.5 %", "HbA1c 9.1 %\nHbA1c 7.4 %"):
        assert not extract(text).is_complete()


def test_a_laboratory_value_in_mg_is_no_medicine() -> None:
    for text in ("Creatinine 1.2 mg/dL", "glucose 140 mg / dL", "CRP 12 mg/L", "Zinc 90 mcg/dL"):
        assert extract(text).medications == ()
    for text in ("Metformin 500 mg daily", "gentamicin 5 mg/kg", "Oramorph 10 mg/ml"):
        assert extract(text).medications == (text,)


def test_equal_values_are_one_value_and_a_name_inside_a_word_is_none() -> None:
    assert extract("HbA1c 7.5 %\nHbA1c 7,5").labs == (("hba1c", "7.5"),)
    for text in ("name 123", "nasal 140", "tempo 44", "HbA1c was discussed"):
        facts = extract(text)
        assert not (facts.vitals or facts.labs or facts.unread_readings), text


@pytest.mark.parametrize(("stated", "read", "unread"), [
    ("HbA1c 7,5 %", {"hba1c": "7.5"}, ()), ("HbA1c 58 mmol/mol", {"hba1c": "58"}, ()), ("creatinine 1.2 mg/dL", {"creatinine": "1.2"}, ()),
    ("potassium 2,8 mmol/L", {"potassium": "2.8 mmol/L"}, ()), ("glucose 7.8 mmol/L", {"glucose": "7.8 mmol/L"}, ()),
    ("HbA1c <7 %", {}, (("hba1c", "comparison"),)), ("HbA1c 1,200", {}, (("", "form"),)), ("HbA1c 75 %", {}, (("hba1c", "outside"),)),
    ("HbA1c 9.1 %; HbA1c 7.4 %", {}, (("hba1c", "contradictory"),)), ("Nkemdirim 5", {}, (("", "form"),)),
    ("HbA1c 7.5 %; TSH 0.45; INR 2-3", {"hba1c": "7.5", "tsh": "0.45"}, (("", "form"),))])
def test_a_callers_reading_follows_the_same_rules(stated: str, read: dict, unread: tuple) -> None:
    assert stated_readings({"labs": stated}, "labs", _LABS) == (read, unread)
    assert _stated_readings({"labs": stated}, "labs", _LABS) == tuple(f"{name}={value}" for name, value in read.items())


def test_two_different_vital_signs_are_not_settled_either() -> None:
    assert stated_readings({"vitals": "HR 72; HR 80"}, "vitals", _VITALS) == ({}, (("heart_rate", "contradictory"),))
    facts = extract("HR 36\nHR 120\nweight 80 kg\nBP 128/76, 150/90")
    assert facts.vitals == (("weight", "80"),) and facts.unread_readings == (("blood_pressure", "contradictory"), ("heart_rate", "contradictory"))
    assert not facts.is_complete()


def test_a_score_over_its_scale_is_never_in_the_evidence_brief() -> None:
    """Without the scale beside it the full assistant still gets it, as before."""
    facts = extract("MMSE 44")
    assert facts.labs == (("mmse", "44"),) and facts.readings == () and facts.unread_readings == (("mmse", "outside"),)
    assert extract("MMSE 45/30").labs == ()
