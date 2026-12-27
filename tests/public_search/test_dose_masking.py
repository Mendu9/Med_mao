"""Owner ruling A14, layer 2 (2026-12-16): on the public demo every dose amount in every shown title, conclusion,
abstract section, passage and source line is replaced by a visible marker, whatever the question, and one fixed line
says so. Everything else stays the record's own text: the shown text is verbatim except dose markers.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from mao.public_search import display, doses, library, pubmed, respond
from mao.public_search.library import Passage
from tests.public_search.no_dose import amounts
from tests.public_search.records import raw

MARKER = "[dose hidden on this demo]"
NOTE = "Doses are hidden on this public demo; open the source for the full text."

#: The owner's list (numbers with mg, mcg, µg, g, mL, IU, units, mg/kg, mmol and ranges), with the ways papers write them.
DOSES = [
    "75 mg", "75mg", "2.5 mg", "2·5 mg", "0.5 mg", ".5 mg", "1,000 mg", "100 mcg", "50 µg", "50 μg", "50 ug", "1 g",
    "2 g", "10 mL", "10 ml", "5000 IU", "5,000 IU", "10 units", "1 unit", "5 U", "1 mg/kg", "0.9 mg/kg",
    "1 mg/kg/day", "40 mg/day", "20 mg/d", "20 mmol", "20 mmol/L", "10 mEq", "10-20 mg", "10–20 mg", "10 — 20 mg",
    "10 to 20 mg", "5 or 10 mg", "2.5/5 mg", "5, 10 and 20 mg", "10 mg ± 2", "5-mg", "five milligrams",
    "500 milligrams", "250 micrograms", "1 gram", "2 grams", "10 millilitres", "10 milliliters", "10 international units",
    "half a gram",
    # Review of 8185a50 (findings 2, 3, 10): older and other ways of writing an amount.
    "10 microg/kg", "10 mug", "2.4 million units", "3 MIU", "3 MU", "50 000 IU", "50\u00a0000 IU", "5\u2009000 units",
    "18 × 10⁶ IU", "18 x 10^6 IU", "5 mgs", "1 gm", "5 cc", "5 u", "5\u200bmg", "thirteen milligrams",
    "+4.2 to +8.3 mL/kg/min",
    # Second review round (findings A, B, E, G): lists, brackets, line breaks, other spaces and hyphens, superscripts.
    "10, 20, 40, and 80 mg", "2.5, 5, 10, 20 and 40 mg", "10- and 20-mg", "40 (20–80) mg", "12.4 (5.1) mg/kg",
    "75 mg (IQR, 50–100)", "75\nmg", "75\u2002mg", "75\u200amg", "75\u3000mg", "75    mg", "75\u2011mg", "75\u00admg",
    "5000 I.U.", "10⁶ IU", "18 · 10⁶ IU", "one hundred milligrams", "two hundred and fifty mg", "50\u2007000 IU",
    "50'000 IU", "5 mcgs", "10 mU",
    # Third review round (finding 3): more spellings.
    "10,000 IUs", "10 mls", "10 mLs", "400 I.U", "20 millimoles", "10 milliequivalents", "10k IU", "75mgOD", "½ mg",
    "2½ mg",
]
#: Third review round (findings 1, 2, 4): in a sentence that states a dose, no figure stays, however it is written,
#: except an effect size, a P value, a count or a time, and a percentage.
DOSE_SENTENCES = [
    "The median daily dose was 40 mg (interquartile range 20–80).",
    "Doses were 40 mg (95% CI 32–48) on average.",
    "The dose was 40 mg [20–80].",
    "The dose was 40 mg (Q1–Q3: 20–80).",
    "The dose was 40 mg; IQR 20–80.",
    "Patients took 12.4 mg/kg (standard deviation 3.1).",
    "The median was 40 (interquartile range, 20–80) mg.",
    "We gave doses of 25 and 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425 mg.",
    "Doses were titrated from 50 mg to 200 over a month.",
    "The dose was increased by 25 mg, then by 25 every week.",
    "We compared low-dose (81) versus high-dose (325 mg) aspirin.",
]
#: Fourth review round (findings 1-7): in a field (a section, a passage) that names a dose unit, a dose word or a
#: medicine, every figure is hidden except the kept kinds, however the amount is laid out.
DOSE_FIELDS = [
    "Daily dose (mg): 50 vs 100.",
    "Starting dose (mg) Target dose (mg) Ramipril 1.25–2.5 10 Lisinopril 2.5–5 20–35",
    "Doses were 0.5, 1 and 2 (all in mg).",
    "Patients started atorvastatin 10 mg daily. The dose was doubled to 20 after a month.",
    "High-intensity statin (40 mg or more), e.g. Atorvastatin 80 or rosuvastatin 20.",
    "Doses were titrated from 0.25 mg to .5 daily.",
    "We gave doses of 10 mg,20 or 40.",
    "ASPIRIN 81 MG DAILY OR 325 FOR SECONDARY PREVENTION",
    "Patients took ٥٠ mg.",
    "Atorvastatin was increased to 80 in everyone.",
]
#: What stays in a dose sentence.
KEPT = ("Aspirin 75 mg reduced stroke by 20% (HR 0.80; P = 0.01) over 12 weeks in 400 patients (n = 400).",
        f"Aspirin {MARKER} reduced stroke by 20% (HR 0.80; P = 0.01) over 12 weeks in 400 patients (n = 400).")
#: An amount right after a letter or a comma is still an amount (finding 3).
JOINED = [("2x5 mg", f"{MARKER}x{MARKER}"), ("rivaroxaban 20 mg,15 mg", f"rivaroxaban {MARKER},{MARKER}"),
          ("aspirin,75 mg", f"aspirin,{MARKER}")]
#: Numbers that are not doses stay as written.
NOT_DOSES = [
    "in 2019", "n = 3,402", "95% CI 0.80–0.95", "hazard ratio 0.78", "aged 65 years", "10 groups", "5 million people",
    "phase 3", "a follow-up of 2.5 years", "a body weight of 70 kg", "30 minutes", "1 in 4 adults", "12 trials",
    "grade 2", "a 10 mmHg fall",
]


@pytest.mark.parametrize("dose", DOSES)
def test_a_dose_amount_is_replaced_by_the_marker(dose) -> None:
    assert doses.hide(f"Patients took {dose} daily.") == f"Patients took {MARKER} daily."


@pytest.mark.parametrize("dose", DOSES)
def test_the_independent_check_finds_each_dose_before_and_none_after(dose) -> None:
    assert amounts(f"Patients took {dose} daily.")
    assert amounts(doses.hide(f"Patients took {dose} daily.")) == []


@pytest.mark.parametrize("sentence", DOSE_SENTENCES)
def test_no_figure_stays_in_a_sentence_that_states_a_dose(sentence) -> None:
    import re

    hidden = doses.hide(sentence)
    # A percentage ("95% CI") and an identifier ("Q1") are kept by design; nothing else with a figure stays.
    assert MARKER in hidden and re.search(r"[\d½¼¾⅓⅔⅛]", re.sub(r"\d+%|[A-Za-z]-?\d+", "", hidden)) is None, hidden
    assert amounts(hidden) == []


@pytest.mark.parametrize("sentence", DOSE_SENTENCES)
def test_the_independent_check_finds_a_figure_left_in_a_dose_sentence(sentence) -> None:
    assert amounts(sentence)
    assert amounts(f"Patients took {MARKER} (range 20–80).")


@pytest.mark.parametrize("field", DOSE_FIELDS)
def test_no_figure_stays_in_a_field_that_names_a_dose_or_a_medicine(field) -> None:
    import re

    hidden = doses.hide(field)
    assert MARKER in hidden and re.search(r"[\d½¼¾⅓⅔⅛\u0660-\u0669]", hidden) is None, hidden
    assert amounts(hidden) == []


def test_one_before_a_dose_noun_is_hidden_and_one_of_is_kept() -> None:
    assert doses.hide("Take one tablet of aspirin.") == f"Take {MARKER} tablet of aspirin."
    assert doses.hide("Aspirin was one of the drugs given.") == "Aspirin was one of the drugs given."


def test_a_list_number_and_an_odds_ratio_stay_in_a_dose_field() -> None:
    text = "1. Warfarin and dabigatran did not differ (OR 0.98, 95% CI 0.88-1.08, P = 0.61) within 4·5 h."
    assert doses.hide(text) == text


#: Fifth review round: a dose label, a frequency or route with no unit, a brand name, "OR" between doses, fractions.
ROUND_5 = [
    "Death occurred in 7.3% of the 81 group and 7.5% of the 325 group with aspirin.",
    "The active arm received 81 daily.",
    "Xarelto 15 once daily was compared with placebo.",
    "Colchicine 0.5 once daily or placebo.",
    "tPA 0.6 vs 0.9 in Asian patients.",
    "WARFARIN 2.5 OR 5.0 DAILY",
]


@pytest.mark.parametrize("field", ROUND_5)
def test_round_five_doses_are_hidden(field) -> None:
    import re

    hidden = doses.hide(field)
    assert re.search(r"\d", re.sub(r"\d+(?:\.\d+)?%", "", hidden)) is None, hidden
    assert amounts(hidden) == []


def test_one_and_a_half_tablets_and_a_quarter_tablet_are_hidden() -> None:
    assert doses.hide("Take one and a half tablets.") == f"Take {MARKER} tablets."
    assert doses.hide("Take a quarter tablet.") == f"Take a {MARKER} tablet."


def test_a_record_that_states_a_dose_anywhere_hides_figures_in_every_section() -> None:
    study = replace(DOSED, title="Alteplase dosing in Asian patients", conclusions=(),
                    abstract=(("METHODS", "Patients received alteplase 0.6 mg/kg or 0.9 mg/kg."),
                              ("RESULTS", "Outcomes were similar for 0.6 versus 0.9.")))
    hidden = doses.hide_study(study)
    assert hidden.abstract[1][1] == f"Outcomes were similar for {MARKER} versus {MARKER}."


def test_the_title_in_a_source_line_is_masked_and_its_label_licence_and_link_stay() -> None:
    line = ("(2019 · Trial) Dabigatran 110 versus 150 in AF. Licence: CC-BY-4.0. "
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC6543210/")
    hidden = doses.hide_passage(Passage(text="Stroke fell.", source_line=line, closeness=1.0)).source_line
    assert hidden == (f"(2019 · Trial) Dabigatran {MARKER} versus {MARKER} in AF. Licence: CC-BY-4.0. "
                      "https://pmc.ncbi.nlm.nih.gov/articles/PMC6543210/")


def test_an_identifier_with_a_figure_stays_in_a_dose_field() -> None:
    text = "In type 2 diabetes, SGLT2 inhibitors and GLP-1 agonists with omega-3 lowered HbA1c (PMC9016250) by 1.2 mg."
    # "type 2" is kept since the third-run ruling (point 5).
    assert doses.hide(text) == (f"In type 2 diabetes, SGLT2 inhibitors and GLP-1 agonists with omega-3 lowered "
                                f"HbA1c (PMC9016250) by {MARKER}.")


#: Sixth review round: dose shorthand joined to letters is an amount, not an identifier.
SHORTHAND = [
    ("Patients received atorvastatin 80 mg (A80) or 10 mg (A10); A80 reduced events.", None),
    ("Aspirin-81 versus aspirin-325 after stroke.", f"Aspirin-{MARKER} versus aspirin-{MARKER} after stroke."),
    ("ASA81 was given.", f"ASA{MARKER} was given."),
]


@pytest.mark.parametrize(("text", "hidden"), SHORTHAND)
def test_dose_shorthand_joined_to_letters_is_hidden(text, hidden) -> None:
    import re

    shown = doses.hide(text)
    assert shown == hidden if hidden else re.search(r"\d", shown) is None, shown
    assert amounts(text) and amounts(shown) == []


#: Review round 7 (executed): amounts with no unit after a name the rules' lexicon lacks, paired or glued shorthand,
#: weekly dosing, compatibility and full-width units, a spelled-out fraction of a unit, and "per day" written "day-1".
ROUND_7 = [
    ("Perampanel 8 was superior to 4 in seizure control.", None),
    ("Eslicarbazepine 800 or 1200 was compared.", None),
    ("Lovenox 40 was given to every patient.", None),
    ("Aimovig 70 versus 140 for migraine.", None),
    ("LMWH 40 versus UFH 5000 for prophylaxis.", None),
    ("Imitrex 100 and Lamictal 200 were continued.", None),
    ("Patients on A40 versus A80 had similar LDL.", None),
    ("A80/R20 vs A10/R5 in the trial.", None),
    ("A80R20 daily was compared with placebo.", None),
    ("Asp 81 and Clop 75 after the stroke.", None),
    ("The GLP-1 RA was given at 1.0 weekly.", f"The GLP-1 RA was given at {MARKER} weekly."),
    ("Patients took 90 ㎎.", f"Patients took {MARKER}."),
    ("Patients took 90 ｍｇ.", f"Patients took {MARKER}."),
    ("Patients took 90 milli-grams.", f"Patients took {MARKER}."),
    ("Patients took nine tenths of a milligram.", f"Patients took {MARKER}."),
    ("Patients took a quarter of a milligram.", f"Patients took a {MARKER}."),
    ("The dose is 20 day-1.", f"The dose is {MARKER} day-{MARKER}."),
]


@pytest.mark.parametrize(("text", "hidden"), ROUND_7)
def test_round_seven_doses_are_hidden(text, hidden) -> None:
    import re

    shown = doses.hide(text)
    assert shown == hidden if hidden else re.search(r"\d", shown.replace("GLP-1", "")) is None, shown
    assert amounts(text) and amounts(shown) == []


def test_a_p_value_without_its_zero_and_a_heart_rate_in_bpm_are_not_doses() -> None:
    text = "One FO capsule raised EDV (20.4% vs 9.9%; P = .036); HR fell by 2 +/- 9.4 bpm [P = .05]."
    shown = doses.hide(text)
    assert "P = .036" in shown and "9.4 bpm [P = .05]" in shown
    assert amounts(shown) == []


def test_a_one_figure_identifier_stays_and_a_paired_code_without_a_dose_is_not_a_dose_field() -> None:
    assert doses.hide("HbA1c and T2DM with SGLT2 inhibitors at 52 weeks.") == (
        "HbA1c and T2DM with SGLT2 inhibitors at 52 weeks.")
    assert doses.hide("SUSTAIN 6 and PIONEER 6 enrolled 3297 people.") == (
        "SUSTAIN 6 and PIONEER 6 enrolled 3297 people.")


def test_a_stroke_scale_score_after_its_name_stays_in_a_dose_field() -> None:
    text = "Alteplase 0.9 mg/kg raised the share with mRS 0-2 at 90 days and an NIHSS of 4 or less."
    assert doses.hide(text) == (f"Alteplase {MARKER} raised the share with mRS 0-2 at 90 days and an NIHSS of 4 or "
                                "less.")


def test_half_of_a_tablet_and_one_tab_are_hidden() -> None:
    assert doses.hide("Take half of a tablet of aspirin.") == f"Take {MARKER} of a tablet of aspirin."
    assert doses.hide("Take one tab of aspirin.") == f"Take {MARKER} tab of aspirin."


def test_a_source_line_without_a_title_keeps_its_pmc_id() -> None:
    line = "(2021 · review) PMC9016250. Licence: CC-BY-NC-4.0. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9016250/"
    assert doses.hide_passage(Passage(text="Aspirin 75 mg daily.", source_line=line, closeness=1.0)).source_line == line


def test_a_number_word_in_a_dose_field_is_hidden() -> None:
    hidden = doses.hide("The dose was increased from 50 mg to two hundred.")
    assert "two hundred" not in hidden and "50" not in hidden


def test_an_effect_size_with_its_interval_stays_however_it_is_punctuated() -> None:
    text = "Aspirin 75 mg lowered stroke (HR, 0.74; 95% CI, 0.65 to 0.85; P = 0.002; n, 400)."
    assert doses.hide(text) == ("Aspirin [dose hidden on this demo] lowered stroke (HR, 0.74; 95% CI, 0.65 to 0.85; "
                                "P = 0.002; n, 400).")


def test_a_source_line_keeps_its_year_and_link() -> None:
    line = "(2019 · Trial) Apixaban 5 mg in AF. CC BY 4.0. https://pmc.ncbi.nlm.nih.gov/articles/PMC6543210/"
    hidden = doses.hide_passage(Passage(text="x", source_line=line, closeness=1.0)).source_line
    assert hidden == f"(2019 · Trial) Apixaban {MARKER} in AF. CC BY 4.0. https://pmc.ncbi.nlm.nih.gov/articles/PMC6543210/"


def test_an_effect_size_a_p_value_a_count_a_time_and_a_percentage_stay() -> None:
    assert doses.hide(KEPT[0]) == KEPT[1]
    assert amounts(KEPT[1]) == []


def test_a_sentence_without_a_dose_keeps_its_figures() -> None:
    text = "Stroke fell from 4.2 to 3.1 per 100 patient-years (HR 0.74, 95% CI 0.61–0.90) over 2.5 years."
    assert doses.hide(text) == text


def test_a_section_label_is_masked_too() -> None:
    study = replace(DOSED, conclusions=(("PART 2 (10 MG)", "Fewer bleeds."),))
    assert doses.hide_study(study).conclusions[0][0] == f"PART {MARKER})"


@pytest.mark.parametrize(("text", "hidden"), JOINED)
def test_an_amount_after_a_letter_or_a_comma_is_hidden(text, hidden) -> None:
    assert doses.hide(text) == hidden


#: Each text for a size: it is measured at 1 and at 2, so a run that grows with the square of the length shows.
LONG = {"list": lambda k: ",".join(map(str, range(2000 * k))), "citations": lambda k: "[" + ",".join(map(str, range(1, 2000 * k))) + "]",
        "spaces": lambda k: "1" + " " * 10000 * k + "x", "commas": lambda k: "5," * 2500 * k, "ranges": lambda k: "1 to " * 1500 * k,
        "three-figure groups": lambda k: "100 " * 25000 * k, "groups then a unit": lambda k: "100 " * 25000 * k + "mg",
        "units": lambda k: "mg " * 15000 * k, "amounts": lambda k: "1 mg " * 10000 * k,
        "a long chunk": lambda k: "Patients took 1 mg. " * 10000 * k,
        # fourth-run ruling 6: many kept spans (citations) in a dose field were read once per figure (quadratic)
        "kept spans": lambda k: "Aspirin was used. " + "See [1] and " * 8000 * k}


def _seconds(run, text: str) -> float:
    """The best of three runs in processor time, which other programs do not lengthen."""
    import time

    best = float("inf")
    for _ in range(3):
        start = time.process_time()
        run(text)
        best = min(best, time.process_time() - start)
    return best


def _grows_evenly(run, build) -> bool:
    """Whether a text twice as long takes well below four times as long, and under ten seconds. Windows counts processor
    time in steps of 1/64 s, so three steps are allowed on top."""
    once, twice = _seconds(run, build(1)), _seconds(run, build(2))
    return twice < 3 * once + 3 / 64 and twice < 10


@pytest.mark.parametrize("name", list(LONG))
def test_hiding_is_fast_on_long_lists_and_spaces(name) -> None:
    if not _grows_evenly(doses.hide, LONG[name]):  # a second look before it is called slow
        assert _grows_evenly(doses.hide, LONG[name])


def test_the_speed_check_fails_for_a_quadratic_pattern() -> None:
    import re

    assert not _grows_evenly(re.compile(r"\s+Z").search, LONG["spaces"])


@pytest.mark.parametrize("text", NOT_DOSES)
def test_a_number_that_is_not_a_dose_stays(text) -> None:
    assert doses.hide(f"The trial reported {text}.") == f"The trial reported {text}."


def test_the_marker_and_the_note_are_the_owners_words() -> None:
    assert doses.MARKER == MARKER and doses.NOTE == NOTE


def test_every_amount_in_a_sentence_is_hidden_and_the_rest_is_kept() -> None:
    text = "Aspirin 75 mg plus clopidogrel 300 mg loading, then 75 mg daily, for 21 days in 4,881 patients."
    assert doses.hide(text) == (f"Aspirin {MARKER} plus clopidogrel {MARKER} loading, then {MARKER} daily, for 21 days "
                                "in 4,881 patients.")


def test_a_shown_text_restores_to_its_source_only_through_dose_markers() -> None:
    source = "Apixaban 5 mg twice daily lowered stroke risk by 21%."
    assert doses.restores(doses.hide(source), source)
    assert not doses.restores(doses.hide(source).replace("21%", "31%"), source)
    assert not doses.restores(doses.hide(source).upper().replace(MARKER.upper(), MARKER), source)
    assert not doses.restores(f"Apixaban {MARKER} lowered stroke risk by 21%.", "Apixaban twice daily lowered "
                              "stroke risk by 21%.")


# --- in the result ---------------------------------------------------------------------------------------------------

DOSED = pubmed.Study(
    pmid="1", title="Aspirin 75 mg versus 300 mg after minor stroke", journal="Stroke", year="2020",
    shown_types=("Randomized Controlled Trial",),
    conclusions=(("CONCLUSIONS", "Aspirin 75 mg was as effective as 300 mg, with fewer bleeds (0.5 mg/kg loading)."),),
    abstract=(("METHODS", "Patients took 75 mg or 300 mg daily."), ("RESULTS", "Stroke fell by 2.5 percentage points.")),
)
UNLABELLED = replace(DOSED, pmid="2", conclusions=(), abstract=(("", "We gave 5,000 IU of vitamin D and 1 g of fish oil."),))
PASSAGE_TEXT = "Rivaroxaban 20 mg once daily (15 mg if creatinine clearance was 30 to 49 mL/min) reduced stroke."


def _chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(text=text, score=1.0, scorer="passthrough",
                           metadata={"source": "PMC1", "chunk_id": "c1", "title": "Apixaban 5 mg in AF", "year": "2019"})


@pytest.fixture
def dosed(monkeypatch):
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: [DOSED, UNLABELLED])
    monkeypatch.setattr(library, "_retrieve", lambda q: [_chunk(PASSAGE_TEXT)])
    monkeypatch.setattr(library, "_embed", lambda texts: [[1.0, 0.0] for _ in texts])
    # Names no medicine, so nothing is filtered out by the medicines named (third-run ruling): this tests masking.
    return respond.answer("What prevents a recurrent stroke?")


def test_the_result_shows_no_dose_amount(dosed) -> None:
    assert amounts(PASSAGE_TEXT) and amounts(DOSED.conclusions[0][1])
    assert amounts(dosed["response"]) == []
    assert dosed["response"].count(display.escape(MARKER)) >= 8


def test_the_records_the_app_shows_carry_no_dose_amount(dosed) -> None:
    search = dosed["metadata"]["evidence_search"]
    assert search["doses_hidden"] is True
    for record in search["studies"]:
        for text in [record["title"], *(c["text"] for c in record["conclusions"]), *(a["text"] for a in record["abstract"])]:
            assert amounts(text) == [], text
    for passage in search["passages"]:
        assert amounts(passage["text"]) == [] and amounts(passage["source_line"]) == []


def test_each_shown_text_is_verbatim_except_dose_markers(dosed) -> None:
    search = dosed["metadata"]["evidence_search"]
    for record, study in zip(search["studies"], (DOSED, UNLABELLED)):
        assert doses.restores(record["title"], study.title)
        for shown, (_, source) in zip(record["conclusions"], study.conclusions):
            assert doses.restores(shown["text"], source)
        for shown, (_, source) in zip(record["abstract"], study.abstract if not study.conclusions else ()):
            assert doses.restores(shown["text"], source)
    assert doses.restores(search["passages"][0]["text"], PASSAGE_TEXT)


def test_the_note_is_one_line_after_the_opening_and_the_layout_is_compose(dosed) -> None:
    search = dosed["metadata"]["evidence_search"]
    text = dosed["response"]
    assert text.startswith(f"{display.OPENING}\n\n{display.TREATMENT}\n\n{NOTE}\n\n") and text.count(NOTE) == 1
    studies = [doses.hide_study(s) for s in (DOSED, UNLABELLED)]
    passages = [Passage(**p) for p in search["passages"]]
    assert text == display.compose(studies, search["pubmed"], passages, search["library"], doses_hidden=True,
                                   treatment_first=True, linked=True)


def test_compose_without_the_flag_is_unchanged_for_earlier_runs() -> None:
    assert NOTE not in display.compose([DOSED], display.SHOWN, [], display.EMPTY)


def test_the_note_is_not_shown_when_nothing_is_shown(monkeypatch) -> None:
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: [])
    monkeypatch.setattr(library, "_retrieve", lambda q: [])
    text = respond.answer("Does aspirin prevent recurrent stroke?")["response"]
    assert display.NO_MATCH in text and NOTE not in text


def test_a_rule_answered_question_is_unchanged() -> None:
    from mao.public_search import rules

    question = "How much aspirin should I take after my stroke?"
    result = respond.answer(question)
    expected = rules.PERSONAL_REFUSAL if rules.personal_medicine(question) else rules.DOSING_REFUSAL  # (review LOW-10)
    assert result["response"] == expected and NOTE not in result["response"]


def test_the_fixed_safety_messages_are_not_read_as_doses() -> None:
    """Third run, P12: the stroke message's phone numbers sit in a line that names aspirin; they are not a dose."""
    from mao.safety import emergency
    from mao.safety.public_notice import EMERGENCY_NOTICE

    for message in (emergency.STROKE_MESSAGE, emergency.SELF_HARM_MESSAGE, emergency.SELF_HARM_ACTED_MESSAGE,
                    emergency.OTHER_MESSAGE, EMERGENCY_NOTICE):
        assert amounts(message) == [], message
    assert amounts(emergency.STROKE_MESSAGE + " Take 81 mg aspirin.")


def test_a_link_on_the_line_above_a_marker_is_not_part_of_an_amount() -> None:
    """Third run, K03: a source line's link ends in figures, and the passage below it opens with a marker."""
    line = "(2022 · review) PMC9109727. Licence: CC-BY-NC-3.0. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9109727/"
    assert amounts(f"{line}\n\n> {MARKER} The trial used it.") == []
    assert amounts(f"Aspirin 81 {MARKER} daily.")


def test_a_p_value_in_scientific_notation_is_not_part_of_an_amount() -> None:
    """Third run, K04: "P = 4.94 × 10-8" in a colchicine abstract keeps its mantissa as a P value."""
    shown = doses.hide("Colchicine 0.5 mg daily; association at rs123 (P\u2009=\u20094.94\u2009×\u200910-8).")
    assert "P\u2009=\u20094.94\u2009×\u2009" in shown
    assert amounts(shown) == []
