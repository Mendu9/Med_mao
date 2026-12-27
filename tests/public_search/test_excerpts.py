"""S9 (2026-12-26): what the public page shows of a study before anything is opened. Every text is the record's own."""
from __future__ import annotations

import pytest

from mao.public_search import excerpts
from mao.public_search.pubmed import Study

def study(conclusion: str = "", *abstract: tuple[str, str]) -> Study:
    return Study("1", "T", "J", "2020", (), (("CONCLUSIONS", conclusion),) if conclusion else (), abstract)


def test_a_conclusion_is_always_shown_whole() -> None:
    """A harm late in a long conclusion, with no turning word at its start, was cut (safety reading, 2026-12-26)."""
    text = "Tenecteplase improved outcome after stroke. " + "The effect was consistent across ages. " * 20 + "Major bleeding, however, was doubled."
    assert excerpts.fitting(study(text)) == {"text": text, "concluded": True}


def test_without_a_labelled_conclusion_the_end_of_the_abstract_says_so() -> None:
    fits = excerpts.fitting(study("", ("", "We ran a trial. It had 40 patients. Pain fell. Sleep did not change.")))
    assert fits == {"text": "Pain fell. Sleep did not change.", "concluded": False}
    inline = excerpts.fitting(study("", ("", "We ran a trial. CONCLUSION: Pain fell and sleep did not change.")))
    assert inline["text"] == "Pain fell and sleep did not change."
    dashed = excerpts.fitting(study("", ("", "We ran a trial Conclusions- Pain fell and sleep did not change.")))
    assert dashed == {"text": "Pain fell and sleep did not change.", "concluded": True}


def test_a_section_named_interpretation_is_the_conclusion() -> None:
    s = study("", ("FINDINGS", "Pain fell by half."), ("INTERPRETATION", "Drug A works. Harms were not measured. Use it with care."),
              ("FUNDING", "None."))
    assert excerpts.fitting(s) == {"text": s.abstract[1][1], "concluded": True}


def test_a_record_with_no_abstract_has_nothing_to_show() -> None:
    assert excerpts.of(study()) == {"fits": None, "who": None, "limit": None, "limit_in_text": False}


@pytest.mark.parametrize("sentence", ["We enrolled 980 patients (mean age, 45.9 years) at 69 sites.",
                                      "Fifteen studies with 546 participants were included.",
                                      "1600 patients were randomly assigned to tenecteplase or alteplase."])
def test_who_was_studied(sentence) -> None:
    assert excerpts.who(study("C.", ("METHODS", f"This was a trial. {sentence} Pain was measured."))) == sentence


@pytest.mark.parametrize("sentence", [
    "Two authors independently reviewed eligible studies.", "To compare two drugs in 30 enrolled patients.",
    "Three researchers analysed the included trials.", "We aimed to study 40 randomised adults.",
    "Tendon rupture occurred in 2 % of patients in both assigned groups.",
    "Among 40 randomised patients, the hazard was lower (HR 0.8)."])
def test_the_authors_an_aim_or_a_result_is_not_who_was_studied(sentence) -> None:
    assert excerpts.who(study("C.", ("METHODS", sentence))) is None


def test_people_are_preferred_to_a_count_of_studies() -> None:
    s = study("C.", ("RESULTS", "Of 900 records, 12 trials were included. They enrolled 4000 adults in all."))
    assert excerpts.who(s) == "They enrolled 4000 adults in all."


def test_a_limit_the_authors_name() -> None:
    limit = "The evidence was of low certainty."
    s = study("Pain fell.", ("RESULTS", f"Pain fell by half. {limit}"))
    assert excerpts.of(s)["limit"] == limit


@pytest.mark.parametrize("sentence", ["Publication bias was assessed with a funnel plot.", "There was no significant heterogeneity."])
def test_a_method_or_its_absence_is_no_limit(sentence) -> None:
    assert excerpts.limit(study("Pain fell.", ("METHODS AND RESULTS", sentence))) is None


def test_a_limit_already_shown_is_not_said_twice() -> None:
    shown = excerpts.of(study("Pain fell. Larger trials are needed."))
    assert shown["limit"] is None and shown["limit_in_text"]


def test_every_excerpt_is_a_stretch_of_the_record() -> None:
    from tests.public_search.test_public_routes import ASPIRIN

    for s in ASPIRIN:
        whole = [t for _, t in (*s.abstract, *s.conclusions)]
        shown = excerpts.of(s)
        for text in (shown["who"], shown["limit"], *(shown["fits"]["text"].split("\n\n") if shown["fits"] else ())):
            assert text is None or any(text in t for t in whole), text


@pytest.mark.parametrize("label", ["BACKGROUND", "IMPORTANCE", "INTRODUCTION", "CONTEXT", "BACKGROUND AND PURPOSE"])
def test_what_was_known_before_is_neither_who_nor_a_limit(label) -> None:
    s = study("Pain fell.", (label, "Previous trials involving 12,000 patients were included. The effect is uncertain."))
    assert excerpts.of(s)["who"] is None and excerpts.of(s)["limit"] is None


def test_a_section_on_patients_and_methods_must_speak_of_people() -> None:
    assert excerpts.who(study("C.", ("PATIENTS AND METHODS", "Data were extracted using a form."))) is None
    assert excerpts.who(study("C.", ("PATIENTS", "Data were extracted. We enrolled 40 adults."))) == "We enrolled 40 adults."


def test_no_risk_of_bias_is_no_limit() -> None:
    s = study("Pain fell.", ("RESULTS", "None of the trials had a high risk of bias."))
    assert excerpts.limit(s) is None


@pytest.mark.parametrize("sentence", [
    "Results were not pooled because of substantial heterogeneity.", "Trials were not blinded and had a high risk of bias.",
    "Publication bias was assessed, and the evidence was of low certainty."])
def test_a_real_limit_beside_a_denial_or_a_method_counts(sentence) -> None:
    assert excerpts.limit(study("Pain fell.", ("RESULTS", sentence))) == sentence


def test_a_denied_limit_in_the_conclusion_is_not_pointed_to() -> None:
    assert not excerpts.of(study("There was no significant heterogeneity. Pain fell."))["limit_in_text"]


def test_earlier_trials_are_not_who_was_studied() -> None:
    s = study("", ("", "Previous trials involving 12,000 patients showed no benefit. We randomised 300 patients. Pain fell. Sleep did not."))
    assert excerpts.who(s) == "We randomised 300 patients."


@pytest.mark.parametrize("label, text", [
    ("LIMITATIONS", "Single-center, open-label design; short follow-up."), ("STUDY LIMITATIONS", "Open-label."),
    ("LIMITATION", "Follow-up was short and most patients were men."), ("RESULTS", "The certainty of the evidence was low."),
    ("RESULTS", "Certainty was very low."), ("RESULTS", "All trials had unclear risk of bias."), ("RESULTS", "The trial was stopped early.")])
def test_a_limit_the_review_of_1_3_found_missing(label, text) -> None:
    assert excerpts.limit(study("Pain fell.", (label, text))) == text


def test_a_low_certainty_in_the_conclusion_is_pointed_to() -> None:
    assert excerpts.of(study("Drug A lowered stroke, but the certainty of the evidence was low."))["limit_in_text"]
