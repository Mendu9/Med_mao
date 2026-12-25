"""The population gate and who paid for the study.

A journal's closing note ("Funded by the National Institute of Neurological Disorders and Stroke") names a condition
in the funder's own name. It says nothing about who was studied, so it cannot meet what a question asks for.
"""

from __future__ import annotations

import pytest

from mao.public_search import populations

STROKE = "Is tai chi good for balance after a stroke?"
NINDS = "the National Institute of Neurological Disorders and Stroke"
OTHER = "Tai chi reduced falls in patients with mild-to-moderate Parkinson's disease."


def _admits(question: str, title: str, text: str, *, whole_abstract: bool = False) -> bool:
    return populations.admits(populations.asked(question), title, [] if whole_abstract else [text],
                              [text] if whole_abstract else [])


@pytest.mark.parametrize("note", [
    f"(Funded by {NINDS}; ClinicalTrials.gov number, NCT00000000.).",
    f"(Funded in part by {NINDS} (grant R01) and others.)",
    f"(ClinicalTrials.gov number, NCT00000000; funded by {NINDS}.)",
    f"(Supported by grants from {NINDS}.)",
    "(Funded by the Stroke Foundation and others; EXAMPLE ClinicalTrials.gov number, NCT00000000.)",
    f"(Funded by {NINDS}",  # cut short
    f"Funded by {NINDS}.",
    f"Supported by {NINDS}.",
    f"This trial was funded by {NINDS}.",
])
@pytest.mark.parametrize("whole_abstract", [False, True])
def test_a_condition_named_only_by_the_funder_does_not_admit_a_study(note, whole_abstract):
    title = "Tai chi and postural stability in patients with Parkinson's disease."
    assert not _admits(STROKE, title, f"{OTHER} {note}", whole_abstract=whole_abstract)


def test_the_rule_is_the_same_for_another_condition_and_for_a_library_passage():
    note = "(Funded by the American Epilepsy Society.)"
    assert not _admits("Is valproate effective in epilepsy?", "Valproate for the prevention of migraine.",
                       f"Valproate reduced attacks. {note}")
    assert not populations.admits_text(populations.asked(STROKE), f"{OTHER} (Funded by {NINDS}.)")


@pytest.mark.parametrize("title, text", [
    # the people studied are named outside the note: the note changes nothing
    ("Tai chi after stroke.", f"Tai chi reduced falls. (Funded by {NINDS}.)"),
    ("Tai chi and falls.", f"Tai chi reduced falls in stroke survivors. (Funded by {NINDS}.)"),
    ("Tai chi and falls.", f"Funded by {NINDS}. Tai chi reduced falls in stroke survivors."),
    # "supported by" what is not a funder is the study's own finding
    ("Tai chi and falls.", "Tai chi may help balance (supported by three trials in stroke survivors)."),
    ("Tai chi and falls.", "Tai chi is supported by trials in stroke survivors."),
])
def test_a_study_naming_the_condition_itself_is_still_admitted(title, text):
    assert _admits(STROKE, title, text)


def test_leaving_the_note_out_never_admits_a_study_the_whole_text_does_not():
    question = "Is apixaban better than warfarin in atrial fibrillation?"
    title, text = "Apixaban versus warfarin in atrial fibrillation.", "Apixaban was superior."
    note = "(Funded by the Venous Thromboembolism Foundation.)"
    assert _admits(question, title, text)
    assert not _admits(question, title, f"{text} {note}")
