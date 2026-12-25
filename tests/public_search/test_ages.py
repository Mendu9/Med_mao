"""Safety fix 2, item 4: a study whose age range leaves out the group asked about is not shown. Invented texts, but for
the public record of PMID 38134254, whose sentence is quoted."""
from __future__ import annotations

import dataclasses
import time

import pytest

from mao.public_search import ages, populations, pubmed, respond

WALKING = "Participants were 21 to 85 years old, walking without physical assistance following a single stroke of ≥6 months duration"


def _study(methods="", title="Walking after stroke.", conclusion="Steps per day increased.", results="", background="") -> pubmed.Study:
    parts = (("BACKGROUND", background), ("METHODS", methods), ("RESULTS", results), ("CONCLUSIONS", conclusion))
    return pubmed.Study("1", title, "Stroke", "2024", (), (("CONCLUSIONS", conclusion),), tuple(p for p in parts if p[1]))


def _shown(question: str, study: pubmed.Study) -> bool:
    return ages.admits(ages.asked(question, populations.asked(question)), study)


@pytest.mark.parametrize("text, expected", [
    (WALKING, [(21, 85)]), ("Adults aged ≥18 years were enrolled", [(18, 200)]), ("patients aged 40-75 years", [(40, 75)]),
    ("children (aged 6–12 years)", [(6, 12)]), ("men and women 65 years of age or older", [(65, 200)]),
    ("participants older than 60 years", [(60, 200)]), ("aged between 50 and 80", [(50, 80)]), ("aged 18 years and over", [(18, 200)]),
    ("patients <18 years of age", [(0, 18)]), ("infants aged 1 to 23 months", [(1 / 12, 23 / 12)]), ("under 5 years old", [(0, 5)]),
    ("adults 18 years or older", [(18, 200)]), ("aged 80+ years", [(80, 200)]), ("5- to 17-year-old patients", [(5, 17)]),
    # not ages of the people taken in
    ("were followed for 5 to 10 years", []), ("a duration of ≥6 months", []), ("mean age 62 to 67 years", []),
    ("aged 65±10 years", []), ("120 to 140 mm Hg", []), ("over 12 years of follow-up", []), ("at least 2 years after stroke", []),
    ("in the past 5 to 10 years", []), ("patients aged 18 to 80 years; those older than 75 years were excluded", [(18, 80)]),
])
def test_the_range_is_read(text, expected) -> None:
    assert ages.ranges(text) == [pytest.approx(r) for r in expected]


def test_the_known_case() -> None:
    assert not _shown("Does walking help children after a stroke?", _study(WALKING))
    assert _shown("Does walking help after a stroke?", _study(WALKING))
    assert _shown("Does walking help older people after a stroke?", _study(WALKING))


@pytest.mark.parametrize("question, methods, shown", [
    ("Does walking help children after a stroke?", "Patients were randomised.", False),  # no age given: not for children
    ("Does walking help children after a stroke?", "Patients aged 5 to 17 years were randomised.", True),
    ("Does walking help children after a stroke?", "Children were randomised.", True),
    ("Does walking help children after a stroke?", "Patients aged 12 years or older were randomised.", True),
    ("Does walking help teenagers after a stroke?", "Patients aged ≥18 years were randomised.", False),
    ("Does walking help teenagers after a stroke?", "Patients aged 12 to 65 years were randomised.", True),
    ("Does walking help a 10-year-old after a stroke?", "Patients aged ≥18 years were randomised.", False),
    ("Does walking help children after a stroke?", "Adults with stroke were randomised.", False),
    ("Does walking help older people after a stroke?", "Patients aged 18 to 60 years were randomised.", False),
    ("Does walking help older people after a stroke?", "Patients aged ≥18 years were randomised.", True),
    ("Does walking help older people after a stroke?", "Patients were randomised.", True),
    ("Does walking help people over 80 after a stroke?", "Patients aged 40 to 75 years were randomised.", False),
    ("Does walking help middle-aged people after a stroke?", "Patients aged 70 years or older were randomised.", False),
    ("Does walking help adults after a stroke?", "Patients aged 5 to 17 years were randomised.", False),
    ("Does walking help young adults after a stroke?", "Patients aged 18 to 49 years were randomised.", True),
    ("Does walking help women after a stroke?", "Patients aged 40 to 75 years were randomised.", True),
])
def test_the_group_asked(question, methods, shown) -> None:
    assert _shown(question, _study(methods)) is shown


def test_a_group_named_in_the_conclusion_is_kept() -> None:
    study = _study("Patients aged ≥18 years were randomised.", conclusion="It also helped children.")
    assert _shown("Does walking help children after a stroke?", study)


def test_a_group_named_only_in_the_background_does_not_outweigh_the_range() -> None:
    study = _study("Patients aged ≥18 years were randomised.", background="Stroke affects children and adults.")
    assert not _shown("Does walking help children after a stroke?", study)


def test_ages_of_a_result_are_not_the_range() -> None:
    study = _study("Patients were randomised.", results="The effect was larger in those aged 75 years or older.")
    assert _shown("Does walking help middle-aged people after a stroke?", study)


def test_the_answer_leaves_the_study_out(monkeypatch: pytest.MonkeyPatch) -> None:
    study = dataclasses.replace(_study(WALKING), pmid="38134254")
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: [study])
    monkeypatch.setattr(respond.library, "passages", lambda q: [])
    monkeypatch.setattr(respond.rerank, "chosen", lambda q, studies, *_: studies)
    assert "38134254" not in str(respond.answer("Does walking help children after a stroke?"))
    assert "38134254" in str(respond.answer("Does walking help after a stroke?"))


def test_a_passage_is_judged_the_same_way() -> None:
    asked = ages.asked("Does walking help children after a stroke?", populations.asked("Does walking help children after a stroke?"))
    assert not ages.admits_text(asked, "Walking helps after a stroke.")
    assert ages.admits_text(asked, "Walking helps children after a stroke.")
    assert not ages.admits_text(asked, "In patients aged 40 to 80 years, walking helps after a stroke.")


def test_a_long_abstract_is_read_quickly() -> None:
    start = time.perf_counter()
    for text in ("aged 1 " * 3000, "10 to 20 years " * 1500, "age between " * 2000, "9" * 20000):
        ages.ranges(text)
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize("question", [
    "Do relapses of multiple sclerosis rise after having a baby?", "Does valproate in pregnancy harm the child's learning?",
    "Do children whose mothers took lamotrigine learn normally?", "Is levetiracetam safe for the baby while breastfeeding?",
])
def test_a_child_named_beside_its_mother_asks_for_no_age(question) -> None:
    assert ages.asked(question, populations.asked(question)) == ()
