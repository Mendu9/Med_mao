"""Search 1.2: everyday words are searched as medical ones and the page says so; design papers are dropped; a study of the
outcome asked comes first; a thin search takes one wider step that never drops a medicine or a protected group."""
from __future__ import annotations

import json

import pytest

from mao.public_search import area, concepts, display, medicines, outcomes, pubmed, rerank, respond
from mao.public_search.pubmed import Study


def _study(pmid: str, title: str, conclusion: str = "It helped.") -> Study:
    return Study(pmid=pmid, title=title, journal="J", year="2020", shown_types=(), conclusions=(("CONCLUSIONS", conclusion),),
                 abstract=(("CONCLUSIONS", conclusion),))


class TestTheWordList:
    def test_its_sources_are_recorded_with_terms_and_hash(self) -> None:
        listed = json.loads(area.VOCABULARY_PATH.read_text(encoding="utf-8"))
        for source in listed["sources"]:
            assert source["terms"] and (source["name"].startswith("scripts/") or len(source["sha256"]) == 64)
        assert "MedlinePlus.gov" in listed["credit"]

    @pytest.mark.parametrize("said,medical", (
        ("Does having the clot pulled out after a stroke help?", "mechanical thrombectomy"),
        ("Do clot busting drugs work after a stroke?", "thrombolysis"),
        ("Is broken heart syndrome dangerous?", "takotsubo cardiomyopathy"),
    ))
    def test_an_everyday_phrase_is_read_as_the_medical_one(self, said, medical) -> None:
        assert medical in area.medical(said)

    def test_a_phrase_with_two_meanings_needs_a_second_sign(self) -> None:
        assert area.medical("How do I get the clot pulled out of my drain?") == "How do I get the clot pulled out of my drain?"

    def test_no_reading_adds_a_medicine_to_a_question_that_names_one(self) -> None:
        for entry in json.loads(area.VOCABULARY_PATH.read_text(encoding="utf-8"))["everyday"]:
            question = f"Does ramipril help? {entry['medical']}"
            assert {m.name for m in medicines.named(area.medical(question))} == {m.name for m in medicines.named(question)}

    def test_the_wider_area_is_in_scope(self) -> None:
        for question in ("Does renal denervation work?", "What helps Guillain-Barre syndrome?", "Is mechanical clot removal safe after a stroke?"):
            assert respond.in_scope(question)
        for question in ("Does chemotherapy help breast cancer?", "How do I treat eczema?", "Is knee replacement worth it?"):
            assert not respond.in_scope(question)


def test_the_page_says_which_words_were_searched() -> None:
    _, replaced = area.read("Do clot busting drugs work after a stroke?")
    line = display.medical_line(replaced)
    assert "clot busting drugs" in line.lower() and "thrombolysis" in line
    assert display.medical_line(()) == ""


def test_a_typed_text_is_shown_escaped_in_that_line() -> None:
    assert "![" not in display.medical_line((("![x](http://e)", "thrombolysis"),))


class TestDesignPapers:
    @pytest.mark.parametrize("title", ("Rationale and design of the X trial", "Tai chi for stroke: study protocol for a randomised trial",
                                       "Statistical analysis plan for the Y trial", "Baseline characteristics of patients in Z"))
    def test_a_paper_without_results_is_never_shown(self, title) -> None:
        assert outcomes.without_results(_study("1", title))
        assert respond._admitted([_study("1", title)], (), ()) == []

    @pytest.mark.parametrize("title", ("Tai chi after stroke: a randomised trial", "Effect of a walking protocol violation audit",
                                       "Designing safer streets and stroke risk"))
    def test_a_paper_with_results_stays(self, title) -> None:
        assert not outcomes.without_results(_study("1", title))


class TestTheOrder:
    def test_a_study_of_the_outcome_asked_comes_first(self, monkeypatch) -> None:
        about = _study("1", "Exercise in heart failure", "Peak oxygen uptake rose.")
        asked = _study("2", "Exercise in heart failure and death", "Mortality was lower.")
        scores = {about.title: 18.0, asked.title: 15.0}
        monkeypatch.setattr(rerank, "_score", lambda q, texts: [next(v for t, v in scores.items() if x.startswith(t + "\n") or x.split(". ")[0] == t or t in x) if asked.title not in x else 15.0 for x in texts])
        asks = outcomes.asked("Does exercise lower deaths in heart failure?")
        assert "death" in asks
        plain = [s.pmid for s in rerank.chosen("q", [about, asked])]
        first = [s.pmid for s in rerank.chosen("q", [about, asked], None, lambda s: outcomes.named(asks, s))]
        assert (plain, first) == (["1", "2"], ["2", "1"])

    def test_no_study_below_the_floor_is_shown_for_its_outcome(self, monkeypatch) -> None:
        monkeypatch.setattr(rerank, "_score", lambda q, texts: [rerank.LOW_FLOOR - 1 for _ in texts])
        assert rerank.chosen("q", [_study("1", "Death")], None, lambda s: 9) == []


class TestTheWiderStep:
    def test_one_part_is_left_out(self) -> None:
        question = "Does tai chi improve balance in older people with parkinson's disease?"
        assert len(concepts.recognised(question)) >= 3
        assert '"Aged"[mh]' not in pubmed.widened_term(question) and "Parkinson" in pubmed.widened_term(question)

    @pytest.mark.parametrize("group,kept", (("children", "child"), ("pregnant women", "pregnan")))
    def test_a_protected_group_and_a_medicine_are_never_left_out(self, group, kept) -> None:
        term = pubmed.widened_term(f"Does topiramate prevent migraine better than exercise in {group}?") or ""
        assert not term or (kept in term.lower() and "topiramate" in term.lower())

    def test_two_parts_are_not_widened(self) -> None:
        assert pubmed.widened_term("Does exercise help after a stroke?") is None


def test_a_study_of_a_kind_of_what_is_asked_meets_it() -> None:
    from mao.public_search import populations

    seizures = populations.asked("How many people are seizure free after an operation?")
    assert populations.admits(seizures, "A randomized trial of surgery for temporal lobe epilepsy.", ["Surgery is superior."], [])
    hole = populations.asked("Does closing a hole in the heart (PFO) prevent a stroke?")
    assert populations.admits(hole, "Patent Foramen Ovale Closure or Antiplatelets after Stroke.", ["Closure lowered the rate of recurrence."], [])
    assert not populations.admits(populations.asked("Does surgery help epilepsy?"), "Febrile seizures in a trial.", ["Seizures were fewer."], [])


def test_the_words_long_term_side_effects_are_not_searched_one_by_one() -> None:
    from mao.public_search import pubmed

    assert pubmed._other_words("long term side effects on lungs and thyroid") == ["lungs", "thyroid"]
    assert pubmed._other_words("side effects long term on lungs") == ["lungs"]
    assert pubmed._other_words("long term use and lungs") == ["long", "term", "lungs"]


@pytest.mark.parametrize("question, words", [
    ("having a stroke clot pulled out", "mechanical thrombectomy"), ("blocked leg arteries", "peripheral artery disease"),
    ("blocked arteries in the legs", "peripheral artery disease"), ("seizures after temporal lobe surgery", "temporal lobe epilepsy surgery"),
])
def test_a_phrase_that_holds_its_own_sign_is_read(question: str, words: str) -> None:
    from mao.public_search import area

    assert words in area.medical(question)


def _study_on(title: str, conclusion: str, abstract: str = ""):
    from mao.public_search.pubmed import Study
    import dataclasses

    fields = {f.name: () for f in dataclasses.fields(Study)}
    fields.update(pmid="1", title=title, journal="", year="", conclusions=(("CONCLUSIONS", conclusion),), abstract=(("METHODS", abstract), ("CONCLUSIONS", conclusion)))
    return Study(**{k: v for k, v in fields.items() if k in {f.name for f in dataclasses.fields(Study)}})


@pytest.mark.parametrize("question, title, conclusion, abstract, shown", [
    ("Does donepezil still help in severe Alzheimer's?", "Donepezil in 565 patients with Alzheimer's disease", "Donepezil is not cost effective.", "565 patients with mild to moderate Alzheimer's disease were given donepezil.", False),
    ("Does donepezil still help in severe Alzheimer's?", "Donepezil in 200 patients with Alzheimer's disease", "Donepezil helps.", "200 patients with severe Alzheimer's disease.", True),
    ("Does donepezil still help in severe Alzheimer's?", "Donepezil in Alzheimer's disease", "Donepezil helps.", "200 patients.", True),
    ("oxygen for cluster headache attacks", "Oxygen for acute migraine", "Oxygen helped in migraine.", "", False),
    ("oxygen for cluster headache attacks", "Oxygen for acute migraine", "Oxygen helped; it is known to help in cluster headache.", "", False),
    ("bempedoic acid for people who cannot tolerate statins", "Bempedoic acid added to maximally tolerated statins", "Bempedoic acid lowered cholesterol.", "", False),
    ("bempedoic acid for people who cannot tolerate statins", "Bempedoic acid in statin-intolerant patients", "Bempedoic acid lowered cholesterol.", "", True),
    ("oxygen for cluster headache attacks", "Oxygen for cluster headache", "Oxygen helped.", "", True),
    ("stem cells for relapsing ms", "Stem cells for progressive multiple sclerosis", "Safe in progressive multiple sclerosis.", "", False),
    ("stem cells for relapsing ms", "Stem cells in multiple sclerosis", "Relapses were fewer in multiple sclerosis.", "", True),
    ("diabetes drugs like dapagliflozin in heart failure patients who don't have diabetes", "Dapagliflozin and heart failure in type 2 diabetes mellitus", "Dapagliflozin helped in heart failure with diabetes.", "", False),
    ("diabetes drugs like dapagliflozin in heart failure patients who don't have diabetes", "Dapagliflozin in patients with heart failure", "Dapagliflozin helped in heart failure.", "", True),
    ("diabetes drugs like dapagliflozin in heart failure patients who don't have diabetes", "Dapagliflozin in patients with heart failure with and without diabetes", "Dapagliflozin helped regardless of the presence of diabetes.", "", True),
    ("botox for tension headaches", "Botulinum toxin for chronic daily headache", "It helped in headache.", "", True),
])
def test_a_study_of_another_kind_of_patient_is_left_out(question, title, conclusion, abstract, shown) -> None:
    from mao.public_search import area, medicines, populations, respond

    asked = populations.asked(area.written_out(question))
    assert bool(respond._admitted([_study_on(title, conclusion, abstract)], medicines.named(question), asked)) is shown
