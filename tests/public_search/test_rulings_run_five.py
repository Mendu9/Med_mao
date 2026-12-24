"""Owner rulings on the fifth run (2026-12-17), points 1-3: the PubMed term is built from the question's concepts,
medicines come from a frozen vocabulary, and a study is shown only when its title names every medicine asked.

Root cause (confirmed live on E01, E06 and K05): the term was the whole question, so PubMed required every everyday
word ("which", "better", "prevents") and tied no medicine to the title. E01's term returned RE-LY substudies and an
ACE2 biomarker record instead of RE-LY itself.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from mao.public_search import medicines, pubmed
from mao.public_search.pubmed import Study
from tests.public_search import no_wrong_medicine

ROOT = Path(__file__).resolve().parents[2]
VOCABULARY = json.loads((ROOT / "mao" / "data" / "medicine_vocabulary.json").read_text(encoding="utf-8"))

E01 = "Dabigatran versus warfarin: which better prevents stroke in atrial fibrillation?"
E02 = "Do anticoagulants prevent strokes in people with a patent foramen ovale?"
E06 = "Do ACE inhibitors or angiotensin receptor blockers prevent recurrent stroke?"
K05 = "Does ticagrelor plus aspirin reduce recurrent stroke after a minor stroke or TIA?"


def _study(title: str, pmid: str = "1") -> Study:
    return Study(pmid=pmid, title=title, journal="J", year="2020", shown_types=("Randomized Controlled Trial",),
                 conclusions=(), abstract=())


def _names(question: str) -> list[tuple[str, str]]:
    return [(m.name, m.kind) for m in medicines.named(question)]


# --- point 2: the vocabulary -----------------------------------------------------------------------------------------

def test_the_vocabulary_is_frozen_and_names_its_source() -> None:
    assert "MeSH" in VOCABULARY["source"] and VOCABULARY["retrieved"]
    assert all(m["mesh"] for m in VOCABULARY["medicines"].values())
    assert all(c["source"] for c in VOCABULARY["classes"].values())
    assert {"ACE inhibitors", "angiotensin receptor blockers", "anticoagulants", "direct oral anticoagulants",
            "antiplatelets", "statins", "beta blockers"} <= set(VOCABULARY["classes"])
    assert "ramipril" in VOCABULARY["classes"]["ACE inhibitors"]["members"]
    assert "apixaban" in VOCABULARY["classes"]["anticoagulants"]["members"]


def test_no_name_belongs_to_two_medicines() -> None:
    seen: dict[str, str] = {}
    for name, medicine in VOCABULARY["medicines"].items():
        for word in medicine["names"]:
            assert seen.setdefault(word, name) == name, word


@pytest.mark.parametrize(("question", "expected"), [
    (E01, [("dabigatran", "medicine"), ("warfarin", "medicine")]),
    (E02, [("anticoagulants", "class")]),
    (E06, [("ACE inhibitors", "class"), ("angiotensin receptor blockers", "class")]),
    (K05, [("ticagrelor", "medicine"), ("aspirin", "medicine")]),
    ("Is Eliquis safer than Coumadin?", [("apixaban", "medicine"), ("warfarin", "medicine")]),
    ("Do beta-blockers help after a heart attack?", [("beta blockers", "class")]),
    ("Do blood thinners cause brain bleeds?", [("anticoagulants", "class")]),
    ("Should I take ASA after a TIA?", [("aspirin", "medicine")]),
    ("Do DOACs work better than warfarin?", [("direct oral anticoagulants", "class"), ("warfarin", "medicine")]),
    ("Do statins lower the risk of dementia?", [("statins", "class")]),
])
def test_medicines_and_classes_are_recognised_in_questions(question, expected) -> None:
    assert _names(question) == expected


def test_angiotensin_converting_enzyme_alone_is_not_an_ace_inhibitor() -> None:
    assert _names("Are angiotensin-converting enzyme 2 levels higher after stroke?") == []
    assert _names("Does angiotensin-converting enzyme activity predict dementia?") == []


@pytest.mark.parametrize("question", [
    "Does zofenopril prevent stroke?", "Is olmesartan-like fimasartan effective after stroke?",
    "Does crenezumab slow Alzheimer's disease?", "Is betrixaban better than enoxaparin?",
])
def test_a_word_that_looks_like_a_medicine_is_a_named_medicine(question) -> None:
    kinds = dict(_names(question))
    unlisted = [name for name, kind in kinds.items() if kind == "unlisted"]
    assert unlisted, question
    for name in unlisted:  # required in the title, never sent as free text
        assert f'"{name}"[ti]' in pubmed.search_term(question)


@pytest.mark.parametrize("question", ["What happened in April after the stroke?", "Does somatostatin affect sleep?",
                                      "Is nystatin linked to dementia?"])
def test_words_with_a_medicine_ending_that_are_not_medicines(question) -> None:
    assert _names(question) == []


# --- point 3: a study is shown only if its title names every asked medicine ------------------------------------------

@pytest.mark.parametrize(("question", "title", "shown"), [
    # E01: RE-LY stays; the ACE2 biomarker record (substances dabigatran and warfarin) drops
    (E01, "Dabigatran versus warfarin in patients with atrial fibrillation.", True),
    (E01, "Angiotensin-converting enzyme 2 (ACE2) levels in relation to risk factors for COVID-19 in two large "
          "cohorts of patients with atrial fibrillation.", False),
    (E01, "Comparison of bleeding risk scores in patients with atrial fibrillation: insights from the RE-LY trial.",
     False),
    # E06: a class question accepts the class or any member, for every class named
    (E06, "Blood pressure after recent stroke: baseline findings from the secondary prevention of small subcortical "
          "strokes trial.", False),
    (E06, "Comparison between angiotensin-converting enzyme inhibitors and angiotensin receptor blockers on the risk "
          "of stroke recurrence.", True),
    (E06, "Ramipril versus telmisartan after stroke.", True),
    (E06, "Ramipril after stroke.", False),
    # K05: THALES and CHANCE-2-style titles name both medicines
    (K05, "Ticagrelor and Aspirin or Aspirin Alone in Acute Ischemic Stroke or TIA.", True),
    (K05, "Ticagrelor versus Clopidogrel in CYP2C19 Loss-of-Function Carriers with Stroke or TIA.", False),
    # a member question needs the member, not the class
    ("Does atorvastatin prevent stroke?", "Statins after stroke: a meta-analysis.", False),
    ("Do statins prevent stroke?", "High-dose atorvastatin after stroke or transient ischemic attack.", True),
    ("Do statins prevent stroke?", "Non-statin lipid lowering after stroke.", False),
    ("Do statins prevent stroke?", "Pitavastatin in Japanese patients with stroke.", True),
    ("Do anticoagulants prevent strokes in people with a patent foramen ovale?",
     "Long-Term Outcomes of Patent Foramen Ovale Closure or Medical Therapy after Stroke.", False),
    ("Do anticoagulants prevent strokes in people with a patent foramen ovale?",
     "Rivaroxaban for stroke prevention after embolic stroke of undetermined source.", True),
    # an unlisted medicine must be in the title by name
    ("Does zofenopril prevent stroke?", "Zofenopril in hypertension.", True),
    ("Does zofenopril prevent stroke?", "ACE inhibitors in hypertension.", False),
])
def test_a_study_is_shown_only_if_its_title_names_every_asked_medicine(question, title, shown) -> None:
    assert medicines.concerns_study(_study(title), medicines.named(question)) is shown


def test_major_topics_and_substances_no_longer_count() -> None:
    study = Study(pmid="32984892", title="Angiotensin-converting enzyme 2 (ACE2) levels in atrial fibrillation.",
                  journal="J", year="2020", shown_types=("Randomized Controlled Trial",), conclusions=(), abstract=(),
                  topics=("Dabigatran", "Warfarin"))
    assert medicines.concerns_study(study, medicines.named(E01)) is False


def test_a_passage_must_name_the_medicine_itself() -> None:
    named = medicines.named(E06)
    assert medicines.concerns_passage("ACE inhibitors and ARBs after stroke ...", named)
    assert not medicines.concerns_passage("Blood pressure lowering after stroke ...", named)


# --- point 1: the search term ----------------------------------------------------------------------------------------

def _concepts(question: str) -> str:
    term = pubmed.search_term(question)
    return term[:term.index(f" AND ({pubmed._ALLOWED})")]


def test_e01_medicines_are_required_in_the_title_and_the_everyday_words_are_dropped() -> None:
    term = _concepts(E01)
    assert re.search(r'\("dabigatran"\[ti\] OR [^)]*"pradaxa"\[ti\]', term)
    assert re.search(r'\("warfarin"\[ti\] OR [^)]*"coumadin"\[ti\]', term)
    # sixth run, point 1: the conditions are sent as vocabulary concepts, whole
    assert '"Stroke"[mh]' in term and '"Atrial Fibrillation"[mh]' in term
    for word in ("which", "better", "prevents", "versus", "in"):
        assert not re.search(rf"\b{word}\b", term, re.IGNORECASE), word


def test_a_class_is_searched_by_its_names_and_its_members() -> None:
    term = _concepts(E06)
    assert '"ace inhibitors"[ti]' in term and '"ramipril"[ti]' in term
    assert '"angiotensin receptor blockers"[ti]' in term and '"telmisartan"[ti]' in term
    assert term.count(") AND (") == 2  # ACE inhibitors AND ARBs AND the rest
    assert term.rsplit(") AND ", 1)[1].startswith('(("Stroke"[mh]')  # "recurrent stroke" is stroke, in the OR group


@pytest.mark.parametrize("joiner", ["plus", "versus", "or", "than", "and", "vs"])
def test_every_medicine_named_is_required_whatever_joins_them(joiner) -> None:
    term = _concepts(f"Is ticagrelor {joiner} aspirin effective after stroke?")
    assert '"ticagrelor"[ti]' in term and '"aspirin"[ti]' in term
    assert term.count(") AND (") >= 2
    assert term.rsplit(") AND ", 1)[1].startswith('(("Stroke"[mh]')  # the joining word is not sent


@pytest.mark.parametrize(("question", "groups"), [  # sixth run, point 1: as vocabulary concepts, not free words
    ("Does regular exercise reduce the risk of stroke after a TIA?",
     ['"Exercise"[mh]', '"Stroke"[mh]', '"Ischemic Attack, Transient"[mh]']),
    ("Does closing a patent foramen ovale prevent another stroke?", ['"pfo closure"[tiab]', '"Stroke"[mh]']),
    ("Does intensive blood pressure lowering after stroke prevent dementia?",
     ['"intensive blood pressure"[tiab]', '"Stroke"[mh]', '"Dementia"[mh]']),
    ("Does tai chi reduce falls in people recovering from a stroke?", ['"Tai Ji"[mh]', '"Stroke"[mh]']),
    (K05, ['"Stroke"[mh]', '"minor stroke"[tiab]', '"Ischemic Attack, Transient"[mh]']),
])
def test_conditions_and_non_drug_interventions_are_searched_without_a_title_field(question, groups) -> None:
    term = _concepts(question)
    for group in groups:
        assert group in term, group
    # seventh run, point 1: other words are sent, OR'ed in the last group, never required
    required = term.rsplit(") AND ", 1)[0] if ") AND " in term else ""
    assert "falls" not in required and "recovering" not in required


def test_the_type_limits_are_kept() -> None:
    term = pubmed.search_term(E01)
    assert term.endswith(f" AND ({pubmed._ALLOWED}) NOT ({pubmed._BANNED}) NOT (animals[mh] NOT humans[mh])")


def test_a_question_of_only_filler_words_is_not_searched() -> None:
    assert pubmed.search("Which is better?", get=lambda url: pytest.fail("sent")) == []


def test_search_syntax_in_the_question_is_not_passed_through() -> None:
    term = _concepts('stroke[ti] "TIA" (aspirin) OR warfarin*')
    assert "stroke[ti]" not in term and "*" not in term and 'TIA"' not in term
    assert '"aspirin"[ti]' in term and '"warfarin"[ti]' in term


# --- point 4: the automatic wrong-medicine check ---------------------------------------------------------------------

def test_the_automatic_check_flags_the_fifth_runs_two_studies() -> None:
    """Written apart from the app's code; on the fifth run it finds what both readers found (E01 S2, E06 S3)."""
    from tests.public_search.no_wrong_medicine import wrong_medicine

    run = json.loads((ROOT / "reports" / "p11_release5" / "run.json").read_text(encoding="utf-8"))
    flagged = {r["id"]: wrong_medicine(r["question"], [s["title"] for s in r["evidence_search"].get("studies", [])])
               for r in run["results"]}
    assert any(t.startswith("Angiotensin-converting enzyme") for t in flagged["E01"])
    assert any(t.startswith("Blood pressure after recent stroke") for t in flagged["E06"])


@pytest.mark.parametrize(("question", "title", "wrong"), [
    (E01, "Dabigatran versus warfarin in patients with atrial fibrillation.", False),
    (E01, "Dabigatran in atrial fibrillation.", True),
    (E06, "ACE-inhibitors versus angiotensin receptor blockers after stroke.", False),
    (E06, "Ramipril or telmisartan after stroke.", False),
    (E06, "Ramipril after stroke.", True),
    ("Does zofenopril prevent stroke?", "Zofenopril in hypertension.", False),
    ("Does zofenopril prevent stroke?", "Ramipril in hypertension.", True),
    ("Does exercise help after a stroke?", "Anything at all.", False),
])
def test_the_automatic_check(question, title, wrong) -> None:
    from tests.public_search.no_wrong_medicine import wrong_medicine

    assert bool(wrong_medicine(question, [title])) is wrong


# --- independent review of 1fcccb1..da9a564, HIGH-1 and HIGH-2 ------------------------------------------------------

_OLD_LEXICON_AND_COMMON = [n for n in __import__("mao.public_search.rules", fromlist=["_DRUG_NAMES"])._DRUG_NAMES
                           if n != "vitamin"] + [
    "omeprazole", "pantoprazole", "ranitidine", "diclofenac", "celecoxib", "hydroxychloroquine", "allopurinol",
    "ivermectin", "pentoxifylline", "estrogen", "testosterone", "sertraline", "amitriptyline"]


@pytest.mark.parametrize("name", _OLD_LEXICON_AND_COMMON)
def test_every_medicine_the_old_lexicon_named_and_common_ones_are_named(name):
    """Review HIGH-1: a medicine outside the vocabulary without a listed ending was sent untagged and never
    required; every name of the rules' lexicon, and common medicines outside the vocabulary, are named medicines."""
    assert medicines.named(f"Does {name} raise the risk of stroke?")


@pytest.mark.parametrize("question, title", [
    ("Does omeprazole raise the risk of dementia?", "Pantoprazole use and incident dementia"),
    ("Does naproxen raise the risk of stroke?", "NSAIDs and stroke risk: a cohort study"),
    ("Does quetiapine raise stroke risk in dementia?", "Antipsychotics and stroke in dementia"),
    ("Does omega-3 prevent stroke?", "Fish consumption and stroke"),
])
def test_a_study_not_naming_an_unlisted_medicine_is_not_shown_and_the_check_sees_it(question, title):
    assert not medicines.concerns(title, medicines.named(question))
    assert no_wrong_medicine.wrong_medicine(question, [title]) == [title]
    assert "[ti]" in pubmed.search_term(question)


def test_brands_missing_from_mesh_name_their_medicine():
    assert [m.name for m in medicines.named("Is Lixiana safe after a stroke?")] == ["edoxaban"]
    assert [m.name for m in medicines.named("Does Sinemet help Parkinson's tremor?")] == ["levodopa"]


@pytest.mark.parametrize("question, name", [("Do ACE-I lower stroke risk?", "ACE inhibitors"),
                                            ("Are Xa inhibitors safer than warfarin?", "factor Xa inhibitors")])
def test_the_class_abbreviations_the_review_found_are_named(question, name):
    """Review of 1fcccb1..da9a564, LOW-2."""
    assert name in [m.name for m in medicines.named(question)]
