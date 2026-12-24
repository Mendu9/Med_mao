"""Owner rulings on the eighth run, 2026-12-18, point 2: the population gate.

Every condition or population a question names (a recognised concept) must be named, with its synonyms, in the shown
title or conclusion. A study naming a conflicting subtype is dropped. An unrecognised phrase does not gate. Showing
nothing is acceptable.
"""

from __future__ import annotations

import pytest

from mao.public_search import populations, rerank, respond
from mao.public_search.pubmed import Study


def _admits(question: str, title: str, conclusion: str = "It helped.", abstract: tuple[str, ...] = ()) -> bool:
    return populations.admits(populations.asked(question), title, [conclusion] if conclusion else [], list(abstract))


HFREF = "Which beta-blockers help people with heart failure with reduced ejection fraction live longer?"
CHRONIC = "Does erenumab cut headache days in chronic migraine?"
AF = "Which bleeds less in atrial fibrillation, apixaban or rivaroxaban?"
FLUTTER = "Do anticoagulants prevent strokes in atrial flutter?"
MINOR = "After a minor stroke, does ticagrelor beat clopidogrel?"
DIALYSIS = "Is apixaban safer than warfarin for people on dialysis with atrial fibrillation?"
SURGERY = "Can beta-blockers stop atrial fibrillation starting after heart surgery?"
PREGNANCY = "Is lamotrigine safer than valproate in pregnancy?"


@pytest.mark.parametrize("question, title, shown", [
    # the eighth run and the dev benchmark's clause-5 flags: a conflicting subtype is dropped
    (HFREF, "Beta-blocker therapy in heart failure with preserved ejection fraction (B-HFpEF): a meta-analysis.", False),
    (HFREF, "Beta-Blockers after Myocardial Infarction with Normal Ejection Fraction.", False),
    (HFREF, "Beta-Blockers after Myocardial Infarction without Reduced Ejection Fraction.", False),
    (HFREF, "Beta blockers after myocardial infarction with mildly reduced ejection fraction.", False),
    (HFREF, "Bisoprolol in heart failure with reduced ejection fraction: a randomised trial.", True),
    (HFREF, "Carvedilol in patients with HFrEF.", True),
    (CHRONIC, "Erenumab in episodic migraine: the STRIVE trial.", False),
    (CHRONIC, "Erenumab in episodic and chronic migraine.", False),
    (CHRONIC, "Erenumab prevents migraine attacks: post-hoc analyses of a phase III study.", False),
    (CHRONIC, "Erenumab in chronic migraine with medication overuse.", True),
    (AF, "Apixaban versus rivaroxaban in acute venous thromboembolism: a meta-analysis.", False),
    (AF, "Apixaban versus rivaroxaban in atrial flutter.", False),
    (AF, "Apixaban versus rivaroxaban in nonvalvular atrial fibrillation.", True),
    (FLUTTER, "Anticoagulation in patients with atrial fibrillation: a meta-analysis.", False),
    (FLUTTER, "Stroke risk and anticoagulation in atrial flutter.", True),
    (MINOR, "Ticagrelor Versus Clopidogrel in Acute Large-Vessel Ischemic Stroke.", False),
    (MINOR, "Ticagrelor versus clopidogrel in minor stroke or TIA.", True),
    (MINOR, "Ticagrelor versus clopidogrel after mild ischaemic stroke.", True),
    (DIALYSIS, "Apixaban versus warfarin in atrial fibrillation with advanced chronic kidney disease.", False),
    (DIALYSIS, "Apixaban versus warfarin in haemodialysis patients with atrial fibrillation.", True),
    (DIALYSIS, "Apixaban in end-stage kidney disease and atrial fibrillation.", True),
    (SURGERY, "Beta-blockers in heart failure with atrial fibrillation.", False),
    (SURGERY, "Metoprolol for postoperative atrial fibrillation in cardiac surgery patients.", True),
    (SURGERY, "Beta-blockers to prevent atrial fibrillation after coronary artery bypass grafting.", True),
    (PREGNANCY, "Lamotrigine versus valproate in women with epilepsy.", False),
    (PREGNANCY, "Lamotrigine and valproate in pregnant women with epilepsy.", True),
])
def test_a_study_is_shown_only_when_it_names_the_group_asked_and_no_conflicting_subtype(question, title, shown):
    assert _admits(question, title) is shown, title


def test_the_conclusion_counts_as_well_as_the_title():
    assert _admits(HFREF, "Bisoprolol and survival: CIBIS-II.", "Bisoprolol reduced deaths in HFrEF.")
    assert not _admits(HFREF, "Bisoprolol and survival: CIBIS-II.", "Bisoprolol reduced deaths.")
    assert not _admits(CHRONIC, "Erenumab in chronic migraine.", "It also helped episodic migraine.")


def test_with_no_labelled_conclusion_the_shown_abstract_counts():
    assert _admits(HFREF, "Bisoprolol and survival.", "", ("Patients with reduced ejection fraction were enrolled.",))
    # a labelled conclusion is what is shown: the abstract is then not read
    assert not _admits(HFREF, "Bisoprolol and survival.", "It helped.", ("Patients with HFrEF were enrolled.",))


def test_an_unrecognised_phrase_does_not_gate():
    assert populations.asked("Does frobnication help with wobbly knees?") == ()
    assert _admits("Does frobnication help with wobbly knees?", "Anything at all.")


def test_a_broader_group_matches_a_concept_that_is_not_a_subtype():
    """A study of a broader group includes the group asked ("after stroke or TIA" for an ischaemic stroke)."""
    assert _admits("Is high-intensity atorvastatin better after ischaemic stroke?",
                   "High-dose atorvastatin after stroke or transient ischemic attack.")
    assert _admits("Does donepezil slow decline in Alzheimer's disease?", "Donepezil for dementia.")
    # ... but not a subtype: a stroke study does not name a minor stroke
    assert not _admits(MINOR, "Ticagrelor versus clopidogrel in acute ischaemic stroke.")


def test_a_narrower_group_names_the_broader_one():
    assert _admits("Do statins lower the risk of a second stroke?", "Atorvastatin after acute ischemic stroke.")
    assert _admits("Is epilepsy associated with sudden death?", "Sudden unexpected death in epilepsy and sleep.")


def test_every_condition_named_must_be_named():
    question = "Are silent brain infarcts more common with atrial fibrillation?"
    assert not _admits(question, "Atrial fibrillation and dementia.")
    assert _admits(question, "Silent brain infarcts in atrial fibrillation.")


def _study(pmid: str, title: str) -> Study:
    return Study(pmid, title, "J", "2020", ("Randomized Controlled Trial",), (("CONCLUSIONS", "It helped."),), ())


def _answer(monkeypatch, question, studies):
    ranked: list[list[str]] = []
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: studies)
    monkeypatch.setattr(respond, "_library_section", lambda q: ([], "empty"))
    monkeypatch.setattr(rerank, "_score", lambda q, texts: ranked.append(list(texts)) or [20.0] * len(texts))
    return respond.answer(question), ranked


def test_the_gate_applies_before_ranking(monkeypatch):
    studies = [_study("1", "Apixaban versus rivaroxaban in venous thromboembolism."),
               _study("2", "Apixaban versus rivaroxaban in atrial fibrillation.")]
    result, ranked = _answer(monkeypatch, AF, studies)
    assert all("thromboembolism" not in text for text in ranked[0])
    assert [s["pmid"] for s in result["metadata"]["evidence_search"]["studies"]] == ["2"]


def test_a_gate_that_leaves_nothing_shows_nothing(monkeypatch):
    result, ranked = _answer(monkeypatch, CHRONIC, [_study("1", "Erenumab in episodic migraine.")])
    assert ranked == []
    assert result["metadata"]["evidence_search"]["studies"] == []
    assert result["metadata"]["evidence_search"]["pubmed"] == "empty"


def test_a_library_passage_must_name_the_group_asked_in_its_own_text(monkeypatch):
    from mao.public_search.library import Passage

    def passage(text: str) -> Passage:
        return Passage(text=text, source_line="(2020 · review) A title. Licence: CC-BY-4.0. https://example.org/",
                       closeness=0.9)

    monkeypatch.setattr(respond, "_search_pubmed", lambda q: [])
    monkeypatch.setattr(respond, "_library_section",
                        lambda q: ([passage("Apixaban and rivaroxaban in venous thromboembolism."),
                                    passage("Apixaban and rivaroxaban in atrial fibrillation.")], "shown"))
    shown = respond.answer(AF)["metadata"]["evidence_search"]["passages"]
    assert [p["text"] for p in shown] == ["Apixaban and rivaroxaban in atrial fibrillation."]


# Review of ebbad1b..85d07cd, HIGH-1: a negated mention names the opposite group.
@pytest.mark.parametrize("question, title", [
    (DIALYSIS, "Apixaban versus warfarin in atrial fibrillation patients without dialysis."),
    (DIALYSIS, "Apixaban versus warfarin in non-dialysis patients with atrial fibrillation."),
    (DIALYSIS, "Anticoagulation in atrial fibrillation with pre-dialysis chronic kidney disease."),
    (DIALYSIS, "Apixaban in atrial fibrillation patients not on dialysis."),
    (PREGNANCY, "Lamotrigine and valproate in non-pregnant women with epilepsy."),
    (CHRONIC, "Erenumab in non-chronic migraine."),
    ("Do statins prevent dementia in people with no history of stroke?", "Statins and dementia after stroke."),
])
def test_a_negated_mention_does_not_name_the_group(question, title):
    assert not _admits(question, title), title


@pytest.mark.parametrize("question, title", [
    (AF, "Apixaban versus rivaroxaban in non-valvular atrial fibrillation."),
    (HFREF, "Beta-blockers in heart failure without preserved ejection fraction: those with reduced ejection fraction."),
    (DIALYSIS, "Apixaban versus warfarin in haemodialysis patients with atrial fibrillation, not in earlier stages."),
])
def test_a_qualifier_that_is_not_a_negation_of_the_group_still_names_it(question, title):
    assert _admits(question, title), title


# HIGH-2: a sibling subtype named without the one asked is dropped; named beside it (an outcome), it is not.
@pytest.mark.parametrize("question, title, shown", [
    ("Does thrombolysis help after an ischaemic stroke?", "Thrombolysis in hemorrhagic stroke.", False),
    ("Does thrombolysis help after an ischaemic stroke?", "Thrombolysis in subarachnoid haemorrhage.", False),
    ("Does thrombolysis help after an ischaemic stroke?",
     "Tenecteplase in acute ischemic stroke: symptomatic intracerebral hemorrhage was rare.", True),
    ("Do SGLT2 inhibitors help in type 2 diabetes?", "SGLT2 inhibitors in type 1 diabetes.", False),
    ("Do SSRIs help depression after a stroke?", "Lithium and SSRIs in bipolar depression after stroke.", False),
    ("Do SSRIs help depression after a stroke?", "SSRIs for depression after stroke.", True),
])
def test_a_sibling_subtype_without_the_one_asked_is_dropped(question, title, shown):
    assert _admits(question, title) is shown, title
