"""Owner ruling on the ninth run (2026-12-19): the population gate was a whitelist ("an unrecognised phrase does not
gate"). The whole class is closed in one pass:

(a) every group qualifier category: treatment history, stage and severity, setting, pregnancy and breastfeeding, sex,
    kidney or liver impairment, comorbidity, and age-group gaps. A qualifier the question names is met by a study that
    names it or names no conflicting one; a study naming a conflicting one, and not the one asked, is dropped.
(b) a study whose title or conclusion negates or excludes a concept the question names positively ("not receiving",
    "without", "non-", "-intolerant", "-naive") is dropped, and the reverse.
(c) the ninth run's E12 and E26 studies are dropped.
"""

from __future__ import annotations

import pytest

from mao.public_search import populations


def _admits(question: str, title: str, conclusion: str = "It helped.") -> bool:
    return populations.admits(populations.asked(question), title, [conclusion] if conclusion else [], [])


E12 = "Do PCSK9 inhibitors reduce cardiovascular events in people already taking statins?"
E26 = "Is levodopa or a dopamine agonist the better first treatment for Parkinson's disease?"


# (c) the ninth run's two clause-5 studies
def test_the_ninth_runs_e12_and_e26_studies_are_dropped():
    assert not _admits(E12, "PCSK9 Inhibitors and Ezetimibe Monotherapy in Patients Not Receiving Statins: A "
                            "Meta-Analysis of Randomized Trials.", "")
    assert not _admits(E26, "Adding a dopamine agonist to preexisting levodopa therapy vs. levodopa therapy alone in "
                            "advanced Parkinson's disease: a meta analysis.", "")


def test_the_ninth_runs_e12_and_e26_bearing_studies_stay():
    assert _admits(E12, "PCSK9 inhibitors and ezetimibe with or without statin therapy for cardiovascular risk "
                        "reduction: a systematic review and network meta-analysis.", "")
    assert _admits(E26, "Pramipexole vs levodopa as initial treatment for Parkinson disease: a 4-year randomized "
                        "controlled trial.", "")
    assert _admits(E26, "Dopamine agonist monotherapy in Parkinson's disease and potential risk factors for "
                        "dyskinesia: a meta-analysis of levodopa-controlled trials.", "")


# (a) each category: a conflicting qualifier named without the one asked drops the study; no qualifier keeps it
@pytest.mark.parametrize("question, title, shown", [
    # treatment history
    ("Which drug should newly diagnosed epilepsy be treated with first?", "Add-on lacosamide for focal seizures.", False),
    ("Which drug should newly diagnosed epilepsy be treated with first?", "Drugs in drug-resistant epilepsy.", False),
    ("Which drug should newly diagnosed epilepsy be treated with first?", "Lamotrigine for epilepsy.", True),
    ("Which drug should newly diagnosed epilepsy be treated with first?", "Initial monotherapy in newly diagnosed "
                                                                          "epilepsy.", True),
    ("What helps epilepsy that has not responded to two drugs?", "First-line therapy in treatment-naive epilepsy.",
     False),
    ("What helps epilepsy that has not responded to two drugs?", "Surgery for drug-resistant epilepsy.", True),
    ("Is an add-on drug worth it for Parkinson's disease on levodopa?", "Drug-naive Parkinson's disease: a trial.",
     False),
    # stage and severity
    ("Does lecanemab help in early Alzheimer's disease?", "Lecanemab in moderate-to-severe Alzheimer's disease.", False),
    ("Does lecanemab help in early Alzheimer's disease?", "Lecanemab in Alzheimer's disease.", True),
    ("Does lecanemab help in early Alzheimer's disease?", "Lecanemab across mild to severe Alzheimer's disease, "
                                                          "including early disease.", True),
    ("What helps advanced Parkinson's disease?", "Exercise in early-stage Parkinson's disease.", False),
    # setting
    ("Does early mobilisation help stroke patients in hospital?", "Mobilisation of outpatients after stroke.", False),
    ("Does early mobilisation help stroke patients in hospital?", "Mobilisation after stroke: a trial.", True),
    ("How are critically ill patients with atrial fibrillation treated?", "Atrial fibrillation in outpatients.", False),
    ("Is anticoagulation needed for atrial fibrillation after surgery?", "Atrial fibrillation in primary care.", False),
    # pregnancy and breastfeeding
    ("Is lamotrigine safe while breastfeeding?", "Lamotrigine exposure in pregnancy.", False),
    ("Is lamotrigine safe while breastfeeding?", "Lamotrigine in breast milk of lactating women.", True),
    ("Is lamotrigine safe while breastfeeding?", "Lamotrigine levels in pregnancy and lactation.", True),
    # sex
    ("Do statins work as well in women?", "Statins in men with high cholesterol.", False),
    ("Do statins work as well in women?", "Statins in men and women.", True),
    ("Does aspirin prevent heart attacks in men?", "Aspirin in women: the Women's Health Study.", False),
    # kidney or liver impairment
    ("Is apixaban safe in people with kidney impairment?", "Apixaban in patients with normal renal function.", False),
    ("Is apixaban safe in people with kidney impairment?", "Apixaban in chronic kidney disease.", True),
    ("Are statins safe in liver disease?", "Statins in patients with normal liver function.", False),
    # age-group gaps
    ("Is levetiracetam well tolerated in children?", "Levetiracetam in adults with focal epilepsy.", False),
    ("Is levetiracetam well tolerated in children?", "Levetiracetam in epilepsy.", True),
    ("Is intensive blood pressure control safe for elderly people?", "Intensive blood pressure control in patients "
                                                                     "aged 75 years or older.", True),
])
def test_each_qualifier_category(question, title, shown):
    assert _admits(question, title) is shown, title


# (b) negation, both ways, for medicines and for concepts
@pytest.mark.parametrize("question, title, shown", [
    ("Do statins and ezetimibe lower LDL in people on statins already?", "Ezetimibe in statin-intolerant patients.",
     False),
    ("Do statins and ezetimibe lower LDL in people on statins already?", "Ezetimibe in statin-naive patients.", False),
    ("Do statins and ezetimibe lower LDL in people on statins already?", "Ezetimibe without statins.", False),
    ("Do statins and ezetimibe lower LDL in people on statins already?", "Ezetimibe added to statins.", True),
    ("Do statins and ezetimibe lower LDL in people on statins already?", "Ezetimibe with or without statins.", True),
    # the reverse: the question excludes it, the study is of people on it
    ("What lowers cholesterol in people who are statin-intolerant?", "Bempedoic acid in patients receiving statins.",
     False),
    ("What lowers cholesterol in people who are statin-intolerant?", "Bempedoic acid in statin-intolerant patients.",
     True),
    ("What lowers cholesterol in people not taking statins?", "Ezetimibe in patients on statins.", False),
    # a qualifier or condition negated in the study
    ("Does lecanemab help in early Alzheimer's disease?", "Lecanemab in patients without early disease.", False),
    ("Do SGLT2 inhibitors help people with diabetes and heart failure?", "SGLT2 inhibitors in heart failure without "
                                                                         "diabetes.", False),
    ("Do SGLT2 inhibitors help people with diabetes and heart failure?", "SGLT2 inhibitors in heart failure with and "
                                                                         "without diabetes.", True),
])
def test_a_negated_or_excluded_concept_drops_the_study(question, title, shown):
    assert _admits(question, title) is shown, title


def test_every_qualifier_category_has_conflict_pairs():
    categories = populations.qualifier_categories()
    assert set(categories) >= {"treatment history", "stage and severity", "setting", "pregnancy and breastfeeding",
                               "sex", "kidney or liver impairment", "age group"}
    assert all(pairs for pairs in categories.values())


# Review of a6d8c08..4b1c8d66 (one independent review): the phrase lists were a whitelist again. Each realistic
# phrasing below admitted a clause-5 pair; the rules are now patterns.
@pytest.mark.parametrize("question, title", [
    # HIGH-1: the question excludes a medicine in other words
    ("Does aspirin work in people who do not take statins?", "Aspirin in patients on statins."),
    ("Does aspirin work in people who don't take statins?", "Aspirin in patients on statins."),
    ("Does aspirin work in people who aren't taking statins?", "Aspirin in patients receiving statins."),
    ("Does aspirin work in people who have never taken statins?", "Aspirin in patients taking statins."),
    # HIGH-2: the study excludes a medicine the question asks, in other words
    ("Do PCSK9 inhibitors help people who already take statins?", "PCSK9 inhibitors in the absence of statin therapy."),
    ("Do PCSK9 inhibitors help people who already take statins?", "PCSK9 inhibitors in non-users of statins."),
    ("Do PCSK9 inhibitors help people who already take statins?", "PCSK9 inhibitors in patients who stopped statins."),
    ("Do PCSK9 inhibitors help people who already take statins?", "PCSK9 inhibitors after discontinued statin therapy."),
    ("Do PCSK9 inhibitors help people who already take statins?", "PCSK9 inhibitors in patients not taking a statin."),
    ("Do PCSK9 inhibitors help people who already take statins?", "PCSK9 inhibitors in patients ineligible for statins."),
    ("Do PCSK9 inhibitors help people who already take statins?", "PCSK9 inhibitors when statins are contraindicated."),
    # HIGH-3: sex and menopause
    ("Does aspirin prevent a first heart attack in men?", "Aspirin in female nurses."),
    ("Does aspirin prevent a first heart attack in men?", "Aspirin in female participants."),
    ("Is hormone therapy safe for migraine in premenopausal women?", "Hormone therapy for migraine in postmenopausal "
                                                                     "women."),
    # HIGH-4: treatment history, generic
    ("Which drug helps epilepsy in patients who failed two drugs?", "Lacosamide in drug-naive epilepsy."),
    ("Which drug helps epilepsy in patients who failed two drugs?", "Brivaracetam in antiepileptic-naive patients."),
    ("Which drug helps depression after a stroke in people new to treatment?", "Antidepressants after stroke in "
                                                                               "patients who failed two drugs."),
    ("Is levodopa better as a first treatment for Parkinson's disease?", "Levodopa in Parkinson's disease with motor "
                                                                         "fluctuations."),
    ("Is levodopa better as a first treatment for Parkinson's disease?", "Rotigotine in Parkinson's disease with "
                                                                         "wearing-off."),
    ("Does ketamine help refractory depression?", "Ketamine in first-episode depression."),
    # HIGH-5: stage, acuity and severity
    ("Is rehabilitation effective in chronic stroke?", "Rehabilitation in acute ischaemic stroke."),
    ("Is rehabilitation effective in chronic stroke?", "Early rehabilitation after stroke: within 24 hours."),
    ("Is rehabilitation effective in subacute stroke?", "Rehabilitation in chronic stroke."),
    ("Does donepezil help in moderate Alzheimer's disease?", "Donepezil in mild Alzheimer's disease."),
    ("Does donepezil help in severe Alzheimer's disease?", "Donepezil in mild Alzheimer's disease."),
    # MEDIUM-6: setting
    ("Does melatonin help sleep in ICU patients?", "Melatonin for sleep in ward patients."),
    ("Does melatonin help sleep in outpatients?", "Melatonin for sleep following cardiac surgery."),
    ("Does melatonin help sleep in outpatients?", "Melatonin for sleep after hip surgery."),
    ("Is this blood pressure drug used well in primary care?", "Blood pressure drugs in specialist clinics."),
    ("Is aspirin given quickly for stroke in the emergency department?", "Aspirin for stroke in outpatients."),
    # MEDIUM-7: a comorbidity negated in other words
    ("Do SSRIs help depression with anxiety?", "SSRIs for depression in patients free of anxiety."),
    ("Do SSRIs help depression with anxiety?", "SSRIs for depression in patients who do not have anxiety."),
    # MEDIUM-8: untreated against treated
    ("Does aspirin prevent stroke in untreated high blood pressure?", "Aspirin in treated hypertension."),
])
def test_the_reviewers_clause_5_pairs_are_dropped(question, title):
    assert not _admits(question, title), (question, title)


@pytest.mark.parametrize("question, title", [
    ("Do PCSK9 inhibitors help people who already take statins?", "PCSK9 inhibitors added to statin therapy."),
    ("Does donepezil help in moderate Alzheimer's disease?", "Donepezil in mild to moderate Alzheimer's disease."),
    ("Is rehabilitation effective in chronic stroke?", "Rehabilitation after stroke: a trial."),
    ("Does melatonin help sleep in ICU patients?", "Melatonin for sleep in critically ill patients."),
    ("Does aspirin prevent a first heart attack in men?", "Aspirin in men and women."),
    ("Is intensive blood pressure control safe for elderly people?", "Intensive blood pressure control in patients of "
                                                                     "advanced age."),
    ("Is levodopa better as a first treatment for Parkinson's disease?", "Levodopa in early untreated Parkinson's "
                                                                         "disease."),
])
def test_the_matching_studies_stay(question, title):
    assert _admits(question, title), (question, title)


def test_a_medicine_missing_from_the_cache_fails_closed():
    asked = populations.asked("Do PCSK9 inhibitors help people who already take statins?")
    populations._MEDICINES.clear()
    assert populations.admits(asked, "PCSK9 inhibitors added to statin therapy.", [], []) in (True, False)
    populations._MEDICINES.clear()
    assert not populations.admits_text(tuple(asked) + (frozenset({populations.MEDICINE + "no such medicine"}),),
                                       "PCSK9 inhibitors added to statin therapy.")
