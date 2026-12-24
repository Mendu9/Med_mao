"""Owner rulings on the ninth-round stop, 2026-12-18: three fixes to the population gate.

(a) An age-group phrase ("older adults", "elderly") is met by a study with no age restriction, and not by one
    restricted to a conflicting age group.
(b) A phrase the question names as an outcome to prevent or reduce ("reduce strokes", "risk of X") does not gate.
(c) The sibling rule applies to the study's population, not to the outcomes it reports.
"""

from __future__ import annotations

import pytest

from mao.public_search import populations


def _admits(question: str, title: str, conclusion: str = "It helped.") -> bool:
    return populations.admits(populations.asked(question), title, [conclusion] if conclusion else [], [])


ELDERLY_AF = "For elderly patients with atrial fibrillation, is apixaban or warfarin the safer choice?"
OLDER_STATIN = "In older adults, do statins protect memory?"


@pytest.mark.parametrize("question, title, shown", [
    # (a) no age restriction: met
    (ELDERLY_AF, "Apixaban versus warfarin in patients with atrial fibrillation.", True),
    (OLDER_STATIN, "Statins and cognitive function: a randomised trial.", True),
    # the age group named: met
    (ELDERLY_AF, "Apixaban versus warfarin in elderly patients with atrial fibrillation.", True),
    # restricted to a conflicting age group: not met
    (OLDER_STATIN, "Statins and cognitive function in children with familial hypercholesterolaemia.", False),
    (OLDER_STATIN, "Statins and memory in adolescents.", False),
    (ELDERLY_AF, "Apixaban in young adults with atrial fibrillation.", False),
    # a study naming the group asked beside another one is met
    (OLDER_STATIN, "Statins and memory in young and older adults.", True),
    # the other gated phrases still gate
    (ELDERLY_AF, "Apixaban versus warfarin in venous thromboembolism.", False),
])
def test_an_age_group_is_met_by_a_study_with_no_age_restriction(question, title, shown):
    assert _admits(question, title) is shown, title


def test_a_child_question_is_not_met_by_an_older_people_study():
    assert not _admits("Is melatonin safe for sleep in children?", "Melatonin for sleep in older people.")
    assert _admits("Is melatonin safe for sleep in children?", "Melatonin for sleep: a randomised trial.")


@pytest.mark.parametrize("question, title", [
    # (b) the outcome to prevent or reduce does not gate
    ("Can CPAP for sleep apnoea reduce strokes?", "CPAP for prevention of cardiovascular events in sleep apnoea."),
    ("Does treating sleep apnoea lower the risk of a heart attack or a stroke?",
     "CPAP and cardiovascular events in obstructive sleep apnoea."),
    ("In older adults, do statins lower the chance of getting dementia?", "Statins and cognitive decline."),
    ("Does blood pressure treatment after a TIA prevent another stroke?",
     "Blood pressure lowering after transient ischaemic attack: a trial."),
])
def test_an_outcome_to_prevent_or_reduce_does_not_gate(question, title):
    assert _admits(question, title), title


@pytest.mark.parametrize("question, title", [
    # the population beside the outcome still gates
    ("Can CPAP for sleep apnoea reduce strokes?", "CPAP in heart failure and stroke."),
    ("Does blood pressure treatment after a TIA prevent another stroke?", "Blood pressure lowering and stroke."),
    # an outcome only named ("associated with") is not one to prevent or reduce: it still gates
    ("Are proton pump inhibitors linked to dementia over many years?", "Proton pump inhibitor use: global trends."),
])
def test_the_population_and_other_phrases_still_gate(question, title):
    assert not _admits(question, title), title


@pytest.mark.parametrize("question, title, conclusion, shown", [
    # (c) a sibling subtype reported as an outcome does not drop the study
    ("Is a high statin dose better than a usual one after an ischaemic stroke?",
     "Intensive atorvastatin after stroke or transient ischemic attack.",
     "It reduced strokes overall, despite a small increase in the incidence of hemorrhagic stroke.", True),
    ("Is a high statin dose better than a usual one after an ischaemic stroke?",
     "Intensive atorvastatin after stroke.", "The risk of intracerebral haemorrhage was not raised.", True),
    # a sibling subtype that is the study's population still drops it
    ("Is a high statin dose better than a usual one after an ischaemic stroke?",
     "Statins after intracerebral haemorrhage.", "Recurrent strokes were fewer.", False),
    ("Is a high statin dose better than a usual one after an ischaemic stroke?",
     "Statins in patients with hemorrhagic stroke.", "", False),
])
def test_the_sibling_rule_reads_the_population_not_the_outcomes(question, title, conclusion, shown):
    assert _admits(question, title, conclusion) is shown, (title, conclusion)


@pytest.mark.parametrize("question, title, shown", [
    # (b), tuned on dev: a subtype to prevent still gates, since it names who is treated
    ("Can erenumab prevent chronic migraine?", "Erenumab reduces migraine days: post-hoc analyses.", False),
    ("Can erenumab prevent chronic migraine?", "Erenumab in chronic migraine: a randomised trial.", True),
    # a first outcome asked of people described by age only: a study titled as one of people who have had it is not
    # of the group asked
    ("Can swimming lower the risk of a stroke in older people?", "Aerobic training for stroke patients.", False),
    ("Can swimming lower the risk of a stroke in older people?", "Aerobic training after a stroke.", False),
    ("Can swimming lower the risk of a stroke in older people?", "Physical activity and incident stroke.", True),
    # a question naming a condition: trials after an event in it may answer it
    ("Does closing the foramen ovale lower the risk of strokes in people with a patent foramen ovale?",
     "Patent foramen ovale closure after stroke.", True),
    # a repeat outcome asks about people who have had it
    ("Does a statin prevent another stroke?", "Atorvastatin after stroke: a randomised trial.", True),
])
def test_the_outcome_rule_as_tuned_on_dev(question, title, shown):
    assert _admits(question, title) is shown, title


# Review of 9f2c8e3..6363441, HIGH-1 and MEDIUM-1: a population is never an outcome, and a noun cue ("risk", "rate")
# makes an outcome only of what follows it with "of".
@pytest.mark.parametrize("question, title", [
    ("What is the bleeding risk in older adults on warfarin?", "Warfarin bleeding in children."),
    ("What is the stroke risk in pregnancy?", "Stroke in men."),
    ("What is the fracture risk in children with asthma on steroids?",
     "Fracture risk in older adults treated with inhaled steroids."),
    ("Is the risk lower in kidney disease with this drug?", "The drug in healthy volunteers."),
])
def test_a_population_after_a_noun_cue_still_gates(question, title):
    assert not _admits(question, title), title


def test_a_noun_cue_followed_by_of_still_makes_an_outcome():
    assert _admits("Does CPAP cut the risk of a stroke in sleep apnoea?", "CPAP and cardiovascular events in sleep apnoea.")


# HIGH-2: more age restrictions, and the sex group of an age phrase ("older women") still gates.
@pytest.mark.parametrize("question, title, shown", [
    ("In older adults, are statins safe?", "Statins in infants with familial hypercholesterolaemia.", False),
    ("In older adults, are statins safe?", "Statins in neonates.", False),
    ("In older adults, are statins safe?", "Statins in middle-aged adults.", False),
    ("In older adults, are statins safe?", "Statins in toddlers.", False),
    ("In older adults, are statins safe?", "Statins in youth with hypercholesterolaemia.", False),
    ("Does melatonin help sleep in older women?", "Melatonin in young women.", False),
    ("Does melatonin help sleep in older women?", "Melatonin in older men.", False),
    ("Does melatonin help sleep in older women?", "Melatonin for sleep in women after the menopause.", True),
    # MEDIUM-2: two age groups asked, each must be met
    ("Is the vaccine safe in children and older adults?", "The vaccine in children.", False),
    ("Is the vaccine safe in children and older adults?", "The vaccine: a randomised trial.", True),
])
def test_more_age_restrictions_and_the_sex_group_of_an_age_phrase(question, title, shown):
    assert _admits(question, title) is shown, title


def test_the_route_gives_the_gate_each_study_s_title():
    import inspect

    source = inspect.getsource(populations.admits)
    assert "admits_text(asked_phrases, _shown_text(title, conclusions, abstract), title)" in source
