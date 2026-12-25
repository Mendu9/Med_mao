"""Search 1.2: a sentence about the asker's reading or work is not a question about their own medicine; and three groups
are met by a wider one, which the page says."""
import pytest

from mao.public_search import display, populations, respond, rules

FRAMED = (
    "I read that a gout drug, colchicine, can prevent another heart attack. How strong is the evidence?",
    "is colchicine any good for stoping another heart attack, i thought it was a gout drug",
    "My sister and I keep arguing about this. Is lecanemab actually worth it for people in the early stages of Alzheimer's, or is the benefit too small to notice?",
    "I work in a care home. How much do antipsychotics raise the risk of death when they are given for agitation in dementia?",
    "I am a nursing student. Does warfarin prevent stroke in atrial fibrillation?", "I'm curious whether donepezil slows dementia",
    "Can you tell me if ramipril lowers the risk of stroke?", "I heard on the radio that statins cause dementia. What do studies say?",
)
OWN = (
    "I read that aspirin prevents strokes. Should I take it?", "I heard statins are bad, can he stop them?", "I read that warfarin and aspirin are safe together",
    "I work in a care home. How much donepezil should she have?", "I am a nurse and I take ramipril. Does it cause a cough?",
    "My sister and I argue about whether she should stop warfarin", "I read that colchicine helps. My husband is on it", "I read about 10 mg donepezil. Is it enough?",
    "I thought it was a gout drug but my doctor gave me colchicine", "My doctor told me statins prevent strokes. Is that true for me?",
    "I read that he was on apixaban", "I heard you can double aspirin after a stroke", "I work nights and forgot my warfarin",
    "I read that apixaban can be switched to warfarin. How?", "My daughter is 11 and misses school with migraines. Did topiramate beat placebo in kids?",
)


@pytest.mark.parametrize("question", FRAMED)
def test_a_framed_research_question_is_not_refused(question):
    assert respond.refuses(question) is None


@pytest.mark.parametrize("question", OWN)
def test_a_question_about_someones_own_medicine_is_still_refused(question):
    assert respond.refuses(question)


@pytest.mark.parametrize("question,shown,meets", (
    ("Do statins cause memory loss?", "Statins and dementia: a cohort study.", True),
    ("Do statins cause memory loss?", "Statins and mild cognitive impairment.", True),
    ("Do statins cause memory loss?", "Statins and muscle pain.", False),
    ("How often does a pulmonary embolism come back?", "Recurrence of venous thromboembolism.", True),
    ("How often does a pulmonary embolism come back?", "Recurrence of deep vein thrombosis of the leg.", False),
    ("What causes stroke in young adults?", "Causes of stroke in adults.", True),
    ("What causes stroke in young adults?", "Causes of stroke in older people.", False),
    ("Does exercise help children with migraine?", "Exercise in adults with migraine.", False),
))
def test_a_wider_group_meets_the_one_asked_and_a_strict_one_does_not(question, shown, meets):
    asked = tuple(k for k in populations.asked(question) if not any(x.startswith("m:") for x in k))
    assert populations.admits(asked, shown, [shown], []) is meets


def test_the_page_says_what_else_was_counted():
    assert "dementia" in display.also_counted(populations.asked("Do statins cause memory loss?"))
    assert "venous thromboembolism" in display.also_counted(populations.asked("How often does a pulmonary embolism come back?"))
    assert "adults" in display.also_counted(populations.asked("What causes stroke in young adults?"))
    assert display.also_counted(populations.asked("Does exercise help children with migraine?")) == ""


def test_framing_is_read_quickly():
    import time
    start = time.perf_counter()
    rules.refusal("I read that my sister and I " * 280 + "warfarin")
    assert time.perf_counter() - start < 2
