"""The questions of the area that were turned away for one missing word (reviewer's task, 2026-12-27)."""
import pytest

from mao.public_search import area, introduced, respond


@pytest.mark.parametrize("question", [
    "I've had MS for six years. Do hot baths really make symptoms worse?",
    "My brother had Guillain-Barre after a stomach bug. How likely is a full recovery?", "Guillain-Barré recovery",
    "myasthenia gravis thymus removal benefits", "raynauds treatment options research", "Raynaud's and cold hands",
    "lipoprotein(a) high what can lower it", "what lowers Lp(a)", "my letter says I have a cavernoma. How often do these bleed?",
    "What is POTS and why has it been showing up after viral infections?", "does POTS go away", "pots after covid",
    "Is carpal tunnel surgery better than splinting over the long run?",
    "vein ablation or stripping for varicose veins which comes back less",
    "familial hypercholesterolaemia should children be tested", "familial hypercholesterolemia should children be tested",
    "hypercholesterolaemia in children", "my neighbour's daughter has moyamoya. What does bypass surgery achieve?"])
def test_it_is_searched(question):
    assert respond.fixed_reply(question) is None


@pytest.mark.parametrize("question", [
    "best pots and pans for induction", "BEST POTS AND PANS FOR INDUCTION", "which plant pots stop root infections", "pots of gold",
    "Ms Smith has 5 years of experience", "ms smith is my teacher for two years", "Ms Lonsdale has a cold", "MS Teams for people with login problems",
    "response time 100 ms", "ms office diagnosis tool"])
def test_the_other_senses_stay_outside(question):
    assert not respond.in_scope(question)


def test_ms_is_no_title_and_no_name():
    question = "I've had MS for six years"
    assert not introduced.introduces_a_person(question)
    assert area.medical(question) == "I've had multiple sclerosis for six years"


def test_the_lung_veins_are_not_leg_veins():
    assert area.medical("pulmonary vein ablation for afib") == "pulmonary vein ablation for afib"
