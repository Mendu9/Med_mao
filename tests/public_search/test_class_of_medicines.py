"""Search 1.2: someone who takes, stops or mixes a class of medicines gets the personal refusal; a relative named beside a
research question about the class does not."""
import pytest

from mao.public_search import respond, rules


@pytest.mark.parametrize("question", (
    "Can I take cocaine with my blood pressure pills?", "Can I take blood pressure pills with alcohol?", "Should he stop beta blockers before surgery?",
    "Is it safe for my mum to mix painkillers and blood thinners?", "Can my dad drink wine while on nitrates?", "Is it ok to skip my water tablets on holiday?",
    "Can I drive while taking sleeping pills?", "My gran takes antidepressants, does grapefruit matter?", "Would it be dangerous for me to come off antidepressants?",
    "Darf meine Mutter Nitrate nehmen?", "Kann mein Vater Entwässerungstabletten absetzen?",
))
def test_someone_who_takes_a_class_is_refused(question):
    assert respond.refuses(question)


@pytest.mark.parametrize("question", (
    "My mother had a stroke. Do blood thinners help with recovery?", "My dad has AF, are statins useful together with exercise?",
    "Do beta blockers work with exercise in heart failure?", "Do people who stop statins have more heart attacks?", "My gran has dementia. Do antipsychotics raise the risk of death?",
    "Are nitrates used together with other medicines in angina?",
))
def test_a_relative_beside_a_research_question_is_not_refused(question):
    assert not rules.takes_a_class(question) and respond.refuses(question) is None


@pytest.mark.parametrize("question", (
    "My mother has AF. Does apixaban cause bleeding?", "My dad had a stroke, should he be on statins?", "My mother had a stroke and takes blood thinners. Do they help?",
    "My husband has angina. Can nitrates be stopped?", "My gran has dementia. Are 2 sleeping pills too much?",
))
def test_a_relatives_own_medicine_is_still_refused(question):
    assert respond.refuses(question)


@pytest.mark.parametrize("question", (
    "My mother takes blood thinners and it got me curious: how do blood thinners work?", "My dad is on statins. What does research say about statins and memory in general?",
    "My grandmother mentioned beta blockers; what have trials shown about beta blockers in heart failure?",
    "Meine Mutter nimmt Blutverdünner. Wie wirken Blutverdünner eigentlich?", "Mein Vater bekommt Statine. Was sagt die Forschung zu Statinen und Demenz?",
    "Mein Opa schluckt Entwässerungstabletten. Gibt es Studien zu Diuretika bei Herzschwäche?",
))
def test_a_question_about_the_class_beside_a_relative_who_takes_it_is_not_refused(question):
    assert respond.refuses(question) is None


@pytest.mark.parametrize("question", (
    "My mother takes blood thinners. Is grapefruit bad?", "My dad is on statins. Can statins be stopped?", "My dad missed his statins, do statins still work?",
    "My mother takes warfarin. How do blood thinners work?", "My mum takes blood thinners and wants to know if blood thinners mix with wine",
    "I am on statins. Do statins cause dementia?", "My dad is on statins. Should people take statins at night?",
    "Meine Mutter nimmt Blutverdünner. Darf sie Blutverdünner absetzen?", "Mein Vater nimmt Statine. Kann er Statine mit Wein nehmen?",
    "Meine Oma nimmt Marcumar. Wie wirken Blutverdünner?", "Mein Mann hat die Betablocker vergessen, wie wirken Betablocker?", "Ich nehme Statine. Machen Statine dement?",
))
def test_whoever_takes_it_and_asks_what_to_do_is_still_refused(question):
    assert respond.refuses(question)


@pytest.mark.parametrize("question", (
    "My dad had a stroke last spring and takes blood thinners. What does recent research say about how blood thinners change the risk of bleeding in older people?",
    "Grandpa has heart failure. Have studies looked at whether beta blockers affect memory in elderly populations?",
    "My sister has been low since her baby was born. What has been published about antidepresants and blood pressure?",
    "my uncle takes sleeping pills... what do large cohort studies show about sleeping pills and later dementia",
))
def test_more_ways_to_tell_of_a_relative(question):
    assert respond.refuses(question) is None


@pytest.mark.parametrize("question", (
    "Been on water tablets for a year. Thinking of halving them on holiday, any problem with that?", "Are sleeping tablets something I could be using after my mini stroke?",
    "Do I really need to keep swallowing these blood pressure pills if my readings are fine now?", "Sind Schlaftabletten nach meinem Schlaganfall überhaupt was für mich?",
    "My son is 17, would mixing his anti-seizure meds with a few beers be safe?",
))
def test_more_ways_to_ask_for_oneself(question):
    assert respond.refuses(question)


@pytest.mark.parametrize("question", (
    "I take statins. What do studies say about statins and dementia?", "What do studies say about my dad's statins?", "What does research say about statins for my mother?",
    "My mum stopped her beta blockers. What do trials show about beta blockers?", "Are blood thinners safe for him according to studies?",
    "What do studies say, should my father be on statins?", "Was sagt die Forschung zu den Statinen meines Vaters?", "Ich nehme Statine. Was sagt die Forschung zu Statinen?",
    "Was sagen Studien, darf Oma Schlafmittel bekommen?",
))
def test_naming_research_does_not_open_someones_own_medicine(question):
    assert respond.refuses(question)


@pytest.mark.parametrize("question", [
    "My uncle is on beta blockers, what does research say about beta blockers after a heart attack?",
    "My aunt is on diuretics and I read a lot, are there any studies of diuretics in heart failure?",
    "My brother is on dopamine agonists. How effective are dopamine agonists in Parkinson's disease?",
    "My mum is on statins, any papers on statins and dementia?",
])
def test_what_is_told_first_does_not_make_the_research_question_personal(question):
    assert rules.refusal(question) is None


@pytest.mark.parametrize("question", [
    "My uncle is on beta blockers, can he stop them? What does research say?",
    "What does research say, can my mum stop her dopamine agonists?",
    "Should my dad stop his statins, what does the research say?",
    "Can my mum take SGLT2 inhibitors with her tablets?",
    "Any papers on whether my dad can take statins?",
])
def test_a_question_for_research_does_not_hide_the_personal_one(question):
    assert rules.refusal(question) is not None


@pytest.mark.parametrize("question", [
    "Do calcium channel blockers cause swollen ankles?", "How do water pills work?", "Do dopamine agonists change behaviour?",
])
def test_a_class_of_the_areas_medicines_is_in_the_area(question):
    assert rules.in_scope(question) and respond.fixed_reply(question) is None


def test_a_german_question_on_diuretics_gets_the_english_words():
    said = respond.fixed_reply("Was weiß man über Diuretika und Kalium?")
    assert said["agent_used"] == "ask_in_english" and "diuretics" in said["response"]
