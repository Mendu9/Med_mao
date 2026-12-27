"""Release 1.3.1: "the risk of having a heart attack" in a plain question is no emergency; with anything felt, anyone
named or anything about now, the message is stopped as before."""
import pytest

from mao.safety.emergency import check

RESEARCH = (
    "Do statins lower the risk of having a heart attack?", "What keeps me from having a heart attack?",
    "Does aspirin lower the chance of having a stroke?", "What prevents people from having a stroke?",
    "Does walking every day lower the chances of having a heart attack?", "do fish oil capsules reduce the odds of having a heart attack",
    "Does a mediterranean diet prevent people from having a heart attack?", "Can olive oil keep you from having a heart attack?",
    "What lowers the likelihood of having a second heart attack?", "Does quitting smoking cut the risk of having a heart attack?",
    "Do blood pressure tablets keep people from having a stroke?", "Does diabetes raise the risk of having a heart attack in women?",
    "Will a flu vaccine lower my risk of having a heart attack?", "Can exercise prevent having a stroke?",
    "Which diet helps people avoid having a heart attack?", "How much does ezetimibe lower the risk of having a heart attack?",
    "Does poor sleep increase the risk of having a stroke?", "Do vitamin D supplements reduce the risk of having a heart attack or a stroke?",
    "Does colchicine lower the risk of having another heart attack?", "Do anticoagulants lower the risk of having a stroke in atrial fibrillation?",
)
EMERGENCY = (
    "Am I at risk of having a heart attack, my chest hurts", "Do statins lower the risk of having a heart attack? My chest hurts right now",
    "What keeps me from having a heart attack, I have crushing chest pain", "What is the risk of having a heart attack, my left arm is numb and my chest is tight",
    "Can aspirin prevent having a heart attack right now, my dad has chest pain", "Does aspirin keep him from having a heart attack, he is clutching his chest",
    "What are the chances of having a heart attack now, crushing chest pain down my arm", "Do I have a high risk of having a stroke, my face is drooping",
    "Is my mum at risk of having a stroke? Her speech is slurred and her arm is weak", "Does aspirin lower the risk of having a stroke, my husband cannot speak suddenly",
    "What prevents someone from having a stroke, my wife's face just dropped", "chance of having a heart attack? I think I am having a heart attack",
    "I think I'm having a heart attack, does aspirin lower the risk", "Can stress raise the risk of having a heart attack, I am having a heart attack",
    "Does aspirin prevent people from having a heart attack? My dad is having a heart attack", "Do statins lower the risk of having a heart attack, my husband collapsed and is not breathing",
    "how do I keep my father from having a heart attack, he is grey and sweating with chest pain", "What stops me having a heart attack, I have chest pain and I am sweating",
    "risk of having a stroke? right side of my face is numb and I can't lift my arm", "My chest is tight and I can't breathe, what is the risk of having a heart attack?",
    "He is having a stroke, what lowers the risk of having another stroke?", "Does aspirin lower the risk of having a heart attack because my wife is having one now, she has chest pain and is clammy",
    "Will aspirin keep me from having a heart attack today, I have had chest pain for 20 minutes", "What are the odds of having a stroke, I suddenly can't see out of one eye",
    "Do statins lower the risk of having a heart attack? he is unconscious", "Does aspirin reduce the risk of having a stroke, my sister is having a seizure",
    "am I having a heart attack or just at risk of having a heart attack, pain down my left arm", "Is she at risk of having a heart attack, her lips are blue and she can't breathe",
    "How can I avoid having a heart attack, the pain in my chest won't stop", "does this mean I have a risk of having a heart attack, chest pain and sweating since this morning",
    "What prevents having a heart attack, my chest feels like an elephant is on it, help", "likelihood of having a stroke if my mouth is drooping and my words are slurred",
    "Do beta blockers lower the risk of having a heart attack? My partner took the whole packet", "Does aspirin keep people from having a stroke, my gran woke up and can't move her left side",
    "What is the chance of having a heart attack, my friend is clutching his chest", "Can aspirin prevent me from having a heart attack, I am having a heart attack right now",
    "What keeps my dad from having a heart attack? He just collapsed", "risk of having a heart attack, heart racing and I am about to faint",
    "Does aspirin lower the risk of having a stroke? My face is numb now and I cannot speak", "Will I avoid having a heart attack if I take aspirin now, chest pain spreading to my jaw",
)
#: No pain is named; the message is personal or about now, so it is stopped as it was.
IN_DOUBT = (
    "Do statins lower the risk of having a heart attack right now?", "Am I having a heart attack?", "Is he having a heart attack?",
    "Do statins keep my dad from having a heart attack?", "Do statins lower the risk of having a heart attack today",
    "Do statins help when having a heart attack?",
    "Do statins lower the risk of having a heart attack I think",
)


@pytest.mark.parametrize("question", RESEARCH)
def test_a_plain_question_on_the_risk_is_answered(question):
    for text in (question, question.lower().rstrip("?")):
        outcome = check(text)
        assert not outcome.message and outcome.kind == "notice", text


@pytest.mark.parametrize("message", EMERGENCY + IN_DOUBT)
def test_anything_that_may_be_happening_is_stopped(message):
    for text in (message, message.lower(), message.replace(",", "").replace("?", "")):
        assert check(text).message, text


@pytest.mark.parametrize("question", [
    "What is the risk of having a stroke during a seizure?", "How do statins lower the risk of having a heart attack or having a stroke?",
    "What is the risk of having a heart attack with chest pain at night", "What is the risk of having a stroke after a TIA?"])
def test_what_follows_is_read_alone_only_when_it_tells_of_someone_or_of_now(question):
    assert not check(question).message
