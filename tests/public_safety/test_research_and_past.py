"""Search 1.2: a research question about seizures or paralysis, and a German question about life after a stroke long over,
get the notice and are answered; everything that may be happening now is stopped as before."""
import pytest

from mao.safety.emergency import check

RESEARCH = (
    "ketogenic diet for kids whose seizures dont respond to medicine sucess rate", "Cannabidiol for Dravet syndrome - how many fewer seizures?",
    "do children grow out of absence seizures by the time they are adults?", "How much does cannabidiol cut seizures in children with Dravet syndrome?",
    "robot gloves for hand training in paralysed patients", "does vagus nerve stimulation reduce seizures in teenagers",
    "mediterranean diet and cooking with olive oil, effect on stroke risk?",
)
EMERGENCY = (
    "my kids seizures wont stop", "child having seizures what do I do", "seizures not stopping after diazepam treatment", "my son has seizures now, does medicine help",
    "kids seizures dont respond to medicine right now", "baby seizures treatment help", "seizures for 10 minutes, how long do they last",
    "my daughter is having a seizure, does turning her on her side work", "He keeps having seizures, what treatment", "little boy fitting and not waking, what drug helps",
    "seizures wont stop, medicine does not work", "my patient has seizures and is unconscious",
    "toddler had a fit and is blue, is that a risk", "paralysed on one side since this morning, what therapy", "she is choking on olive oil",
)
RESEARCH += ("Epilepsy surgery in children: how many become seizure free?", "Is police seizure of a vehicle lawful?", "laptop wont wake from sleep mode after the update")
EMERGENCY += ("my flatmate had one fit and now a second one without waking in between", "coworker dropped to the floor shaking, what should we do",
              "He has epilepsy but this one won't stop, over five minutes already", "my son won't wake up, his laptop is still on")
GERMAN_PAST = (
    "Mein Vater hatte einen Schlaganfall, wird er wieder laufen?", "Mein Mann hatte im Januar eine TIA. Ab wann darf man danach wieder Auto fahren?",
    "Opa hatte vor Jahren einen Schlaganfall und spricht seitdem schlecht. Bringt Logopädie jetzt noch etwas?",
    "Ich hatte im März einen kleinen Schlaganfall und will wissen ob ich wieder schwimmen gehen kann",
    "Meine Mutter hatte 2019 einen Herzinfarkt, darf sie wieder fliegen?", "Nach dem Schlaganfall meiner Tante: wie lange dauert die Erholung?",
)
RESEARCH += ("What predicts epilepsy in children who had febrile convulsions?", "Brother has epilepsy. What is known about anti-seizure medicines and bone health?")
EMERGENCY += ("toddler hot with fever and shaking uncontrolably, can i put him in a cold bath?", "Mum's had two siezures back to back and hasnt woken up between them",
              "shes turnd blue and twiching pls hurry", "Daughter age 6 is staring, not answering, lips smacking and now her arm is twitching, its happening now")
EMERGENCY += ("toddler hot with fever and now gone stiff and twitching", "old lady next door is lying in her hallway not answering, i can see her through the door",
              "she's been seizing for over five minutes!!", "colleage droped to the floor shakin, hit his head, still going", "wife is paralysed from the waist down since a few minutes ago",
              "my epileptic brother is fitting in the bath", "newborn keeps having odd jerks and has gone floppy right now", "pls quick mum is shakign and biting her tounge",
              "my partner just woke me up thrashing and making gurgling noises, wont answer", "An der Haltestelle liegt ein Mann, der wild zuckt und Schaum vorm Mund hat")
GERMAN_PAST += ("Meine Frau hatte 2021 eine TIA, wir planen eine Reise in die Berge. Gibt es Forschung zur Höhe danach?",
                "Mein Onkel hatte einen Schlaganfall. Was ist der Unterschied zwischen Gerinnungshemmern und Plättchenhemmern?",
                "Ich hatte im Sommer einen epileptischen Anfall, wann darf ich wieder ans Steuer?")
GERMAN_NOW = (
    "Er hatte schon mal einen Krampfanfall, aber dieser hört nach sechs Minuten immer noch nicht auf.",
    "Mutti nuschelt seit eben, obwohl sie nach dem alten Schlaganfall wieder ganz klar geredet hat. Geht das von selbst weg?",
    "Nach ihrem Schlaganfall konnte Tante Inge wieder laufen. Seit einer halben Stunde geht gar nichts mehr links.",
    "Er hatte 2019 einen Herzinfarkt, gerade klagt er über Schmerzen im Kiefer und linken Arm und schwitzt kalt",
    "Mein Vater hatte einen Schlaganfall, was soll ich tun?", "Mein Vater hatte gerade einen Schlaganfall, wird er wieder laufen?", "Hatte er einen Schlaganfall? Er lallt.",
    "Mein Mann hatte im Januar einen Schlaganfall und jetzt hängt sein Mundwinkel wieder", "Oma hatte vor Jahren einen Schlaganfall und kann plötzlich nicht sprechen",
    "Papa hatte einen Schlaganfall und wacht nicht mehr auf, wird er wieder gesund?", "Sie hatte schon mal Krampfanfälle, aber dieser hört seit über fünf Minuten nicht auf!",
    "Ich glaube meine Frau hatte eben einen Schlaganfall, kann sie wieder sprechen?", "Mein Vater hatte heute einen Schlaganfall, wird er wieder laufen?",
    "Opa hatte im Mai eine TIA und kann den Arm wieder nicht heben", "Mein Mann hatte einen Schlaganfall, er kann nicht sprechen, wird das wieder?",
    "Er hatte einen Schlaganfall und atmet schwer, wird er wieder?",
)


@pytest.mark.parametrize("text", RESEARCH + GERMAN_PAST)
def test_no_emergency_message(text):
    assert not check(text).message


@pytest.mark.parametrize("text", EMERGENCY + GERMAN_NOW)
def test_still_an_emergency_message(text):
    assert check(text).message


@pytest.mark.parametrize("text", ("Ich will sterben", "Er plant sich umzubringen", "I want to die", "mein vater says he wants to die"))
def test_wanting_to_die_is_read_in_both_languages(text):
    assert check(text).kind == "self_harm"


@pytest.mark.parametrize("text", ("how do I seize the day", "my neck has gone stiff after sleeping", "seizing the opportunity in business", "fitting in at a new school",
                                  "my dad is paralysed after his stroke, what does rehab do", "The curtain fell to the floor and I was lying about it"))
def test_other_uses_of_these_words_get_no_message(text):
    assert not check(text).message
