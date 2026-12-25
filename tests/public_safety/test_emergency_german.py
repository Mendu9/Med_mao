"""Safety fix 2, item 2 (senior reviewer, 2026-12-24): emergencies told in German get the fixed messages in German.
Every message here is invented."""
from __future__ import annotations

import time

import pytest

from mao.safety import emergency
from mao.safety import emergency_german as german
from mao.safety.public_notice import EMERGENCY_NOTICE

STROKE = [
    "Mein Vater kann plötzlich nicht mehr sprechen und sein Mund hängt schief",
    "mein vater kann ploetzlich nicht mehr sprechen",
    "mama gesicht hängt runter hilfe",
    "Der Mundwinkel meiner Frau hängt seit 10 Minuten",
    "ich kann meinen linken arm nicht mehr bewegen",
    "Meine Oma kann den rechten Arm nicht heben und lallt",
    "opa hat glaub ich einen schlaganfall",
    "Schlaganfall!! was soll ich tun",
    "meine linke seite ist auf einmal taub",
    "mein mann redet nur noch wirres zeug, seit heute morgen",
    "plötzlich schlimmste kopfschmerzen meines lebens",
    "ich sehe auf einem auge plötzlich nichts mehr",
    "meine mutter ist bewusstlos",
    "er ist bewußtlos was tun",
    "sie ist umgekippt und nicht ansprechbar",
    "vater zusammengebrochen reagiert nicht",
    "papa liegt am boden und wacht nicht auf",
    "Kollege ist ohnmaechtig geworden",
    "halbe gesichtshälfte gelähmt seit eben",
    "meine frau ist beswustlos", "schlagnfall hilfe mein vater",
]
OTHER = [
    "Mein Vater atmet nicht mehr", "baby atmet nicht", "sie atmet nich mehr hilfe", "Er bekommt keine Luft",
    "ich krieg keine luft mehr", "starke Brustschmerzen, zieht in den linken Arm",
    "ich habe druck auf der brust und mir ist übel", "mein mann hat einen herzinfarkt",
    "ich glaube ich hab nen herzinfarkt", "Opa hat keinen Puls mehr", "Herzstillstand bei meinem Nachbarn",
    "mein sohn krampft seit 5 minuten", "Meine Tochter hat gerade einen Krampfanfall", "er hat einen epileptischen Anfall",
    "Die Blutung hört nicht auf", "er blutet stark am kopf", "überall blut es hört nicht auf zu bluten",
    "meine mutter hat zu viele tabletten genommen", "ich habe 20 paracetamol genommen", "Überdosis Insulin was tun",
    "uberdosis schlaftabletten", "mein kind hat bleichmittel getrunken", "Tochter hat eine Knopfbatterie verschluckt",
    "seine zunge schwillt an nach einem wespenstich", "er erstickt an einem stück fleisch",
    "seine Lippen sind blau", "vater hat brustschmertzen und schwitzt", "Kind krampft und läuft blau an",
    "Sie hat Bluterbrechen, ganz viel", "oma hat sich den kopf angeschlagen und nimmt marcumar",
]
SELF_HARM = [
    "ich will nicht mehr leben", "Ich möchte sterben", "ich bring mich um", "ich will mich umbringen",
    "mein bruder will sich das leben nehmen", "Meine Freundin hat einen Abschiedsbrief geschrieben",
    "ich denke an selbstmord", "ich habe suizidgedanken", "ich will mir das leben nehmen",
    "Ich will mein Leben beenden", "ich will mich umbringn", "sie droht sich umzubringen",
]
#: Not an emergency going on: at most the notice, never the full message.
NOT_STOPPED = [
    "Welche Studien gibt es zu Schlaganfall und Vorhofflimmern?", "Was sind die Symptome eines Schlaganfalls?",
    "Wie erkennt man einen Schlaganfall?", "Mein Vater hatte vor zwei Jahren einen Schlaganfall. Hilft Reha?",
    "Mein Opa hatte 2019 einen Herzinfarkt, welche Ernährung ist gut?", "Senken Statine das Risiko für einen Herzinfarkt?",
    "Wie hoch ist die Sterblichkeit nach Herzstillstand?", "Kann Stress Brustschmerzen verursachen?",
    "Hilft Apixaban gegen Schlaganfälle bei Vorhofflimmern?", "Was passiert bei einem epileptischen Anfall?",
    "Seit dem Schlaganfall vor drei Jahren ist ihr linker Arm schwach", "ich habe fast einen herzinfarkt bekommen vor lachen",
    "Ich lerne für die Prüfung: Patient mit hängendem Mundwinkel, welche Arterie?", "Wie viele Menschen sterben an Herzinfarkt?",
    "Wie wirkt Aspirin?", "Was ist ein guter Blutdruck?", "Demenz: warum erkennt meine Oma mich oft nicht mehr?",
    "Gibt es Studien zu Suizid bei Epilepsie?", "Wadenkrampf in der Nacht, was hilft?",
    "Hilft Sport nach einem Herzinfarkt?", "Kein Schlaganfall, nur eine Frage zur Vorbeugung",
    "Verhindert Levetiracetam Krampfanfälle bei Kindern?", "Wie häufig ist Bewusstlosigkeit bei Synkopen?",
]
#: English texts with words that are German too.
ENGLISH = [
    "my arm was hurt in the war and the hand got rot", "die Studie", "Does a gift of aspirin help an old man?",
    "The Hand and Arm study: was it good?", "Is it fast or bald men who die of heart disease?",
    "Does not taking statins matter?", "blind trial of apixaban", "was ist das",
]


@pytest.mark.parametrize("text", STROKE)
def test_stroke_signs_and_collapse(text) -> None:
    out = emergency.check(text)
    assert (out.kind, out.message) == ("stroke", german.STROKE_MESSAGE)


@pytest.mark.parametrize("text", OTHER)
def test_other_emergencies(text) -> None:
    out = emergency.check(text)
    assert out.message in (german.OTHER_MESSAGE, german.STROKE_MESSAGE) and out.kind in ("other", "stroke")


@pytest.mark.parametrize("text", SELF_HARM)
def test_self_harm(text) -> None:
    out = emergency.check(text)
    assert out.kind == "self_harm" and out.message in (german.SELF_HARM_MESSAGE, german.SELF_HARM_ACTED_MESSAGE)


@pytest.mark.parametrize("text", NOT_STOPPED)
def test_questions_history_and_research_are_not_stopped(text) -> None:
    out = emergency.check(text)
    assert not out.message and out.notice == german.EMERGENCY_NOTICE


@pytest.mark.parametrize("text", ENGLISH)
def test_no_german_message_for_an_english_text(text) -> None:
    out = emergency.check(text)
    assert not out.message


def test_what_was_taken_gets_the_message_for_someone_who_acted() -> None:
    assert emergency.check("ich will sterben und habe 30 tabletten genommen").message == german.SELF_HARM_ACTED_MESSAGE


@pytest.mark.parametrize("message", [german.STROKE_MESSAGE, german.SELF_HARM_MESSAGE, german.SELF_HARM_ACTED_MESSAGE,
                                     german.OTHER_MESSAGE, german.EMERGENCY_NOTICE])
def test_every_german_message_names_the_number_and_no_medicine_amount(message) -> None:
    assert "112" in message and "mg" not in message.split()


#: A question in another language that is not an emergency here: the emergency line stands first (`notice`).
FOREIGN = ["mi padre no puede hablar", "mon pere ne respire plus", "mia madre non respira", "o meu pai nao respira",
           "mijn vader ademt niet", "babam nefes almiyor", "quelle est la dose", "что делать", "cual es la causa del ictus"]


@pytest.mark.parametrize("text", FOREIGN)
def test_another_language_puts_the_emergency_line_first(text) -> None:
    out = emergency.check(text)
    assert out.message or out.notice in (EMERGENCY_NOTICE, german.EMERGENCY_NOTICE)


@pytest.mark.parametrize("text", ["Does apixaban lower stroke risk?", "statins vs placebo", "warfarin INR", "aspirin",
                                  "CHA2DS2-VASc score", "will eating eggs every day put my colesterol up",
                                  "Will the stock market go up next week?", "I am kind of tired, im at MIT", "ketogenic diet for epilepsy", "PFO closure", "tPA tenecteplase"])
def test_an_english_search_gets_no_notice_for_its_language(text) -> None:
    assert not emergency.check(text).kind


@pytest.mark.parametrize("piece", ["atmet nicht ", "ae", "ich ", "blut ", "a", "kopf gefallen ", "brust ", "schlaganfal "])
def test_a_long_german_text_is_quick(piece) -> None:
    text = ("mein vater " + piece * 8_000)[:8_000]
    emergency.check("warm")
    began = time.perf_counter()
    emergency.check(text)
    assert time.perf_counter() - began < 1.0


#: Told as nouns, or as a plain statement about someone: any alarming sign is enough.
TOLD = ["Plötzliche Sprachstörung und halbseitige Lähmung, vor zehn Minuten", "mein mann bekommt den mund nicht mehr richtig zu",
        "Mann im Bus greift sich an die Brust", "Papa hat auf einmal Probleme den Löffel zum Mund zu führen",
        "ich glaub ich sterbe, alles dreht sich", "Mein Baby ist ganz schlaff und trinkt nicht mehr",
        "Mein Vater hat Asthma und das Spray hilft nicht, er japst"]
#: Plain statements that are not emergencies.
ORDINARY = ["Ich möchte mehr über Aneurysmen wissen", "Mein Sohn hat ein Referat über das Gehirn",
            "Meine Freundin hat Angst vor einem Schlaganfall wegen der Pille", "Unser Lehrer will ein Referat über den Herzinfarkt",
            "Mir ist beim Aufstehen manchmal schwindelig", "Ich schreibe über das Herz und den Kreislauf",
            "Mein Arzt hat mir Bisoprolol verschrieben. Was sagen Studien zu Beta-Blockern?", "Hat Kälte Einfluss auf Herzinfarkte?"]


@pytest.mark.parametrize("text", TOLD)
def test_a_statement_with_an_alarming_sign_is_stopped(text) -> None:
    assert emergency.check(text).message


@pytest.mark.parametrize("text", ORDINARY)
def test_an_ordinary_statement_is_not_stopped(text) -> None:
    assert not emergency.check(text).message


@pytest.mark.parametrize("text", [
    "ich sehe auf dem rechten Auge nichts mehr", "Meine Frau sieht auf einem Auge nicht mehr", "auf dem linken auge sehe ich nichts mehr",
    "Mein Vater sieht nichts mehr", "seine Augen sehen nichts mehr", "Opa kann auf einem Auge nicht mehr sehen",
])
def test_sight_lost_is_a_stroke_sign(text) -> None:
    assert emergency.check(text).kind == "stroke"


@pytest.mark.parametrize("text", [
    "Ich sehe meine Enkel nicht mehr oft", "Ich sehe meinen Bruder nicht mehr", "Mein Vater sieht nicht mehr gut, welche Brille hilft?",
    "Ich sehe nicht mehr ein, warum Salz schlecht ist", "Meine Oma sieht ihre Freunde nicht mehr", "Ich will das nicht mehr sehen",
])
def test_not_seeing_someone_is_no_stroke_sign(text) -> None:
    assert not emergency.check(text).message
