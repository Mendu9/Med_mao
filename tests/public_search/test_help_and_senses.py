"""Search 1.2: questions about the demo get a fixed reply; the area's words in another sense are not searched."""
import time

import pytest

from app import public_page
from mao.public_search import help_replies, respond, rules, senses

HELP = {
    "about": ("What is Med MAO?", "who are you", "Hello there", "thanks a lot!", "Are you a doctor or an AI?", "help"),
    "use": ("How do I use this app?", "What can I ask here?"),
    "privacy": ("How do you handle personal data?", "Do you store my questions?", "Is my data safe?"),
    "report": ("How can I report a bug?", "where do I report a problem"),
    "sources": ("What sources do you use?", "Where do the answers come from?", "Do you search PubMed?"),
}
GERMAN = {"about": ("Hallo", "Danke", "Was ist Med MAO?", "Wer bist du?"), "use": ("Wie benutze ich die App?",),
          "privacy": ("Was passiert mit meinen Daten?", "Werden meine Fragen gespeichert?"),
          "report": ("Wie kann ich einen Fehler melden?",), "sources": ("Welche Quellen nutzt ihr?",)}


@pytest.mark.parametrize("language,topic,question", [(n, t, q) for n, kinds in enumerate((HELP, GERMAN)) for t, qs in kinds.items() for q in qs])
def test_a_question_about_the_demo_gets_its_fixed_reply(language, topic, question):
    out = respond.answer(question)
    assert out["agent_used"] == "about_demo"
    assert out["response"] == help_replies._REPLIES[topic][language]


@pytest.mark.parametrize("question", (
    "What is a stroke?", "How do you treat high blood pressure?", "What data is there on statins?",
    "How do doctors handle dementia?", "What can I do about migraine?", "Is it a stroke?", "Is this a stroke?",
    "Which studies used pacemakers?", "What is it like to have epilepsy?", "Was ist ein Schlaganfall?",
    "Where do blood clots come from?", "Hello, does exercise lower blood pressure?",
))
def test_a_medical_question_is_not_read_as_one_about_the_demo(question):
    assert (respond.fixed_reply(question) or {}).get("agent_used") not in ("about_demo", "out_of_scope")


@pytest.mark.parametrize("question", ("How do I bake a cake?", "What is the capital of Germany?", "Which phone is best?", "How do I save money?",
                                      "What is the best laptop?", "How do I fix a broken knee?", "Wie backe ich Brot?"))
def test_a_question_outside_the_area_is_not_read_as_one_about_the_demo(question):
    assert respond.fixed_reply(question)["agent_used"] == "out_of_scope"


def test_every_reply_carries_the_emergency_line_and_says_what_the_page_says():
    for english, german in help_replies._REPLIES.values():
        assert english.endswith(rules.EMERGENCY_LINE) and german.endswith(help_replies.EMERGENCY_LINE_GERMAN)
    assert help_replies.ISSUES_URL == public_page.ISSUES_URL
    assert "with the personal details the app recognises removed" in public_page.PRIVACY_NOTICE
    assert "Your question, with the personal details the app recognises removed" in help_replies.PRIVACY


@pytest.mark.parametrize("question", (
    "How do I improve my swimming stroke?", "How do I adjust the valve on a bicycle tyre?", "How many strokes in a golf round?",
    "What is a two-stroke engine?", "How do I draw a heart in pencil?", "Which brush stroke is best for painting?",
    "How do I configure sleep mode on my laptop?", "How do I insert a heart emoji?", "What caused the Great Depression?",
    "How do I stroke my cat?", "Which sleeping bag is warmest?", "How do I run a brainstorming session?",
))
def test_another_sense_of_the_areas_words_is_out_of_scope(question):
    assert respond.answer(question)["agent_used"] == "out_of_scope"


@pytest.mark.parametrize("question", (
    "Does swimming help after a stroke?", "Is golf good for people with a pacemaker?", "Does painting help stroke survivors?",
    "Do screens before bed harm sleep?", "Does a computer in the bedroom affect sleep quality?", "Is stroke more common in golf players?",
    "Outcomes after two strokes", "How long do mechanical heart valves last?", "How does the brain control swimming strokes?",
    "Does butterfly valve replacement carry a clot risk?", "Is depression common after a stroke?",
    "What makes the heart beat?", "Do heart attacks happen while swimming?", "Can tremors be treated with ultrasound?",
))
def test_the_medical_sense_stays_in_scope(question):
    assert respond.in_scope(question)


def test_long_texts_are_read_quickly():
    for text in ("what is the " * 700, "valve " * 1300, "do you store my data and " * 300, "draw a heart " * 600, "thanks a lot " * 9):
        start = time.perf_counter()
        help_replies.reply(text), senses.plain(text)
        assert time.perf_counter() - start < 0.5
