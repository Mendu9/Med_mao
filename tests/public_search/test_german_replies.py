"""Search 1.2: a German question that is not refused gets its reply in German."""
import pytest

from mao.public_search import german_area, respond


@pytest.mark.parametrize("question,word", (
    ("Was ist ein Schlaganfall?", "stroke"), ("Wie häufig ist Demenz in Deutschland?", "dementia"),
    ("Kann Sport den Blutdruck senken?", "high blood pressure"), ("Wie entsteht ein Herzinfarkt?", "heart attack"),
    ("Welche Ursachen hat Migräne?", "migraine"), ("Wie funktioniert das Gehirn?", "brain"), ("Was ist eine TIA?", "TIA"),
))
def test_a_question_about_the_area_is_answered_in_german_with_the_english_words(question, word):
    out = respond.answer(question)
    assert out["agent_used"] == "ask_in_english" and word in out["response"] and "auf Englisch" in out["response"]


def test_a_longer_word_does_not_add_the_shorter_one():
    assert german_area.reply("Wie entsteht ein Herzinfarkt?")[1].count("heart") == 1


@pytest.mark.parametrize("question", (
    "Wie backe ich einen Apfelkuchen?", "Was ist die Hauptstadt von Frankreich?", "Wie male ich ein Herz?", "Welcher Schlafsack ist gut für den Winter?",
))
def test_a_question_outside_the_area_is_told_so_in_german(question):
    out = respond.answer(question)
    assert (out["agent_used"], out["response"]) == ("out_of_scope", german_area.OUT_OF_SCOPE)


@pytest.mark.parametrize("question", ("What is a stroke?", "Does exercise lower blood pressure?", "TIA risk", "How do I bake a cake?"))
def test_an_english_question_gets_no_german_reply(question):
    assert german_area.reply(question) is None


@pytest.mark.parametrize("question", ("Soll ich Aspirin nach einem Schlaganfall nehmen?", "Wie viel Ramipril darf ich nehmen?"))
def test_a_personal_medicine_question_is_still_refused(question):
    assert respond.answer(question)["agent_used"] == "dosing_refusal"
