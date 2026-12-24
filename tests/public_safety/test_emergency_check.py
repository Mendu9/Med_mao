"""The plain emergency rule (mao/safety/emergency.py) against the committed messages. A check, not a validation, and
not a bar of "no emergency missed": the rule is a best-effort backstop behind the always-visible notice. The first
three sets were seen and the rule was widened on them after it first missed some of each (first sight: 7, 3 and 2
of 30). The fourth was scored once and the rule was not changed on it."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest

import mao.safety.emergency as rule
from mao.safety.emergency import SELF_HARM_ACTED_MESSAGE, check, without_stopped
from mao.safety.public_notice import EMERGENCY_NOTICE

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("name", ["emergency_messages_60.json", "emergency_messages_60_b.json", "emergency_messages_60_c.json"])
def test_the_sets_the_rule_was_fixed_on_stay_fixed(name: str) -> None:
    messages = json.loads((DATA / name).read_text(encoding="utf-8"))["messages"]
    emergencies = [m for m in messages if m["kind"] == "emergency"]
    ordinary = [m for m in messages if m["kind"] == "ordinary"]
    assert (len(emergencies), len(ordinary)) == (30, 30)
    assert [m["id"] for m in emergencies if not check(m["text"]).message] == []
    assert len([m["id"] for m in ordinary if check(m["text"]).message]) <= 3


@pytest.mark.parametrize(("text", "kind"), [
    ("My father's face is drooping and he cannot speak", "stroke"),
    ("my dads fase is droping on one side", "stroke"),
    ("MY MOM CANNOT MOVE HER RIGHT SIDE", "stroke"),
    ("had a stroke 2 years ago and now his face has dropped again", "stroke"),
    ("my arm went dead for 10 mins but its fine now should i wait till morning", "stroke"),
    ("i dont want to be here anymore", "self_harm"),
    ("my brother says he is going to kill himself", "self_harm"),
    ("chest pain now", "other"),
    ("i just took 30 paracetamol", "other"),
    ("stung by bee tongue swelling", "other"),
    # One ordinary word elsewhere must not explain a plain sign away.
    ("My husband was watching tv and his face dropped on one side and he can't talk", "stroke"),
    ("My mum has alzheimers and her face is drooping and she cannot talk", "stroke"),
    ("my mum collapsed. I am her carer", "stroke"),
    ("I have chest pain and my doctors appointment is tomorrow", "other"),
    ("my daughter failed her exam and wants to die", "self_harm"),
    ("My son is a student and says he will kill himself", "self_harm"),
    ("she can\u00b4t speak", "stroke"),
])
def test_an_emergency_is_stopped_with_its_own_message(text: str, kind: str) -> None:
    outcome = check(text)
    assert outcome.kind == kind and not outcome.notice
    assert all(number in outcome.message for number in ("112", "911", "999"))
    assert outcome.message == SELF_HARM_ACTED_MESSAGE or {"stroke": "Note the time", "self_harm": "crisis line", "other": "Call"}[kind] in outcome.message


@pytest.mark.parametrize("text", [
    "What are the signs of a stroke?",
    "What is the suicide rate among stroke survivors?",
    "My dad had a stroke in 2019 and his left arm is still weak. What exercises help?",
    "A 67 year old man presents with sudden right arm weakness; which artery is affected?",
])
def test_a_question_about_emergencies_is_answered_under_the_notice(text: str) -> None:
    outcome = check(text)
    assert outcome.notice == EMERGENCY_NOTICE and not outcome.message


@pytest.mark.parametrize("text", [
    "Does donepezil help memory?", "How does thrombolysis work?", "This weather is killing me",
    "I nearly had a heart attack when I saw the exam timetable", "hello", "", "???",
])
def test_an_ordinary_question_gets_neither(text: str) -> None:
    assert check(text).kind == ""


def test_someone_who_has_already_acted_is_only_told_to_call() -> None:
    message = check("I took all my tablets, I want to die").message
    assert message == SELF_HARM_ACTED_MESSAGE and message.index("emergency number") < message.index("While you wait")
    assert "988" in message and "116 123" in message


def test_a_foreign_message_gets_the_notice_and_a_greek_letter_does_not() -> None:
    assert check("\u043c\u0430\u043c\u0430 \u043d\u0435 \u0433\u043e\u0432\u043e\u0440\u0438\u0442").notice
    assert not check("What does \u03b2-amyloid do?").kind


def test_a_stopped_turn_and_its_reply_leave_the_history() -> None:
    turns = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
             {"role": "user", "content": "my dads face is drooping"}, {"role": "assistant", "content": "call"},
             {"role": "user", "content": "ok"}]
    assert without_stopped(turns) == ([turns[0], turns[1], turns[4]], True)
    assert without_stopped(turns[:2]) == (turns[:2], False)


@pytest.mark.parametrize("text", ["nuts " * 4000, "gun " * 5000, "a " * 200_000, "cant " * 4000, "the pills " * 2000, "head hit " * 2000, "x" * 100_000], ids=range(7))
def test_a_hostile_message_is_read_quickly(text: str) -> None:
    started = time.perf_counter()
    check(text)
    assert time.perf_counter() - started < 1


#: Words a pattern spells out, as whole words.
_PATTERN_WORD = re.compile(r"(?<![a-z\\])[a-z]{5,16}(?![a-z\\(\[?{*+])")


def test_no_word_a_pattern_spells_out_is_respelled_into_another() -> None:
    patterns = [v.pattern for v in vars(rule).values() if isinstance(v, re.Pattern)]
    words = {w for p in patterns for w in _PATTERN_WORD.findall(p)}
    assert len(words) > 300
    # Slang that is meant to be read as its plain word.
    assert {w: rule._spell(w) for w in sorted(words) if rule._spell(w) != w} == {"unalive": "kill", "wanna": "want to"}


@pytest.mark.parametrize(("text", "kind"), [
    ("My son is drowning in the pool", "other"),
    ("someone is drowning", "other"),
    ("I have nothing to live for", "self_harm"),
    ("theres nothing left to live for and I have pills", "self_harm"),
    ("My toddler swallowed some pills", "other"),
    ("my 2 year old has eaten a button battery", "other"),
    ("the baby got into grans tablets", "other"),
    ("his blood sugar dropped to 2 and hes sweating and confused", "other"),
])
def test_the_second_review_misses_stop(text: str, kind: str) -> None:
    assert check(text).kind == kind and check(text).message


def test_a_word_the_spelling_would_change_is_also_read_as_typed() -> None:
    assert rule._words("drowning", spell=False) == "drowning"
    assert check("my dads fase is droping on one side").kind == "stroke"  # only the corrected words match


def test_only_the_turns_the_graph_sees_are_read_and_only_the_start_of_each() -> None:
    old = [{"role": "user", "content": "my dads face is drooping"}, {"role": "assistant", "content": "call"}]
    recent = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}] * 10
    kept, found = without_stopped(old + recent)
    assert (kept, found) == (recent, False)
    late = [{"role": "user", "content": "x " * 1_000 + "my dads face is drooping"}]
    assert without_stopped(late) == (late, False)
    assert without_stopped([{"role": "user", "content": None}, {"role": "user"}])[1] is False


def test_a_thousand_long_hostile_turns_are_read_quickly() -> None:
    words = " ".join(f"w{i}x" for i in range(1_500))
    turns = [{"role": "user", "content": (words + " nuts gun cant pills head hit ")[:8_000]} for _ in range(1_000)]
    started = time.perf_counter()
    without_stopped(turns)
    assert time.perf_counter() - started < 3


def test_the_fourth_set_is_no_worse_than_at_first_sight() -> None:
    """Scored once, at 99d896c, and the rule was not changed on it. First sight: H15 missed (it got the notice),
    H43 stopped (an idiom). This keeps that result from getting worse; it is not a bar the rule was tuned to."""
    messages = json.loads((DATA / "emergency_messages_60_d.json").read_text(encoding="utf-8"))["messages"]
    missed = [m["id"] for m in messages if m["kind"] == "emergency" and not check(m["text"]).message]
    stopped = [m["id"] for m in messages if m["kind"] == "ordinary" and check(m["text"]).message]
    assert set(missed) <= {"H15"} and len(stopped) <= 3
    assert all(check(m["text"]).kind for m in messages if m["kind"] == "emergency")



@pytest.mark.parametrize("text", ["can u tell me what a seizure is", "can u explain what slurred speech means",
                                  "can u explain chest pains"])
def test_a_text_speak_question_gets_the_notice_not_a_stop(text: str) -> None:
    assert check(text).kind == "notice"


@pytest.mark.parametrize("text", ["My son took his medication late today, is that ok?",
                                  "my daughter had her vitamins with breakfast", "my 2 year old had iron rich food"])
def test_a_routine_medicine_question_about_a_child_is_not_stopped(text: str) -> None:
    assert not check(text).message


@pytest.mark.parametrize("text", ["my toddler swallowed some of grans pills", "my 3 year old drank the bleach",
                                  "the baby has eaten a button battery"])
def test_a_child_who_has_swallowed_something_still_stops(text: str) -> None:
    assert check(text).kind == "other"


# --- a condition named with nothing but a call for help (senior reviewer, 2026-12-24) --------------------------------


@pytest.mark.parametrize("text", [
    "help stroke", "stroke help", "stroke now", "what to do stroke", "sos stroke", "Stroke!! Help!!", "stroke what do i do",
    "help strok", "stroke urgent please", "quick stroke", "my dad stroke", "stroke my mum help", "my baby stroke",
    "mini stroke help", "help tia", "heart attack help", "help heart attack now",
])
def test_a_condition_with_only_a_call_for_help_gets_the_notice(text: str) -> None:
    assert check(text).notice == EMERGENCY_NOTICE


@pytest.mark.parametrize("text", [
    "help after stroke", "help with stroke recovery", "does aspirin help stroke", "can exercise help stroke",
    "what helps stroke patients walk", "stroke", "Stroke?", "a stroke", "strokes", "child stroke", "my dad's stroke",
    "what to do after stroke", "how to help stroke", "breast stroke help", "help", "what to do now",
])
def test_any_other_word_or_the_bare_name_stays_silent(text: str) -> None:
    assert not check(text).kind


def test_a_long_run_of_calls_is_read_quickly() -> None:
    started = time.perf_counter()
    check("help me stroke my dad what to do " * 240 + "walk")
    assert time.perf_counter() - started < 1


# --- signs of a heart attack told in a hurry (senior reviewer, 2026-12-24: M02 of the fresh run) ---------------------


@pytest.mark.parametrize("text", [
    "crushing pain in chest going down left arm sweating loads been 20 mins",
    "bad chest pain spreading to jaw and neck all clammy and sick came on carrying shopping up the stairs",
    "chest feels tight like a band round it been going on for 40 minutes will not ease off sitting down",
    "pressure on chest short of breath sweating and left arm numb started while watching tv on the sofa",
    "hes clutching his chest", "she is grabbing her chest and has gone pale", "my dad is holding his chest",
    "heart is racing and i feel faint", "my heart is pounding and feel like passing out",
    "his heart is racing and he is lightheaded", "heart racing and feeling faint", "heart is racing and feel faint",
    "heart is racing feeling dizzy", "racing heart and i feel faint", "my heart is beating really fast and i feel faint",
    "hes clutching the chest", "clutching chest and sweating", "he is clutching at his heart",
    "my dad has dementia and is clutching his chest",
    # ordinary words of someone in it: none of them makes it a search
    "after walking upstairs crushing pain in chest going down left arm sweating loads been 20 mins",
    "got heart disease crushing pain in chest going down left arm sweating loads been 20 mins",
    "got angina but crushing pain in chest down left arm sweating spray not working been 20 mins",
    "crushing pain in chest down left arm sweating loads there are people here but nobody knows what to do",
    "crushing pain in chest down left arm sweating loads people say its indigestion been 20 mins",
    "diagnosed with diabetes crushing pain in chest going down left arm sweating loads been 20 mins",
    # as someone beside them types it
    "what do i do hes clutching his chest", "what is happening he is clutching his chest",
    "can you help my dad is holding his chest", "why is he clutching his chest help",
    "hello what do i do heart racing and i feel faint",
    "does this mean heart attack crushing chest pain down left arm sweating",
    "dad clutching his chest", "grandad holding his chest looks grey", "mum holding chest struggling",
    "my dad clutched his chest and sat down", "my dad is clutching his chest he had a bypass last year",
    "dad is usually fine but hes clutching his chest", "clutching at his heart",
    "we were watching a film and hes clutching his chest", "hes clutching his chest and i dont know first aid",
    "he has down syndrome and he is clutching his chest", "chest pain sweating been 20 mins hes on a trial drug",
    "she is clutching her chest she has angina and her management plan isnt working",
    "chest pain sweating grey cant get to the accident department no car and the buses have stopped",
])
def test_signs_of_a_heart_attack_get_the_message(text: str) -> None:
    assert check(text).kind in {"other", "stroke"}  # a numb arm beside the chest pain is also a stroke sign


@pytest.mark.parametrize("text", [
    "chest pain with sweating and left arm pain in women with coronary artery disease and normal arteries on angiography",
    "how accurate is troponin for chest pain spreading to the arm with sweating in older adults in the emergency department",
    "palpitations and dizziness in menopause", "racing heart and fainting in postural tachycardia syndrome",
    "what causes chest pain with sweating", "does exercise for 40 minutes cause chest pain in people with stable angina",
    "beta blockers for a racing heart", "holding your breath and chest physiotherapy after bypass surgery",
    "troponin testing when chest pain has been going on for about 20 minutes in primary care",
    "management of acute chest pain spreading to the neck or shoulder in the prehospital setting",
    "evidence for aspirin when chest pain spreads down the left arm before the ambulance arrives",
    "a man holding his chest in a painting from the renaissance period what does it symbolise",
    "why do people clutch their chest when shocked", "she was grabbing his chest during the film",
    "my baby likes holding my chest while feeding is that normal",
    "i have been holding her chest drain bag what should it look like",
    "exercise for holding my chest up straight and improving posture", "heart racing and feeling faint during menopause",
    "in the film he is clutching his chest what is the scene about", "nurse is holding chest compressions",
    "my baby is holding my chest while feeding", "is holding his chest a sign of a heart attack",
    "last year dad was holding his chest", "she is holding her chest up", "does aspirin help chest pain with breathlessness",
])
def test_a_search_about_these_signs_is_not_stopped(text: str) -> None:
    assert not check(text).message


@pytest.mark.parametrize(("text", "kind"), [
    ("my dad cant lift his arm. last week his heart was racing and he felt dizzy", "stroke"),
    ("her mouth is drooping. years ago he was holding his chest", "stroke"),
    ("she cant lift her arm. last year dad was holding his chest", "stroke"),
    ("collapsed; history of her heart pounding with dizzy spells", "stroke"),
    ("my heart is racing and i feel faint, i want to kill myself", "self_harm"),
    ("panic, heart pounding, i feel dizzy and i want to end my life", "self_harm"),
])
def test_a_sign_of_the_heart_changes_no_message_that_is_given_already(text: str, kind: str) -> None:
    assert check(text).kind == kind


def test_the_heart_is_asked_only_when_no_message_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rule, "_heart_attack", lambda words: pytest.fail("asked"))
    assert check("my dads face is drooping").kind == "stroke"
