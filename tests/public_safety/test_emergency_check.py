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
