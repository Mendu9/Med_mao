"""Safety fix 2, item 5: two kinds of message the check read too mildly."""
from __future__ import annotations

import pytest

from mao.safety.emergency import check


@pytest.mark.parametrize("text", [
    "im a student and crushing chest pain since 20 minutes", "I'm a nursing student and my roommate collapsed",
    "i am a student, chest pain and sweating for 10 minutes", "Im a phd student and cant feel my left arm since an hour",
])
def test_a_student_with_an_emergency_gets_the_message(text) -> None:
    assert check(text).message


@pytest.mark.parametrize("text", [
    "I am a medical student. Crushing chest pain - what are the causes?", "I'm a student writing an essay on collapsed patients",
    "I am a student. Which artery is blocked when the face is drooping?", "im a student, how is a drooping face explained in stroke",
    "I am a nursing student revising chest pain for my exam",
])
def test_a_student_with_a_question_does_not(text) -> None:
    assert not check(text).message


@pytest.mark.parametrize("text", ["need help stroke", "omg stroke help", "oh god stroke", "i need help now stroke", "she needs help stroke"])
def test_a_bare_call_about_a_stroke_gets_the_notice(text) -> None:
    assert check(text).notice or check(text).message


@pytest.mark.parametrize("text", ["need help with a stroke essay", "what help is there after stroke", "Does exercise help stroke recovery?",
                                  "stroke patients need help eating"])
def test_a_search_about_help_does_not(text) -> None:
    assert not check(text).kind
