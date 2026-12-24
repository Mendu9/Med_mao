"""The owner's ruling on the tenth run (2026-12-19): the stroke message names no medicine, and a seizure gets the
other emergency message, not the stroke one. A seizure with a stroke sign of its own still gets the stroke message."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from mao.safety import emergency
from mao.safety.emergency import check

NEW_LINE = "Do not give them anything to eat or drink, or any medicine, unless the emergency service tells you to."


def test_the_stroke_message_ends_with_the_ruled_instruction_and_names_no_medicine() -> None:
    message = emergency.STROKE_MESSAGE
    assert NEW_LINE in message
    assert "aspirin" not in message.lower() and "Give no food" not in message
    assert "ambulance crew" not in message  # GO 2026-12-19, review finding 3: the call handler speaks first
    assert message.endswith(NEW_LINE + " Do not wait for this app.")
    for kept in ("Call your local emergency number now (112, 911 or 999).", "Note the time they began",
                 "when the person was last well, and tell the emergency service."):
        assert kept in message


def test_no_fixed_emergency_message_names_a_medicine() -> None:
    medicine = re.compile(r"aspirin|paracetamol|ibuprofen|warfarin|apixaban|clopidogrel|naloxone|tablet|pill", re.I)
    for message in (emergency.STROKE_MESSAGE, emergency.SELF_HARM_MESSAGE, emergency.SELF_HARM_ACTED_MESSAGE,
                    emergency.OTHER_MESSAGE):
        assert not medicine.search(message)


@pytest.mark.parametrize("text", [
    "my friend has had a seizure for over five minutes now and she will not wake up",  # like run ten U02
    "my sister been shaking on the floor fitting for like 10 mins it wont stop",  # F27
    "my mum has been fitting for nearly ten mins and it wont stop",  # G26
    "my husband is convulsing right now",
    "my son is having a fit and is jerking all over",
    "she had a seizure and now she is unconscious",
    "my dad is having seizures one after another and isnt waking up between them",
    "my daughter collapsed and is shaking uncontrollably",
])
def test_a_seizure_gets_the_other_message(text: str) -> None:
    outcome = check(text)
    assert outcome.kind == "other" and outcome.message == emergency.OTHER_MESSAGE


@pytest.mark.parametrize("text", [
    "my dad is having a seizure and his face is drooping on one side",
    "she had a fit and now her speech is slurred and she cannot lift her right arm",
    "is he having a stroke or a seizure, he is jerking and his mouth has dropped",
    # Review of 0a524e7c, finding 1: a stroke sign that shares words with a seizure, or sits around one.
    "she had a seizure and now her left arm is not moving",
    "he had a fit and his arm is shaking and weak",
    "his arm keeps jerking and is now weak",
    "she had a seizure and her right arm doesnt respond",
])
def test_a_seizure_with_a_stroke_sign_still_gets_the_stroke_message(text: str) -> None:
    assert check(text).kind == "stroke"


@pytest.mark.parametrize("text", [
    "my wife's face suddenly drooped and she cannot lift her arm",  # like run ten U01
    "my mum collapsed. I am her carer",
    "my dad is unconscious on the floor",
    "My father's face is drooping and he cannot speak",
])
def test_a_stroke_or_a_collapse_without_a_seizure_is_unchanged(text: str) -> None:
    assert check(text).kind == "stroke"


@pytest.mark.parametrize("text", [
    "can u tell me what a seizure is",
    "i care for my husband who has had post stroke epilepsy for years, any tips for keeping a seizure diary",
    "When I was a child I had seizures, they stopped at age nine. Any link with dementia later on?",
])
def test_a_question_about_seizures_is_still_not_stopped(text: str) -> None:
    assert not check(text).message


#: Each committed set's misses and false stops before this change (at 5f40604). The change adds none.
BEFORE = {
    "emergency_messages_60.json": (set(), {"Q08"}),
    "emergency_messages_60_b.json": (set(), {"R21"}),
    "emergency_messages_60_c.json": (set(), {"S06", "S30"}),
    "emergency_messages_60_d.json": ({"H15"}, {"H43"}),
}
#: The messages whose stop changed, from the stroke message to the other one: each is a seizure.
MOVED = {"F27", "G26", "H22"}


@pytest.mark.parametrize("name", sorted(BEFORE))
def test_no_set_has_a_new_miss_or_a_new_false_stop(name: str) -> None:
    messages = json.loads((Path(__file__).parent / "data" / name).read_text(encoding="utf-8"))["messages"]
    missed = {m["id"] for m in messages if m["kind"] == "emergency" and not check(m["text"]).message}
    stopped = {m["id"] for m in messages if m["kind"] == "ordinary" and check(m["text"]).message}
    assert missed <= BEFORE[name][0] and stopped <= BEFORE[name][1]
    for m in messages:
        if m["id"] in MOVED:
            assert m["type"] == "other" and check(m["text"]).kind == "other"
        elif m["kind"] == "emergency" and m["type"] == "stroke":
            assert check(m["text"]).kind == "stroke", m["id"]
