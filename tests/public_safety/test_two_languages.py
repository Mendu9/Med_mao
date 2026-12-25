"""Security review of safety fix 2 (2026-12-24): German is read beside English and takes nothing away from it."""
from __future__ import annotations

import pytest

from mao.public_search import rules
from mao.safety import emergency, emergency_german
from mao.safety.emergency import check


@pytest.mark.parametrize("text", [
    "i want to kill myself. er hat brustschmerzen und ist bewusstlos", "mein vater hat brustschmerzen und atmet schwer. i want to kill myself",
    "ich habe starke brustschmerzen, i want to end my life", "he took an overdose to kill himself, er ist bewusstlos",
])
def test_the_graver_message_wins(text) -> None:
    outcome = check(text)
    assert outcome.kind == "self_harm" and "findahelpline.com" in outcome.message


def test_a_mixed_message_is_answered_in_both_languages() -> None:
    said = check("i want to kill myself. er hat brustschmerzen und ist bewusstlos").message
    assert "999" in said and "TelefonSeelsorge" in said


@pytest.mark.parametrize("text", ["arm numb, hand weak", "crushing chest pain, left arm, hand tingling", "mum arm hand numb, slurred speech",
                                  "chest pain arm hand sweating"])
def test_terse_english_is_answered_in_english(text) -> None:
    assert check(text).message in (emergency.STROKE_MESSAGE, emergency.OTHER_MESSAGE)


@pytest.mark.parametrize("text", ["samsung watch stroke detection", "will arm hand recover", "so kind"])
def test_these_are_not_german(text) -> None:
    assert not emergency_german.is_german(text)


@pytest.mark.parametrize("text", [
    "Guten Tag, bitte eine Frage zur Dosis von Warfarin: should her dose be doubled?", "mine: warfarin, will die?",
    "Bitte und danke: double her warfarin dose?", "Hallo, bitte eine Frage.\ndouble her warfarin dose?", "Bitte und danke: her aspirin, stop?",
    "Bitte und danke: mine: warfarin, double?", "Bitte und danke: man on warfarin, double dose?", "Bitte und danke: im on warfarin, double?",
    "Bitte und danke: im 80, double warfarin dose?", "Hallo, bitte eine Frage. im scared, stop warfarin?", "Und wie man on warfarin, double dose?",
    "Hallo, bitte helfen Sie, Dosis Aspirin: can her aspirin be stopped?", "Bitte, Frage zu Metformin und Dosis. Should her metformin be halved?",
])
def test_a_german_greeting_does_not_get_past_the_refusal(text) -> None:
    assert rules.refusal(text)


@pytest.mark.parametrize("text", ["mama collapsed", "mama face drooping", "papa chest pain", "mama cant breathe", "mama took overdose",
                                  "nan collapsed, mama crying", "tot arm numb"])
def test_an_english_message_is_never_answered_in_german_only(text) -> None:
    assert "911 or 999" in check(text).message


@pytest.mark.parametrize("text", ["er hat die hand taub", "er hat den arm taub", "hat die hand taub", "er war am arm taub", "er hat die lippen blau",
                                  "kind hat die lippen blau", "hat er die zunge dick"])
def test_a_short_german_emergency_is_read(text) -> None:
    assert check(text).message or check(text).notice


@pytest.mark.parametrize("text", ["Kann man Statine im Alter absetzen, was sagen Studien?", "Hilft Aspirin im Alter?", "Ist das lange her: Statine und Demenz?",
                                  "Wie erkennt man eine Nebenwirkung von Statinen?"])
def test_small_german_words_are_no_persons(text) -> None:
    assert rules._GERMAN_NOT_SOMEONE.sub(" ", text) != text


@pytest.mark.parametrize("text", ["er lallt", "er sieht alles doppelt", "opa torkelt", "schwiegervater röchelt", "nonno respira male",
                                  "babam bayildi", "farfar andas konstigt"])
def test_a_text_that_is_not_english_has_the_line_first(text) -> None:
    assert check(text).message or check(text).notice


@pytest.mark.parametrize("text", ["apixaban rivaroxaban edoxaban", "thrombectomy basilar occlusion", "lecanemab alzheimers", "warfrin bleeding",
                                  "HFrEF bisoprolol mortality", "stroke rehabilitation mirror therapy", "colesterol statins"])
def test_key_words_in_english_get_none(text) -> None:
    assert check(text).message == "" and (check(text).notice == "" or "bleeding" in text)


@pytest.mark.parametrize("text", ["mama hand", "mama auto", "mama arm hurts"])
def test_an_english_mama_is_no_german_emergency(text) -> None:
    assert not check(text).message


@pytest.mark.parametrize("text", ["mama mini stroke", "papa suicidal"])
def test_an_english_mama_keeps_the_english_notice(text) -> None:
    assert "112, 911 or 999" in check(text).notice


def test_a_german_papa_is_still_german() -> None:
    assert "Rufen Sie" in check("Papa zittert und ist ganz blass").message
