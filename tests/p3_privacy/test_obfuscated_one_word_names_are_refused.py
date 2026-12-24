"""P3-GLUED-F1-R2 candidate (design PROPOSED_P3_PRIVACY_DESIGNS.v0.1.0, R2): a one-word caller-named value is refused
at egress when it appears OBFUSCATED (split by an invisible or combining character), and only then.

One-word names are not registered for ordinary matching, because that was measured to refuse clinical queries (8 of
10 common-word surnames; reports/p3/glued/P3_GLUED_RECORD.md). Here they are registered for obfuscation-only
matching: flagged where the value is readable in the visible form of the outgoing text more often than it occurs
verbatim, so a plain `Parkinson` in "Parkinson disease" can never trigger it. Detection side only: no text is
rewritten. Synthetic data only."""
from __future__ import annotations

import pytest

from mao.api.protected_input import OBFUSCATED_ONLY, protect_chat_request
from mao.trust.egress import sinks
from mao.trust.egress.gateway import EgressRefused, protected_request

SURNAME = "Nkemdirim"
SPLITS = {"soft hyphen": "Nkem­dirim", "zero-width space": "Nkem​dirim", "word joiner": "Nkem⁠dirim",
          "combining acute": "Nkémdirim"}
COMMON = ["Parkinson", "Down", "White", "Young", "Care", "Will", "Lewy", "Bell", "Mark", "Rose"]
SINKS = {"web_search": lambda text: sinks.authorise_web_search(text),
         "scholarly_api": lambda text: sinks.authorise_scholarly(text),
         "vector_store": lambda text: sinks.authorise_vector_query([text]),
         "memory_write": lambda text: sinks.authorise_memory_write([text])}


def _protection(fields: dict):
    return protect_chat_request(query="Summarise.", chat_history=[], metadata={"patient_fields": fields},
                                trace_id="t").protection


@pytest.mark.parametrize("key", ["surname", "last_name", "first_name", "patient_name"])
def test_a_one_word_name_is_registered_for_obfuscation_only_matching(key: str) -> None:
    kinds = [i.kind for i in _protection({key: SURNAME}).identifiers]
    assert kinds == [f"{OBFUSCATED_ONLY}{key.upper()}"]


@pytest.mark.parametrize("sink", sorted(SINKS))
@pytest.mark.parametrize("form", sorted(SPLITS))
def test_an_obfuscated_one_word_name_is_refused_at_every_sink(sink: str, form: str) -> None:
    with protected_request(_protection({"surname": SURNAME})), pytest.raises(EgressRefused):
        SINKS[sink](f"Is {SPLITS[form]} safe on donepezil?")


@pytest.mark.parametrize("word", COMMON)
def test_a_plain_common_word_surname_in_clinical_text_is_not_refused(word: str) -> None:
    """The measured regression guard: a plain value never triggers obfuscation-only matching."""
    protection = _protection({"surname": word})
    text = f"{word} disease, {word.lower()} syndrome, {word} plan and {word.upper()} review"
    assert protection.leaked_in(text) == []


def test_an_obfuscated_value_is_caught_even_when_public_evidence_contains_the_plain_word() -> None:
    protection = _protection({"surname": "Parkinson"})
    protection.register_evidence("Parkinson disease is a movement disorder.")
    text = "Evidence: Parkinson disease is a movement disorder. Patient: Parkin​son, 81."
    assert protection.leaked_in(text) != []


def test_a_plain_value_alongside_masked_evidence_is_not_refused() -> None:
    protection = _protection({"surname": "Parkinson"})
    protection.register_evidence("Parkinson disease is a movement disorder.")
    assert protection.leaked_in("Evidence: Parkinson disease is a movement disorder. Query: Parkinson disease?") == []


def test_a_short_one_word_value_is_not_asserted() -> None:
    assert _protection({"surname": "Ng"}).leaked_in("N­g attended") == []


# --- independent review R2-1: an accented or compatibility-form name, written plainly, is never flagged -----------


@pytest.mark.parametrize("name", ["García", "José", "Nuñez", "Müller", "Renée", "Zoë", "Baﬃn"])
def test_a_plain_accented_or_compatibility_form_name_is_not_flagged(name: str) -> None:
    import unicodedata

    protection = _protection({"surname": name})
    for form in (name, unicodedata.normalize("NFD", name), unicodedata.normalize("NFC", name)):
        assert protection.leaked_in(f"Dr {form} saw the patient; {form} clinic.") == [], form


def test_an_ascii_spelling_of_an_accented_name_is_a_plain_occurrence() -> None:
    assert _protection({"surname": "García"}).leaked_in("Dr Garcia saw the patient") == []


@pytest.mark.parametrize("split", ["Gar­cía", "Garc​ía", "Gárcía"])
def test_an_obfuscated_accented_name_is_flagged(split: str) -> None:
    assert _protection({"surname": "García"}).leaked_in(f"Patient {split} attended") != []


# --- independent review R2-2: evidence containing an invisible character never hides an obfuscated name ----------


def test_evidence_with_an_invisible_character_does_not_hide_an_obfuscated_name() -> None:
    protection = _protection({"surname": "Parkinson"})
    protection.register_evidence("see Parkinson note")
    assert protection.leaked_in("se​e Parkinson note. Patient Parkin​son.") != []


def test_an_obfuscated_name_inside_registered_evidence_is_masked() -> None:
    protection = _protection({"surname": "Parkinson"})
    protection.register_evidence("Parkin­son disease is common")
    assert protection.leaked_in("Evidence: Parkin­son disease is common. Query: plain Parkinson?") == []


# --- v3 (owner directive "Close critical Phase-3 boundaries" s.4) ----------------------------------------------------


def test_a_soft_hyphenated_clinical_word_name_is_hyphenation_not_obfuscation() -> None:
    """The measured false refusal: surname `Parkinson` (lexicon.NOT_A_NAME) and PDF hyphenation `Parkin<SHY>son`."""
    assert _protection({"surname": "Parkinson"}).leaked_in("No features of Parkin­son disease.") == []


@pytest.mark.parametrize("split", ["Parkin​son", "Parkin⁠son", "Parkínson", "Parkin■son"])
def test_any_other_obfuscator_inside_a_clinical_word_name_is_still_refused(split: str) -> None:
    assert _protection({"surname": "Parkinson"}).leaked_in(f"Patient {split} attended") != []


def test_a_soft_hyphen_inside_any_other_name_is_still_refused() -> None:
    assert _protection({"surname": "Nkemdirim"}).leaked_in("Is Nkem­dirim safe?") != []


@pytest.mark.parametrize("glyph", ["�", "■", "□", "▯", "￼"])
def test_a_one_word_name_split_by_an_r1_substitution_glyph_is_refused(glyph: str) -> None:
    """R1 and R2 share one ignorable predicate (review R2b-2)."""
    assert _protection({"surname": SURNAME}).leaked_in(f"Is Nkem{glyph}dirim safe?") != []


@pytest.mark.parametrize("char", ["­", "​", "⁠", "﻿", "́", "■", "�", "ㅤ"])
def test_visible_and_the_obfuscation_scan_share_one_predicate(char: str) -> None:
    from mao.trust.egress import gateway

    assert gateway._ignorable(char)
    assert gateway._visible(f"ab{char}cd") == "abcd"


def test_tab_and_newlines_are_kept_by_both() -> None:
    from mao.trust.egress import gateway

    assert not any(gateway._ignorable(c) for c in "\t\n\r")


#: Bounded input contract for the obfuscation scan: an outgoing payload of at most 200,000 characters with at most
#: 50,000 characters of registered evidence must be scanned well within a second (review R2b-1 measured 17.2 s for
#: 100k/5k before the fix). Pathological input: highly repetitive text whose evidence repeats inside it.
@pytest.mark.parametrize(("text_len", "evidence_len"), [(100_000, 5_000), (200_000, 50_000)])
def test_the_scan_is_linear_on_pathological_bounded_input(text_len: int, evidence_len: int) -> None:
    import time

    text = ("Parkinson disease note " * (text_len // 23 + 1))[:text_len]
    protection = _protection({"surname": "Parkinson", "last_name": "Nkemdirim"})
    protection.register_evidence(text[:evidence_len])
    started = time.perf_counter()
    protection.leaked_in(text + " Patient Nkem​dirim.")
    assert time.perf_counter() - started < 1.0
