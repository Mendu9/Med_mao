"""F0 normalisation and the NAME grammar (contract s.4), beyond the gold: each test here exists to fail against a
specific wrong implementation that the frozen probes alone might let through.

    casefold, not lower()        ß, ς and the ﬁ ligature fold under casefold and not under lower
    NFC inside (before casefold) a non-canonically ordered sequence composes differently if NFC is skipped first
    NFC outside (after casefold) casefold(U+01F0) is decomposed; only the outer NFC recomposes it
    ASCII-only digits            U+0661, U+00B2 and U+FF11 satisfy str.isdigit() and are not digits here
    split(), not split(" ")      tab, NBSP, em space, ideographic space, NEL and newline all separate words
"""
from __future__ import annotations

import unicodedata

import pytest

from tests.applicability import harness as H


def _N(value: str) -> str:
    from mao.applicability.normalise import N

    return N(value)


def _is_name(value: str) -> bool:
    from mao.applicability.normalise import is_name

    return is_name(value)


# ---- casefold, not lower() -------------------------------------------------------------------------------------

@pytest.mark.parametrize(("left", "right"), [
    ("synintent_STRASSE", "synintent_straße"),
    ("synintent_σ", "synintent_ς"),           # final sigma folds to sigma
    ("synintent_fix", "synintent_ﬁx"),        # U+FB01 LATIN SMALL LIGATURE FI folds to "fi"
])
def test_casefold_not_lower(left: str, right: str) -> None:
    assert _N(left) == _N(right)


def test_casefold_keeps_full_width_letters_distinct() -> None:
    assert _N("ｓｙｎｉｎｔｅｎｔ_ａ") != _N("synintent_a")


# ---- NFC inside and outside ----------------------------------------------------------------------------------

def test_nfc_is_applied_before_casefold() -> None:
    # alpha + U+0345 (ccc 240) + U+0301 (ccc 230) is not canonically ordered: NFC first gives U+1FB4, whose casefold
    # is U+03AC U+03B9. Casefolding first turns U+0345 into U+03B9 and composes the acute onto the iota instead.
    decomposed = "synintent_ᾴ"
    composed = "synintent_ᾴ"
    assert _N(decomposed) == _N(composed) == "synintent_άι"


def test_nfc_is_applied_after_casefold() -> None:
    # casefold(U+01F0) is U+006A U+030C; F0's outer NFC recomposes it to U+01F0
    assert _N("synintent_ǰ") == "synintent_ǰ"
    assert _N("SYNINTENT_J̌") == "synintent_ǰ"
    assert _is_name("synintent_ǰ")


@pytest.mark.parametrize("value", ["SYNINTENT_Å", "synintent_Å", "Syncase_Straße", "Å", "ǅ"])
def test_the_result_is_always_nfc(value: str) -> None:
    assert unicodedata.is_normalized("NFC", _N(value))


def test_nfc_is_not_nfkc() -> None:
    assert _N("synintent_①") == "synintent_①"
    assert _N("synintent_ﬃ") == "synintent_ffi"   # by casefold, not by compatibility mapping


# ---- ASCII-only digits -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["synintent_١", "synintent_²", "synintent_１", "synintent_๓"])
def test_a_non_ascii_digit_is_not_a_digit(value: str) -> None:
    assert not _is_name(_N(value))


@pytest.mark.parametrize("value", ["synintent_0", "synintent_v9", "syn2intent", "a1-b2_c3'"])
def test_an_ascii_digit_inside_a_word_is_a_digit(value: str) -> None:
    assert _is_name(_N(value))


def test_a_word_may_not_lead_with_a_digit() -> None:
    assert not _is_name("1synintent")


# ---- split(), not split(" ") ----------------------------------------------------------------------------------

@pytest.mark.parametrize("separator", ["\t", " ", " ", "　", "\x85", "\n", "   ", " \t  "])
def test_whitespace_is_split_as_str_split_does(separator: str) -> None:
    assert _N(f"synintent_a{separator}synintent_b") == "synintent_a synintent_b"


def test_leading_and_trailing_whitespace_is_dropped() -> None:
    assert _N("  synintent_a\t") == "synintent_a"


def test_a_zero_width_space_is_not_whitespace() -> None:
    assert _N("synintent_a​synintent_b") == "synintent_a​synintent_b"
    assert not _is_name(_N("synintent_a​synintent_b"))


# ---- the rest of the grammar ----------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    "ésynintent", "synintent_o'neil", "synintent-x", "synintentʰ", "日本", "andrew", "mgx", "dailyx",
    "synintent_w1 synintent_w2", "start donepezil",
])
def test_names(value: str) -> None:
    assert _is_name(_N(value))


@pytest.mark.parametrize("value", [
    "", "-synintent", "_synintent", "'synintent", "synintent,", "synintent/x", "synintent+x", "synintent(x)",
    "synintent;", "synintent:", "a and b", "a with b", "a plus b", "a or b", "x 5 mg", "x mg", "x g", "x iu",
    "x od", "x prn", "x once daily", "x twice daily", "x weekly", "synintent_q́", "synintent_ा",
    "synintent.x", "5",
])
def test_not_names(value: str) -> None:
    assert not _is_name(_N(value))


def test_a_combining_mark_that_nfc_composes_is_part_of_a_letter() -> None:
    assert _is_name(_N("synintent_é"))


# ---- the same properties, through assess --------------------------------------------------------------------

def _base_probe() -> dict:
    return H.probes()["families"]["A"][0]


def _assess_with(intent_values: tuple[str, ...], study_values: tuple[str, ...]):
    from mao.applicability import ResearchIntent, assess

    probe = _base_probe()
    raw_case, raw_profile, _, ref = H.inputs_of(probe)
    profile = H.build_profile({**raw_profile, "interventions": {"value": list(study_values), "provenance": "curated"}})
    return assess(H.build_case(raw_case), profile,
                  ResearchIntent(interventions=intent_values, provenance="caller_structured"), evidence_ref=ref)


@pytest.mark.parametrize(("intent", "study"), [
    ("synintent_ﬁx", "synintent_fix"),
    ("synintent_ᾴ", "synintent_ᾴ"),
    ("SYNINTENT_J̌", "synintent_ǰ"),
    ("synintent_a　synintent_b", "synintent_a synintent_b"),
    ("synintent_a\tsynintent_b", "synintent_a synintent_b"),
])
def test_alignment_uses_f0(intent: str, study: str) -> None:
    assert _assess_with((intent,), (study,)).question_alignment == "aligned"


@pytest.mark.parametrize("intent", ["synintent_²", "synintent_１", "synintent_a​b", "synintent_q́"])
def test_an_intent_outside_the_grammar_is_a_typed_error(intent: str) -> None:
    from mao.applicability import ApplicabilityInputError

    with pytest.raises(ApplicabilityInputError):
        _assess_with((intent,), ("synintent_base",))


def test_the_64_character_limit_is_counted_after_f0() -> None:
    padded = "  " + "synintent_" + "z" * 54 + "\t"          # 64 characters once trimmed
    assert _assess_with((padded,), ("synintent_" + "z" * 54,)).question_alignment == "aligned"


def test_the_four_word_limit_is_counted_after_f0() -> None:
    four = "synintent_w1 synintent_w2\tsynintent_w3   synintent_w4"
    assert _assess_with((four,), ("synintent_w1 synintent_w2 synintent_w3 synintent_w4",)).question_alignment \
        == "aligned"
