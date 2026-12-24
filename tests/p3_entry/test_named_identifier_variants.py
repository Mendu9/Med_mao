"""Phase-3 entry E1 (ADV-P2-11) and E2 (ADV-P2-12): caller-named identifiers are removed and asserted whatever their
case or spacing, and common identifier keys are recognised as identifiers.

Strictly additive to the Phase-1 boundary: the exact-substring removal is unchanged; variants are matched only on word
boundaries (a named `Al` never touches `renal`); token-wise kinds (DOB, MRN, ... parts) keep exact matching in the
egress assertion, so the AR-P2-11 refusal exposure does not grow."""
from __future__ import annotations

import pytest

from mao.trust.classes import InputChannel
from mao.trust.egress.gateway import PrivateIdentifier, RequestProtection, protected_request
from mao.trust.handoff import schema
from mao.trust.inputs.boundary import _IDENTIFYING_FIELDS, _STRUCTURED_PLACEHOLDER, _is_identifying, protect_channel

NAME = "Harold Nkemdirim"


def _protected(text: str, structured: dict[str, str]) -> tuple[str, RequestProtection]:
    protection = RequestProtection()
    with protected_request(protection):
        out = protect_channel(text, InputChannel.REPORT, refuse_ambiguity=False, structured=structured)
    return out.text, protection


# --- E1: removal ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["HAROLD NKEMDIRIM", "harold nkemdirim", "Harold  Nkemdirim", "Harold\nNkemdirim",
                                     "harold\tNKEMDIRIM"])
def test_a_named_identifier_is_removed_in_any_case_or_spacing(variant: str) -> None:
    text, _ = _protected(f"Lives alone. Seen with {variant} today.", {"patient_name": NAME})
    assert "nkemdirim" not in text.lower() and "harold" not in text.lower()
    assert "[NAME]" in text


def test_the_exact_form_is_still_removed() -> None:
    text, _ = _protected(f"Seen with {NAME} today.", {"patient_name": NAME})
    assert NAME not in text and "[NAME]" in text


@pytest.mark.parametrize(("name", "clinical"), [("AL", "renal failure with normal albumin"),
                                                 ("ANN", "annual review; Annual bloods"),
                                                 ("MARK", "marked improvement; bookmark")])
def test_the_variant_pass_never_consumes_part_of_a_clinical_word(name: str, clinical: str) -> None:
    """The exact form is absent, so only the new case/spacing pass could act, and it is word-bounded."""
    text, _ = _protected(clinical, {"patient_name": name})
    assert text == clinical


@pytest.mark.xfail(strict=True, reason="P3E-F1: the Phase-1 exact-substring pass removes a short named value inside "
                   "clinical words ('renal' -> 'ren[NAME]'); changing it alters de-identification semantics and is "
                   "deferred to a measured change under the spec's Promotion Rule")
def test_the_exact_pass_does_not_consume_part_of_a_clinical_word() -> None:
    text, _ = _protected("renal failure with normal albumin", {"patient_name": "al"})
    assert text == "renal failure with normal albumin"


def test_a_variant_in_a_structured_clinical_value_is_removed() -> None:
    admitted = schema.admit({"patient_name": NAME, "conditions": "lives with HAROLD NKEMDIRIM; AF"})
    assert "nkemdirim" not in admitted.honoured["conditions"].lower()
    assert "AF" in admitted.honoured["conditions"]


# --- E1: egress assertion -------------------------------------------------------------------------------------


def _protection(kind: str, value: str) -> RequestProtection:
    p = RequestProtection()
    p.identifiers.append(PrivateIdentifier(kind, value, InputChannel.STRUCTURED_FIELDS))
    return p


@pytest.mark.parametrize("outgoing", ["patient HAROLD NKEMDIRIM has AF", "harold  nkemdirim", "Harold\nNkemdirim"])
def test_the_egress_assertion_flags_a_case_or_spacing_variant_of_a_name(outgoing: str) -> None:
    assert _protection("NAME", NAME).leaked_in(outgoing) == ["NAME:structured_fields"]


def test_the_egress_assertion_does_not_flag_a_name_inside_another_word() -> None:
    assert _protection("NAME", NAME).leaked_in("HaroldNkemdirimson clinic") == []


def test_token_wise_kinds_keep_exact_matching_so_refusals_do_not_widen() -> None:
    dob = _protection("DOB", "12 March 2025")
    assert dob.leaked_in("we march on with treatment") == []
    assert dob.leaked_in("born 12 March 2025") != []


# --- E2: identifier-key vocabulary ----------------------------------------------------------------------------

NEW_KEYS = ["full_name", "first_name", "last_name", "middle_name", "maiden_name", "patient_full_name",
            "patient_first_name", "patient_last_name", "patient_surname", "given_names", "preferred_name",
            "phone_number", "telephone_number", "mobile_number", "email_address", "postal_code", "zip_code",
            "street_address", "birth_date", "date of birth", "Full-Name", "patient_id", "hospital_no", "nhs_id"]


@pytest.mark.parametrize("key", NEW_KEYS)
def test_a_common_identifier_key_is_recognised(key: str) -> None:
    assert _is_identifying(key)


@pytest.mark.parametrize("key", ["full_name", "first_name", "last_name", "patient_full_name"])
def test_a_name_under_a_common_key_is_removed_from_clinical_values_and_never_forwarded(key: str) -> None:
    admitted = schema.admit({key: NAME, "conditions": f"lives with {NAME}; AF"})
    assert NAME not in admitted.honoured["conditions"]
    assert key not in admitted.honoured and key.lower() in [k.lower() for k in admitted.identifier_keys]


def test_every_identifying_key_has_a_typed_placeholder_and_no_clinical_key_is_identifying() -> None:
    assert set(_STRUCTURED_PLACEHOLDER) == set(_IDENTIFYING_FIELDS)
    assert not any(_is_identifying(k) for k in schema.HONOURED_KEYS)


# --- P3E-R-1: a single-token named value that is an ordinary word must not hit that word ----------------------


@pytest.mark.parametrize(("key", "name", "clinical"), [
    ("surname", "Young", "young onset dementia; YOUNG ONSET"),
    ("surname", "White", "white cell count normal"),
    ("last_name", "Brown", "dark brown urine"),
    ("surname", "Care", "care plan agreed"),
    ("forename", "Will", "plan: will review in clinic"),
])
def test_a_single_word_name_never_removes_the_ordinary_word(key: str, name: str, clinical: str) -> None:
    text, _ = _protected(clinical, {key: name})
    assert text == clinical


@pytest.mark.parametrize(("name", "outgoing"), [("Care", "care plan agreed"), ("Young", "young onset dementia"),
                                                ("White", "WHITE cell count")])
def test_the_egress_assertion_does_not_refuse_the_ordinary_word_for_a_single_word_name(name: str, outgoing: str) -> None:
    assert _protection("NAME", name).leaked_in(outgoing) == []


def test_a_single_word_name_in_its_exact_form_is_still_removed_and_asserted() -> None:
    text, _ = _protected("Seen with Young today.", {"surname": "Young"})
    assert "Young" not in text
    assert _protection("NAME", "Young").leaked_in("Seen with Young today") != []
