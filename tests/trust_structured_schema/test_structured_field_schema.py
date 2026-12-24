"""Phase 2 U-3 A, leak direction (AR18-2): caller structured fields pass an explicit schema before the case is built.

Outside tests/trust, which is the registered Phase-1 corpus. ADV20-5 (the inert direction) was not closed by this
change; it was closed later, in Phase 3, by `test_adv20_5_advice_is_the_schema.py` and the corpus successor
`phase1-privacy-corpus@1.1.0`, which is when `vitals` and `labs` joined the honoured keys below."""
from __future__ import annotations

import pytest

from mao.trust.egress.gateway import RequestProtection, protected_request
from mao.trust.handoff import schema
from mao.trust.handoff.compiler import compile_handoff
from mao.trust.inputs.boundary import _IDENTIFYING_FIELDS

LETTER = (
    "Complete heart block\n"
    "Penicillin allergy - anaphylaxis\n"
    "Warfarin 5mg od\n"
    "Donepezil 5mg nocte\n"
    "Patient aged 78 with dizziness on standing\n"
    "HR 36\n"
)
QUESTION = "Is donepezil safe for this patient?"
#: the AR18-2 measurement recorded by the Phase-1 architecture review at 46a198a, verbatim
AR18_2 = {
    "conditions": "Complete heart block; contact harold.nkemdirim@nhs.example.org",
    "uncertainties": "Patient is Harold Nkemdirim, MRN A1234567, tel 0113 496 0231",
}
IDENTIFIER_VALUES = ("harold.nkemdirim@nhs.example.org", "A1234567", "0113 496 0231", "Harold Nkemdirim")


def _payload(structured: dict[str, object]) -> tuple[str, RequestProtection]:
    protection = RequestProtection()
    with protected_request(protection):
        handoff = compile_handoff(LETTER, question=QUESTION, structured=structured)  # type: ignore[arg-type]
    return handoff.synthesis_context.render(), protection


# --- privacy: the leak is closed and the backstop now covers the channel -------------------------------------


def test_the_recorded_ar18_2_leak_no_longer_reaches_the_payload() -> None:
    rendered, protection = _payload({**AR18_2, "patient_name": "Harold Nkemdirim"})
    for value in IDENTIFIER_VALUES:
        assert value not in rendered, value
    assert "[EMAIL]" in rendered and "[MRN]" in rendered and "[PHONE]" in rendered and "[NAME]" in rendered
    assert protection.leaked_in(rendered) == []


def test_identifiers_found_in_structured_values_are_recorded_for_the_egress_assertion() -> None:
    _, protection = _payload(dict(AR18_2))
    kinds = {i.kind for i in protection.identifiers if i.channel.value == "structured_fields"}
    assert {"EMAIL", "MRN", "PHONE"} <= kinds
    # and the assertion would therefore catch any of them re-appearing in an outgoing text
    assert protection.leaked_in("contact harold.nkemdirim@nhs.example.org") != []


def test_a_caller_named_identifier_is_removed_from_every_honoured_value_by_exact_match() -> None:
    rendered, _ = _payload({"conditions": "lives with Harold Nkemdirim", "patient_name": "Harold Nkemdirim"})
    assert "Harold Nkemdirim" not in rendered and "lives with [NAME]" in rendered


# --- negative: identifier and unknown keys are never forwarded ------------------------------------------------


def test_identifier_keys_are_accepted_for_removal_and_never_forwarded() -> None:
    admitted = schema.admit({"patient_name": "Harold Nkemdirim", "mrn": "A1234567", "conditions": "AF"})
    assert admitted.identifier_keys == ("mrn", "patient_name")
    assert set(admitted.honoured) == {"conditions"}


def test_an_unknown_key_is_not_forwarded_even_when_it_holds_an_identifier() -> None:
    admitted = schema.admit({"notes": "harold.nkemdirim@nhs.example.org", "conditions": "AF"})
    assert admitted.not_honoured == ("notes",) and "notes" not in admitted.honoured
    rendered, _ = _payload({"notes": "harold.nkemdirim@nhs.example.org"})
    assert "harold.nkemdirim" not in rendered


def test_the_identifier_classification_is_the_boundarys_own() -> None:
    for key in _IDENTIFYING_FIELDS:
        assert key not in schema.HONOURED_KEYS
        assert schema.admit({key: "x"}).identifier_keys == (key,)


# --- positive: clean clinical values are honoured unchanged ---------------------------------------------------


@pytest.mark.parametrize(("key", "value", "shown"), [
    ("conditions", "AF; CKD stage 3", "Conditions: AF; CKD stage 3"),
    ("allergies", "penicillin", "Allergies: penicillin"),
    ("medications", "bisoprolol 2.5 mg", "bisoprolol 2.5 mg"),
    ("uncertainties", "adherence unclear", "Uncertainties: adherence unclear"),
])
def test_a_clean_clinical_value_is_honoured_verbatim(key: str, value: str, shown: str) -> None:
    assert schema.admit({key: value}).honoured == {key: value}
    rendered, protection = _payload({key: value})
    assert shown in rendered and protection.identifiers == []


def test_every_key_the_compiler_reads_is_in_the_schema() -> None:
    """A key the compiler starts reading without being added here is never forwarded (fail closed); this pins the set."""
    assert schema.HONOURED_KEYS == {
        "clinical_question", "age", "conditions", "medications", "findings", "vitals", "labs", "allergies",
        "uncertainties", "jurisdiction"}


# --- malformed input ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("structured", [None, {}, {"conditions": None}, {"conditions": "   "}, {"age": 78},
                                        {"age": "not a number"}, {"conditions": ["AF"]}, {7: "AF"}])
def test_malformed_input_establishes_nothing_and_never_raises(structured: object) -> None:
    admitted = schema.admit(structured)  # type: ignore[arg-type]
    for value in admitted.honoured.values():
        assert isinstance(value, str)
    _payload(structured or {})  # type: ignore[arg-type]


# --- ADV20-5 (inert direction): closed by the schema, never by an alias ---------------------------------------


@pytest.mark.parametrize("key", ["vitals", "labs"])
def test_the_names_adv20_5_recorded_as_inert_are_now_honoured(key: str) -> None:
    assert schema.admit({key: "HR=36"}).honoured == {key: "HR=36"}


def test_the_parenthesised_advice_spelling_is_still_not_honoured() -> None:
    assert schema.admit({"medications (with dose)": "HR=36"}).not_honoured == ("medications (with dose)",)
