r"""Egress residual repair R3: the reproduction of every finding P05 fixes (SR-06, SR-07, SR-08, SR-09, SR-16,
SR-17), written before the production change and strict-xfailed until the fix lands.

`docs/ai-control/reports/SENIOR_REVIEW_2026-12-07.md` reported these from a READ-ONLY review, so the first
obligation is to reproduce each one here: a finding that cannot be reproduced is closed INVALID with its evidence.
The record is `reports/p3/egress_r3/EGRESS_R3_FINDINGS.md`.

Every value is synthetic, nothing is printed, and no test reaches the network.
"""
from __future__ import annotations

import ast
from collections.abc import Iterator

import pytest

from mao.api.protected_input import OBFUSCATED_ONLY, protect_chat_request
from mao.providers import gateway as provider_gateway
from mao.providers.llm.base import ProviderResponse
from mao.trust.classes import InputChannel, TrustClass
from mao.trust.egress.gateway import (
    IdentifierAtEgress,
    PrivateIdentifier,
    RequestProtection,
    protected_request,
)
from mao.trust.egress.policy import EgressPurpose

SURNAME = "Nkemdirim"
NAME = f"Harold {SURNAME}"
ZWSP = "​"
SOFT = "­"


def _obfuscation_only(value: str = SURNAME) -> RequestProtection:
    """One caller-named one-word name, registered the way the request boundary registers it (P3-GLUED-F1-R2)."""
    protection = RequestProtection(trace_id="r3")
    protection.identifiers.append(
        PrivateIdentifier(f"{OBFUSCATED_ONLY}SURNAME", value, InputChannel.STRUCTURED_FIELDS))
    return protection


def _whole(kind: str, value: str) -> RequestProtection:
    protection = RequestProtection(trace_id="r3")
    protection.identifiers.append(PrivateIdentifier(kind, value, InputChannel.STRUCTURED_FIELDS))
    return protection


# --- SR-06: the obfuscation scan matches case-sensitively ---------------------------------------------------------


@pytest.mark.parametrize("occurrence", [
    f"NKEM{ZWSP}DIRIM", f"nkem{ZWSP}dirim", f"Nkem{ZWSP}DIRIM", f"NKEM{SOFT}DIRIM",
])
def test_sr06_an_upper_or_lower_case_obfuscated_one_word_name_is_refused(occurrence: str) -> None:
    protection = _obfuscation_only()
    assert protection.leaked_in(f"The patient {occurrence} was reviewed.") != []


def test_sr06_the_registered_case_of_an_obfuscated_name_is_still_refused() -> None:
    """Non-vacuity: the same scan DOES fire for the registered spelling, so the xfails above are about case only."""
    protection = _obfuscation_only()
    assert protection.leaked_in(f"The patient Nkem{ZWSP}dirim was reviewed.") != []


def test_sr06_a_case_variant_single_token_record_id_is_refused() -> None:
    protection = _whole("FIELD_MRN", "RGT44219B")
    assert protection.leaked_in("Please review rgt44219b before the clinic.") != []


# --- Review R-1: the ignorable comparison must be positional, not a bag ---------------------------------------------

ACUTE, DIAERESIS = "́", "̈"


@pytest.mark.parametrize(("registered", "occurrence"), [
    # A mark the REGISTERED spelling carries cancelled an attacker's mark placed anywhere else, because the
    # comparison was a position-blind multiset. Every accented name donated its own mark to the exemption.
    ("García", f"Gar{ACUTE}cia"),
    ("García", f"G{ACUTE}arcia"),
    ("Zörvanek", f"Zorva{DIAERESIS}nek"),
    ("Quíntaro", f"Quinta{ACUTE}ro"),
    (f"Nkem{ZWSP}dirim", f"N{ZWSP}kemdirim"),
])
def test_r1_a_mark_or_invisible_moved_to_another_position_is_still_obfuscation(registered: str,
                                                                              occurrence: str) -> None:
    protection = _obfuscation_only(registered)
    assert protection.leaked_in(f"The patient {occurrence} was reviewed.") != []


@pytest.mark.parametrize(("registered", "occurrence"), [
    # What the positional comparison must NOT break: an occurrence that merely drops the registered mark, or
    # differs only in case, is the plain spelling of a one-word name and is never asserted (P3E-R-1).
    ("Quíntaro", "quintaro"),
    ("Quíntaro", "QUINTARO"),
    ("García", "Garcia"),
    ("García", "GARCIA"),
    ("García", "García"),
    (f"Nkem{ZWSP}dirim", "Nkemdirim"),
])
def test_r1_a_plain_or_case_variant_spelling_of_a_one_word_name_is_still_never_asserted(registered: str,
                                                                                       occurrence: str) -> None:
    protection = _obfuscation_only(registered)
    assert protection.leaked_in(f"The patient {occurrence} was reviewed.") == []


def test_r1_a_soft_hyphen_in_a_clinical_word_is_still_hyphenation() -> None:
    """The P3-GLUED-F1-R2 table's own exemption, under the positional comparison."""
    protection = _obfuscation_only("Parkinson")
    assert protection.leaked_in(f"No features of Park{SOFT}inson disease.") == []
    assert protection.leaked_in(f"No features of Park{ZWSP}inson disease.") != []


# --- SR-07: evidence masking has no minimum span -------------------------------------------------------------------


def test_sr07_a_four_character_web_result_cannot_hide_a_registered_name() -> None:
    """`web_results` is attacker-influenced and registered verbatim (`clinical_agent._public_evidence`)."""
    protection = _whole("FIELD_PATIENT_NAME", "Harold Longmire")
    protection.register_evidence("Long")
    assert protection.leaked_in("Patient Harold Longmire attended.") != []


def test_sr07_a_single_registered_evidence_word_cannot_hide_a_registered_name() -> None:
    protection = _whole("FIELD_PATIENT_NAME", NAME)
    protection.register_evidence("Harold")
    assert protection.leaked_in(f"Patient {NAME} attended.") != []


def test_sr07_a_real_quotation_still_masks_a_coincidence() -> None:
    """The exemption that must survive: retrieved text is not a disclosure of this patient."""
    protection = _whole("FIELD_PATIENT_NAME", "Long Acre")
    protection.register_evidence("Long Acre outcomes were reported in the cohort.")
    assert protection.leaked_in("Long Acre outcomes were reported in the cohort.") == []


# --- Review R-4: one masking domain, the folded one (the EM-1 bullet, R3-4) -----------------------------------------


def test_r4_a_quotation_masks_the_value_it_contains_in_any_case() -> None:
    """The binding EM-1 text: the masking comparison is in the FOLDED domain, not raw byte equality.

    A payload that quotes retrieved text in another case is the same quotation, so refusing it is a false refusal -
    the wall that masks and the wall that scans must agree about what a registered evidence span is.
    """
    protection = _whole("FIELD_MRN", "RGT44219B")
    protection.register_evidence("cohort RGT44219B data was published")
    assert protection.leaked_in("The cohort RGT44219B data was published.") == []
    assert protection.leaked_in("The COHORT RGT44219B DATA WAS PUBLISHED.") == []


def test_r4_masking_in_the_folded_domain_also_widens_the_exemption_for_an_obfuscated_name() -> None:
    """The recorded cost of that direction (EGR3-R1): an EM-1-sized evidence span now masks case-variantly too.

    Kept as a test because it is the consequence the owner is being asked to ratify, not an accident.
    """
    protection = _obfuscation_only()
    protection.register_evidence("patient nkemdirim reviewed in clinic")
    assert protection.leaked_in(f"PATIENT NKEM{ZWSP}DIRIM REVIEWED IN CLINIC") == []


def test_r4_an_evidence_span_below_the_em1_minimum_masks_nothing_in_either_domain() -> None:
    """Non-vacuity: the widening is bounded by EM-1, which is what makes SR-07 closed."""
    protection = _whole("FIELD_MRN", "RGT44219B")
    protection.register_evidence("RGT44219B")
    assert protection.leaked_in("The COHORT RGT44219B DATA was published.") != []


def test_r27_both_walls_read_one_unit_vocabulary() -> None:
    """The registration boundary of the egress wall must not move when the reading grammar's units are edited."""
    from mao.api.protected_input import UNITS as registration_units
    from mao.trust.handoff.effective import UNITS as grammar_units, _UNITS

    assert registration_units is grammar_units is _UNITS


@pytest.mark.parametrize(("registered", "occurrence"), [
    # NFKD is step 1 of the fold, and NFKD is what CREATES the combining mark. Asking whether the RAW text hides
    # anything therefore answered "nothing" for a precomposed accent, and the whole obfuscation wall went silent
    # for that text - weaker than both the base commit and the previous one (review R3-1).
    ("Garcia", "García"),
    ("Zorvanek", "Zörvanek"),
    ("Quintaro", "Quiñtaro"),
    ("Nkemdirim", "Nkemdírim"),
    ("Okafor", "Okáfor"),
])
def test_r31_a_precomposed_accent_on_a_plainly_registered_name_is_still_obfuscation(registered: str,
                                                                                    occurrence: str) -> None:
    protection = _obfuscation_only(registered)
    assert protection.leaked_in(f"Collateral history from {occurrence} was unavailable.") != []


def test_r31_the_plain_spelling_of_the_same_name_is_still_never_asserted() -> None:
    """Non-vacuity: the short-circuit must still let an ordinary plain occurrence through (P3E-R-1)."""
    protection = _obfuscation_only("Garcia")
    assert protection.leaked_in("Collateral history from Garcia was unavailable.") == []


def test_r26_a_text_that_hides_nothing_is_never_scanned_for_hidden_characters() -> None:
    """The fast path: no ignorable anywhere means no occurrence can carry one (review R2-6)."""
    from mao.trust.egress.gateway import _ObfuscationScan

    plain = _ObfuscationScan("The patient Nkemdirim attended the clinic.", [])
    assert plain.hides_something is False
    assert plain.occurrences("Nkemdirim") == 0
    hidden = _ObfuscationScan(f"The patient Nkem{ZWSP}dirim attended.", [])
    assert hidden.hides_something is True
    assert hidden.occurrences("Nkemdirim") == 1


# --- Review R2-3: a quotation may not be a knife through a registered value -----------------------------------------


@pytest.mark.parametrize("evidence", ["cohort RGT44", "COHORT RGT44", "cohort rgt44", "the cohort RGT44"])
def test_r23_an_evidence_span_that_cuts_a_registered_value_masks_nothing(evidence: str) -> None:
    """EM-1 bounds the LENGTH of a masking span, not how much of it is the identifier.

    `<6-char word> <6-char prefix>` meets both minimums, and blanking it SPLIT the registered value so the
    whole-span match no longer found it - in any case, now that the match folds. Masking is for a quotation that
    happens to contain an identifier, never for a span that ends inside one (review R2-3).
    """
    protection = _whole("FIELD_MRN", "RGT44219B")
    protection.register_evidence(evidence)
    assert protection.leaked_in("The cohort RGT44219B was described in the trial report.") != []


def test_r32_two_adjacent_evidence_chunks_that_cut_a_name_between_them_still_mask_it() -> None:
    """A retrieval chunker is a character window, so a genuine quotation is routinely split MID-WORD.

    Refusing to blank any span a registered value straddles turned that into a false refusal (review R3-2). The
    union of the maskable spans covers the name, so it is masked; what must not be masked is a value only PARTLY
    inside that union, which is the attacker's fragment.
    """
    protection = _whole("FIELD_PATIENT_NAME", "Harold Longmire")
    protection.register_evidence("Reported by Harold Long")
    protection.register_evidence("mire and colleagues in 2021")
    assert protection.leaked_in("Reported by Harold Longmire and colleagues in 2021.") == []


def test_r32_a_registered_value_too_short_to_assert_blocks_no_masking() -> None:
    """`OBFUSCATED_ONLY_PATIENT_NAME = "Li"` can never be asserted, so it may not suppress masking either."""
    protection = _whole("FIELD_PATIENT_NAME", "Harold Longmire")
    protection.identifiers.append(
        PrivateIdentifier(f"{OBFUSCATED_ONLY}PATIENT_NAME", "cl", InputChannel.STRUCTURED_FIELDS))
    protection.register_evidence("linical review reported Harold Longmire")
    assert protection.leaked_in("Note: the clinical review reported Harold Longmire attended.") == []


def test_r41_a_self_overlapping_value_is_examined_at_every_occurrence() -> None:
    """`re.finditer` yields NON-overlapping matches, so a value that overlaps itself was tested once.

    `202456782` occurs twice in `20245678202456782`, overlapping by one character. The first occurrence is wholly
    inside the registered quotation; the second is three characters inside it and six outside. The declared rule -
    exempt only an occurrence lying ENTIRELY inside masked text - says refuse, and the obfuscation wall, which
    advances one character at a time, does refuse. This wall silently applied a weaker rule (review R4-1).
    """
    protection = _whole("FIELD_MRN", "202456782")
    protection.register_evidence("Sample 2024567820")
    assert protection.leaked_in("Sample 20245678202456782 end") != []


def test_r41_a_quotation_still_exempts_every_occurrence_it_covers_whole() -> None:
    """Non-vacuity: overlap-awareness must not break the exemption itself."""
    protection = _whole("FIELD_MRN", "202456782")
    protection.register_evidence("Sample 20245678202456782 end was published")
    assert protection.leaked_in("Sample 20245678202456782 end was published.") == []


def test_r23_a_quotation_that_contains_the_whole_value_still_masks() -> None:
    """Non-vacuity: the exemption masking exists for is untouched."""
    protection = _whole("FIELD_MRN", "RGT44219B")
    protection.register_evidence("cohort RGT44219B data was published")
    assert protection.leaked_in("The cohort RGT44219B data was published.") == []


def test_r23_a_partly_masked_obfuscated_occurrence_is_still_scanned() -> None:
    """The same knife against the obfuscation wall: a partial mask may not exempt an occurrence."""
    protection = _obfuscation_only()
    protection.register_evidence("cohorts nkem")
    assert protection.leaked_in(f"The cohorts nkem{ZWSP}dirim attended.") != []


# --- SR-08: nested and unknown-key patient_fields are never registered ---------------------------------------------


def _registered(fields: dict) -> list[tuple[str, str]]:
    protected = protect_chat_request(query="Summarise.", chat_history=[],
                                     metadata={"patient_fields": fields}, trace_id="t")
    return [(i.kind, i.value) for i in protected.protection.identifiers]


def test_sr08_a_nested_identifying_value_is_registered() -> None:
    registered = _registered({"patient_name": {"forename": "Harold", "surname": SURNAME}})
    assert SURNAME in {value for _, value in registered}


def test_sr08_a_list_of_identifying_values_is_registered() -> None:
    registered = _registered({"mrn": ["RX12345", "RGT44219B"]})
    assert {"RX12345", "RGT44219B"} <= {value for _, value in registered}


def test_sr08_an_identifier_shaped_value_under_an_unknown_key_is_registered() -> None:
    registered = _registered({"passport_number": "X1234567"})
    assert "X1234567" in {value for _, value in registered}


def test_sr08_the_boundary_does_not_refuse_a_nested_patient_field() -> None:
    """The precondition SR-08 asks about: nothing upstream refuses the shape, so non-registration is the whole wall."""
    protected = protect_chat_request(query="Summarise.", chat_history=[],
                                     metadata={"patient_fields": {"patient_name": {"surname": SURNAME}}},
                                     trace_id="t")
    assert str(protected.query)


def test_sr08_a_nested_name_is_asserted_as_the_whole_name_the_document_spells() -> None:
    """Registering the LEAVES of a nested name is not enough: each leaf is one word.

    A one-word name is asserted only where it is obfuscated (P3-GLUED-F1-R2, the E1 rule), so
    `{"forename": "Harold", "surname": "Nkemdirim"}` left the plainly-spelled `Harold Nkemdirim` admissible while the
    flat `{"patient_name": "Harold Nkemdirim"}` refused it. The 92-case measurement (case N-nested-name) showed the
    surname reaching the provider. The nested shape must protect exactly as much as the flat one.
    """
    nested = {"patient_name": {"forename": "Harold", "surname": "Nkemdirim"}}
    assert "Harold Nkemdirim" in {value for _, value in _registered(nested)}


def test_sr08_a_structure_too_large_to_register_is_refused_rather_than_partly_registered() -> None:
    """Fail-closed: a shared leaf budget that silently stops would let a caller pad one key to suppress another.

    The keys of `patient_fields` are in the caller's order, so a budget that is merely exhausted is an attack: 300
    junk leaves under `notes` and the `patient_name` after it is never registered.
    """
    from mao.api.protected_input import MAX_FIELD_LEAVES
    from mao.trust.inputs import limits

    fields = {"notes": ["x"] * (MAX_FIELD_LEAVES + 1), "patient_name": NAME}
    with pytest.raises(limits.InputTooLarge):
        protect_chat_request(query="Summarise.", chat_history=[], metadata={"patient_fields": fields},
                             trace_id="t")


def test_sr08_a_structure_within_the_budget_registers_every_key() -> None:
    from mao.api.protected_input import MAX_FIELD_LEAVES

    fields = {"notes": ["x"] * (MAX_FIELD_LEAVES - 2), "patient_name": NAME}
    assert NAME in {value for _, value in _registered(fields)}


def test_sr08_a_deeply_nested_structure_is_refused_rather_than_crashing(monkeypatch) -> None:
    """`bound_metadata` admits 10 000 nodes, so a 1 500-deep list reached the walk and raised RecursionError -
    an unhandled 500 where the boundary promises a 413 (review R-9)."""
    from mao.trust.inputs import limits

    deep: object = "RGT44219B"
    for _ in range(1500):
        deep = [deep]
    with pytest.raises(limits.InputTooLarge):
        _registered({"mrn": deep})


def test_sr08_a_structure_of_ordinary_depth_is_still_registered() -> None:
    assert "RGT44219B" in {value for _, value in _registered({"mrn": [[{"primary": ["RGT44219B"]}]]})}


def test_sr08_a_clinical_key_is_still_never_registered() -> None:
    values = {value for _, value in _registered({"conditions": "atrial fibrillation",
                                                 "medications": "donepezil 5 mg"})}
    assert values == set()


# --- Review R-2: the unknown-key rule must not arm an ordinary measurement -------------------------------------------


@pytest.mark.parametrize(("fields", "payload"), [
    # Independent review F1's false-refusal class, through a digit instead of a word: "four characters and a digit"
    # is satisfied by every dose, observation and ward, and such a value is then asserted WHOLE by containment
    # against each outgoing text, so the document's own repetition of it refuses the request.
    ({"dose": "10 mg"}, "Continue ramipril 10 mg daily."),
    ({"weight": "72 kg"}, "Weight 72 kg, stable."),
    ({"bp": "128/76"}, "On arrival BP 128/76 sitting."),
    ({"gcs": "15/15"}, "GCS 15/15 throughout."),
    ({"egfr": "48 mL/min"}, "eGFR 48 mL/min, stage 3a."),
    ({"ward": "Ward 12B"}, "Admitted to Ward 12B overnight."),
    ({"rate": "10.5mg/kg"}, "Infusion ran at 10.5mg/kg."),
])
def test_r2_an_ordinary_clinical_value_under_an_unknown_key_does_not_refuse_the_document(fields: dict,
                                                                                        payload: str) -> None:
    protected = protect_chat_request(query="Summarise.", chat_history=[],
                                     metadata={"patient_fields": fields}, trace_id="t")
    assert protected.protection.leaked_in(payload) == []


@pytest.mark.parametrize(("fields", "payload"), [
    # The same false-refusal class reached through a HYPHEN instead of a unit: a clinical term can be a single
    # token with a digit, and `diagnosis`, `primary_diagnosis` and `risk_score` are not honoured keys, so the
    # document's own use of the term refused the request (review R2-2).
    ({"diagnosis": "COVID-19"}, "Post COVID-19 breathlessness is common."),
    ({"primary_diagnosis": "SARS-CoV-2"}, "SARS-CoV-2 infection was confirmed."),
    ({"risk_score": "CHA2DS2-VASc"}, "The CHA2DS2-VASc score was 4."),
    ({"history": "Type-2-diabetes"}, "Type-2-diabetes is documented."),
    ({"spirometry": "FEV1/FVC"}, "The FEV1/FVC ratio was reduced."),
    ({"assay": "25-OH-vitamin-D"}, "A 25-OH-vitamin-D level was sent."),
])
def test_r22_a_hyphenated_clinical_term_under_an_unknown_key_does_not_refuse_the_document(fields: dict,
                                                                                         payload: str) -> None:
    protected = protect_chat_request(query="Summarise.", chat_history=[],
                                     metadata={"patient_fields": fields}, trace_id="t")
    assert protected.protection.leaked_in(payload) == []


@pytest.mark.parametrize("value", ["X1234567", "LS165PH", "4857362718", "h.n@example.org",
                                   "RGT44219B", "9434765919", "2026-12-07"])
def test_r2_a_record_or_contact_value_under_an_unknown_key_is_still_registered(value: str) -> None:
    """Non-vacuity: narrowing the shape must not stop registering what SR-08 was opened for."""
    assert value in {held for _, held in _registered({"passport_number": value})}


# --- SR-09: the reading grammar keeps free alphabetic tokens verbatim ----------------------------------------------


def _readings(key: str, value: str) -> dict[str, str]:
    from mao.trust.handoff.compiler import case_from_facts
    from mao.trust.handoff.extract import extract

    case = case_from_facts(extract("Blood pressure 128/76.\n"), structured={key: value})
    return dict(getattr(case, key))


@pytest.mark.parametrize(("key", "value"), [
    ("labs", f"{SURNAME} 5"), ("vitals", f"{SURNAME} 44"), ("labs", "Harold Nkemdirim 5"),
    ("vitals", "tempo 44"), ("labs", "nasal 140"), ("vitals", "Harold Nkemdirim 44"),
])
def test_sr09_a_reading_name_outside_the_closed_vocabulary_establishes_nothing(key: str, value: str) -> None:
    """Establishes nothing = the document's own readings stand, exactly as for a malformed entry."""
    assert _readings(key, value) == _readings(key, "")


@pytest.mark.parametrize(("key", "value", "expected"), [
    ("vitals", "heart rate 44", {"heart_rate": "44"}),
    ("labs", "potassium 2.8", {"potassium": "2.8"}),
    ("labs", "CRP <5 mg/L", {"CRP": "<5 mg/L"}),
])
def test_sr09_a_known_analyte_or_vital_is_still_honoured(key: str, value: str, expected: dict) -> None:
    """Non-vacuity: the channel still works, so the xfails above are about the free-token grammar only."""
    assert _readings(key, value) == expected


# --- SR-16: the hand-off AST guard is count-based ------------------------------------------------------------------


@pytest.mark.parametrize("source", [
    "submit(fn)", "f(pool.submit)", "asyncio.create_task(fn())",
    "background_tasks.add_task(fn)", "loop.call_soon_threadsafe(fn)",
])
def test_sr16_every_hand_off_form_is_counted(source: str) -> None:
    from tests.p3_privacy.test_request_context_reaches_every_worker import _handoffs

    assert _handoffs(ast.parse(source)) == 1


def test_sr16_the_forms_the_guard_already_sees_are_still_counted() -> None:
    from tests.p3_privacy.test_request_context_reaches_every_worker import _handoffs

    assert _handoffs(ast.parse("pool.submit(fn)")) == 1


# --- EGR3-R12, owner ruling: there is NO exemption inside a string -------------------------------------------------


def test_r12_a_data_uri_is_asserted_whole_like_any_other_string() -> None:
    """Owner ruling on EGR3-R12: exemption EGR3-X2 is DELETED rather than corrected a third time.

    It was keyed on string content (review R2-1), then on a field name and a substring (review R3-3), and both
    times it was a hole in the only structural property this walk has: every string is asserted. Nothing uses it -
    the vision row is absent from `policy._ALLOWED`, so a vision call is refused as an unnamed flow before any
    text is asserted - so deleting it costs nothing today and removes the shape of the defect.
    """
    from mao.providers.gateway import _outgoing_text

    planted = "Harold Nkemdirim"
    texts = _outgoing_text([{"role": "user", "content": [
        {"type": "text", "text": "Describe the scan."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,iVBORw0KGgo{planted}"}},
    ]}])
    assert "Describe the scan." in texts
    assert any(planted in text for text in texts)


@pytest.mark.parametrize("message", [
    # Every one of these was a bypass of the whole second wall at some point in this task: keyed on content
    # (review R2-1), then reachable through any field named `url` or a `;base64,` marker placed after the comma
    # (review R3-3). With no exemption there is nothing left to key on, and the last row - the one position the
    # exemption was written for - is now asserted like the rest.
    {"role": "user", "content": "data:text/plain,Summarise Harold Nkemdirim's history."},
    {"role": "user", "content": "data:,Harold Nkemdirim"},
    {"role": "user", "content": [{"type": "text", "text": "data:text/plain,Harold Nkemdirim attended."}]},
    {"role": "assistant", "tool_calls": [{"function": {"name": "lookup",
                                                       "arguments": "data:application/json,Harold Nkemdirim"}}]},
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:text/plain,Harold Nkemdirim"}}]},
    {"role": "user", "content": [{"type": "image_url",
                                  "image_url": {"url": "data:image/png;base64,Harold Nkemdirim"}}]},
    {"role": "user", "content": [{"type": "file", "file": {"url": "data:application/pdf;base64,Harold Nkemdirim"}}]},
    {"role": "user", "content": [{"type": "image_url",
                                  "image_url": {"url": ["data:image/png;base64,Harold Nkemdirim"]}}]},
])
def test_r12_no_shape_of_data_uri_escapes_the_assertion(message: dict) -> None:
    from mao.providers.gateway import _outgoing_text

    assert any("Harold Nkemdirim" in text for text in _outgoing_text([message]))


def test_r12_an_ordinary_url_is_still_asserted_whole() -> None:
    """Non-vacuity: this always held, and it is now the same rule for every string."""
    from mao.providers.gateway import _outgoing_text

    url = "https://example.org/patients/RGT44219B/scan.png"
    assert url in _outgoing_text([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}]}])


# --- SR-17: the provider gateway asserts only some outgoing strings ------------------------------------------------


class _Recording:
    name = "r3-recording"

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def complete(self, *, model_id: str, messages: list[dict], temperature: float,
                 max_tokens: int) -> ProviderResponse:
        self.calls.append(messages)
        return ProviderResponse(text="stub", input_tokens=0, output_tokens=0)

    def stream(self, *, model_id: str, messages: list[dict], temperature: float,
               max_tokens: int) -> Iterator[str]:
        self.calls.append(messages)
        yield "stub"


@pytest.fixture()
def recording() -> Iterator[_Recording]:
    recorder = _Recording()
    provider_gateway.set_provider(recorder)
    try:
        yield recorder
    finally:
        provider_gateway.reset_provider()


@pytest.mark.parametrize("message", [
    {"role": "user", "name": NAME, "content": "Summarise."},
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"https://x.test/{NAME}.png"}}]},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "lookup", "arguments": f'{{"q": "{NAME}"}}'}}]},
    {"role": "tool", "tool_call_id": "1", "content": [{"type": "text", "text": "ok"}],
     "name": f"lookup-{NAME}"},
])
def test_sr17_every_outgoing_string_field_of_a_message_is_asserted(recording: _Recording, message: dict) -> None:
    with protected_request(_whole("FIELD_PATIENT_NAME", NAME)):
        with pytest.raises(IdentifierAtEgress):
            provider_gateway.complete(role=provider_gateway.ModelRole.ROUTER_FAST, messages=[message],
                                      purpose=EgressPurpose.ROUTING,
                                      trust_class=TrustClass.SAFE_DERIVED_TEXT)
    assert recording.calls == []


def test_sr17_the_content_string_is_already_asserted(recording: _Recording) -> None:
    """Non-vacuity: the seam does refuse an identifier in `content`, so the xfails are about the other fields."""
    with protected_request(_whole("FIELD_PATIENT_NAME", NAME)):
        with pytest.raises(IdentifierAtEgress):
            provider_gateway.complete(role=provider_gateway.ModelRole.ROUTER_FAST,
                                      messages=[{"role": "user", "content": f"Is {NAME} safe on donepezil?"}],
                                      purpose=EgressPurpose.ROUTING,
                                      trust_class=TrustClass.SAFE_DERIVED_TEXT)
    assert recording.calls == []


def test_sr17_the_clinical_system_prompt_is_asserted(recording: _Recording) -> None:
    from mao.trust.classes import SafeSynthesisContext

    context = SafeSynthesisContext(context_id="r3", clinical_question="Is donepezil safe here?",
                                   age_group="75-84", conditions=("atrial fibrillation",))
    with protected_request(_whole("FIELD_PATIENT_NAME", NAME)):
        with pytest.raises(IdentifierAtEgress):
            provider_gateway.synthesise_clinical(system_prompt=f"You advise on {NAME}.", context=context)
    assert recording.calls == []
