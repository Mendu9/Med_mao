"""ADV20-5, the inert direction: the refusal advice IS the schema (phase1-privacy-corpus@1.1.0 successor work).

The refusal named seven fields and honoured four. `vitals` and `labs` were hardcoded `stated=()` and built from the
extractor only; `medications (with dose)` was advertised under a name nothing reads. The fix is the schema, not an
alias: the advertised name is the accepted key, how to write the value is a separate hint, and `vitals` / `labs` are
parsed as named measurements and accounted exactly like `medications` / `findings` (ADV19-1).

Outside tests/trust. The corpus side of the closure is the strict-xfail removal in
`tests/trust/test_resupply_advice_is_honoured.py`, a versioned corpus revision."""
from __future__ import annotations

import pytest

from mao.trust.egress.gateway import RequestProtection, protected_request
from mao.trust.handoff import schema
from mao.trust.handoff.compiler import _WANTED, HandoffRefused, case_from_facts, compile_handoff
from mao.trust.handoff.effective import EffectiveProjection
from mao.trust.handoff.extract import extract

REPORT = (
    "Donepezil 10 mg once daily.\n"
    "Blood pressure 128/76.\n"
    "Atrial fibrillation, rate controlled.\n"
)
QUESTION = "Is donepezil safe here?"


def _case(structured: dict[str, str]):
    return case_from_facts(extract(REPORT), structured=structured)


def _payload(structured: dict[str, object]) -> tuple[str, RequestProtection]:
    protection = RequestProtection()
    with protected_request(protection):
        handoff = compile_handoff(REPORT, question=QUESTION, structured=structured)  # type: ignore[arg-type]
    return handoff.synthesis_context.render(), protection


# --- the advertised vocabulary is the accepted vocabulary -------------------------------------------------------


def test_every_advertised_name_is_an_accepted_key_verbatim() -> None:
    assert _WANTED == tuple(key for key, _ in schema.ADVICE)
    for name in _WANTED:
        assert name in schema.HONOURED_KEYS, f"the refusal advertises {name!r}, which the schema does not accept"


def test_the_advice_still_names_seven_fields_including_the_three_formerly_inert() -> None:
    assert len(_WANTED) == 7
    assert {"vitals", "labs", "medications"} <= set(_WANTED)


def test_how_to_write_a_value_is_a_hint_not_part_of_the_name() -> None:
    assert not any("(" in name or " " in name for name in _WANTED)
    hints = dict(schema.ADVICE)
    assert "dose" in hints["medications"]
    message = str(HandoffRefused("A fixed reason.", _WANTED))
    for name in _WANTED:
        assert name in message
    assert "dose" in message, "the dose hint was lost with the parenthesis"


def test_the_parenthesised_spelling_is_not_an_alias() -> None:
    """Closed by the schema, not by teaching the compiler a second spelling (the corpus forbids that fix)."""
    admitted = schema.admit({"medications (with dose)": "bisoprolol 2.5 mg"})
    assert admitted.not_honoured == ("medications (with dose)",) and admitted.honoured == {}


# --- each advertised name, resupplied verbatim, is honoured -----------------------------------------------------


@pytest.mark.parametrize(("name", "value", "read", "expected"), [
    ("vitals", "heart rate 44", lambda c: c.vitals, {"heart_rate": "44"}),
    ("labs", "potassium 2.8", lambda c: c.labs, {"potassium": "2.8"}),
    ("labs", "potassium 2.8 mmol/L; INR 3.1", lambda c: c.labs, {"potassium": "2.8 mmol/L", "inr": "3.1"}),
    ("labs", "K=4.1", lambda c: c.labs, {"K": "4.1"}),
    ("vitals", "BP 110/70; SpO2: 94%", lambda c: c.vitals, {"blood_pressure": "110/70", "oxygen_saturation": "94"}),
])
def test_a_resupplied_measurement_is_honoured(name, value, read, expected) -> None:
    assert read(_case({name: value})) == expected


def test_a_resupplied_measurement_reaches_the_payload_through_the_schema() -> None:
    rendered, _ = _payload({"vitals": "heart rate 44", "labs": "potassium 2.8"})
    assert "heart_rate 44" in rendered and "potassium 2.8" in rendered


def test_a_known_measurement_takes_the_extractors_canonical_name() -> None:
    """Restating the document's own reading is agreement, not displacement: both sides spell it one way."""
    effective = EffectiveProjection.resolve(extract(REPORT), {"vitals": "blood pressure 128/76"}).field("vitals")
    assert effective is not None
    assert effective.values == ("blood_pressure=128/76",) and effective.displaced == ()


# --- displacement is accounted exactly like medications / findings (ADV19-1) -----------------------------------


#: `HR 36` is accounted as a vitals segment only (not also a finding), so displacing it really removes it.
VITALS_ONLY = "Donepezil 10 mg once daily.\nHR 36\nAtrial fibrillation, rate controlled.\n"


def test_a_resupplied_vital_that_displaces_the_documents_reading_is_named() -> None:
    effective = EffectiveProjection.resolve(extract(VITALS_ONLY), {"vitals": "heart rate 44"}).field("vitals")
    assert effective is not None
    assert effective.values == ("heart_rate=44",) and effective.displaced == ("heart_rate=36",)
    handoff = compile_handoff(VITALS_ONLY, question=QUESTION, structured={"vitals": "heart rate 44"})
    report = handoff.synthesis_context.completeness
    assert not report.complete, "the document's HR 36 left the payload and the projection claims complete"
    assert report.unresolved_lines == (2,)
    assert "heart_rate 44" in handoff.synthesis_context.render()


def test_restating_the_documents_vital_displaces_nothing() -> None:
    handoff = compile_handoff(VITALS_ONLY, question=QUESTION, structured={"vitals": "HR 36"})
    assert handoff.synthesis_context.completeness.complete


def test_a_displaced_reading_that_is_also_a_finding_stays_visible_so_complete_is_true() -> None:
    """The BP line is carried verbatim as a finding as well; overriding vitals does not remove it from the payload."""
    handoff = compile_handoff(REPORT, question=QUESTION, structured={"vitals": "heart rate 44"})
    rendered = handoff.synthesis_context.render()
    assert "Blood pressure 128/76." in rendered and "heart_rate 44" in rendered
    assert handoff.synthesis_context.completeness.complete


# --- malformed and over-long entries establish nothing ----------------------------------------------------------


@pytest.mark.parametrize("value", ["heart rate normal", "   ", ";;", "44", "=44",
                                   "a very long free text name that is not a measurement at all 44",
                                   "heart rate 44 " + "x" * 80])
def test_an_entry_that_is_not_a_named_reading_establishes_nothing(value: str) -> None:
    effective = EffectiveProjection.resolve(extract(REPORT), {"vitals": value}).field("vitals")
    assert effective is not None
    assert effective.values == ("blood_pressure=128/76",) and effective.displaced == ()


def test_only_the_well_formed_entries_of_a_mixed_value_are_carried() -> None:
    assert _case({"labs": "potassium 2.8; looked unwell; sodium 131"}).labs == {"potassium": "2.8", "sodium": "131"}


# --- privacy: the new channels are de-identified and recorded like every honoured key --------------------------


def test_an_identifier_written_into_a_measurement_never_reaches_the_payload() -> None:
    rendered, protection = _payload({"labs": "potassium 2.8; ring 0113 496 0231", "vitals": "heart rate 44",
                                     "patient_name": "Harold Nkemdirim"})
    assert "0113 496 0231" not in rendered and "Harold" not in rendered
    assert protection.leaked_in(rendered) == []


def test_a_caller_named_identifier_is_removed_from_a_measurement_by_exact_match() -> None:
    admitted = schema.admit({"vitals": "Nkemdirim heart rate 44", "patient_name": "Nkemdirim"})
    assert "Nkemdirim" not in admitted.honoured["vitals"]


# --- review 0e6baf1 (BLOCKED): HIGH-1, MEDIUM-2, MEDIUM-3 -------------------------------------------------------

DOCUMENT_WITH_NAME = (
    "Patient Name: Harold Nkemdirim\n"
    "Complete heart block\n"
    "Warfarin 5mg od\n"
    "Donepezil 5mg nocte\n"
    "Patient aged 78 with dizziness on standing\n"
)


def _through_the_upload_path(raw: str, structured: dict[str, str]) -> tuple[str, RequestProtection]:
    """The real posture in one request: the document's identifiers are recorded, then the compiler runs."""
    from mao.trust.classes import InputChannel
    from mao.trust.inputs.boundary import protect_channel

    protection = RequestProtection(trace_id="adv20-5")
    with protected_request(protection):
        protected = protect_channel(raw, InputChannel.REPORT, refuse_ambiguity=False, structured={})
        handoff = compile_handoff(protected.text, question=QUESTION, structured=structured,
                                  events=tuple(protected.events))
    return handoff.synthesis_context.render(), protection


@pytest.mark.parametrize("key", ["vitals", "labs"])
@pytest.mark.parametrize("value", ["Harold Nkemdirim 44", "harold nkemdirim 44", "Nkemdirim Harold 44"])
def test_a_document_name_written_as_a_reading_name_never_reaches_the_payload(key, value) -> None:
    """HIGH-1: `harold_nkemdirim 44` slipped past `leaked_in`, which `findings` with the same text does not.

    HIGH-1 was closed by keeping the reading name UNFOLDED, so the egress assertion saw it and the channel was at
    PARITY with `findings`. SR-09 (P05) closes the channel instead: a name outside the closed reading vocabulary
    establishes nothing, so there is no reading to fold, to carry or to assert, and the egress assertion is no
    longer the only wall. That is strictly stronger than parity, and it is why this test no longer compares the two
    channels: the reading channel now carries nothing to compare.

    Recorded for the owner in reports/p3/egress_r3/EGRESS_R3_FINDINGS.md: the ADV20-5 review's HIGH-1 pin is
    revised here, in the same direction, not weakened. The non-vacuity assertion below keeps `findings` as the
    control, so this test still fails if the surname stops being recorded at all.
    """
    rendered, protection = _through_the_upload_path(DOCUMENT_WITH_NAME, {key: value})
    assert any(i.kind == "NAME" for i in protection.identifiers), "non-vacuity: the document name was recorded"
    assert "nkemdirim" not in rendered.lower() and "harold" not in rendered.lower()
    assert protection.leaked_in(rendered) == []
    reading = EffectiveProjection.resolve(extract(DOCUMENT_WITH_NAME), {key: value}).field(key)
    assert reading is not None and all("nkemdirim" not in v.lower() for v in reading.values)
    as_finding, finding_protection = _through_the_upload_path(DOCUMENT_WITH_NAME, {"findings": value})
    if value.lower().startswith("harold nkemdirim"):
        assert finding_protection.leaked_in(as_finding) != [], (
            "non-vacuity: the same text in findings is still flagged, so the wall under test is still armed")


@pytest.mark.parametrize("value", [
    "x 943,476,5919", "x 12.03.1950", "acct 12345678", "id 98765432 mg", "dob 1950/03/12", "dob 12Mar1950",
    "dob 12 03 1950", "weight 0113 496", "x 44 Nkemdirim", "potassium 2.8 Nkemdirim", "heart rate 44 bpm extra"])
def test_a_reading_is_a_short_name_a_small_number_and_a_known_unit(value: str) -> None:
    """MEDIUM-2: long digit runs, date shapes, numeric name tokens and free words as units establish nothing."""
    assert _case({"labs": value}).labs == {}


@pytest.mark.parametrize(("value", "expected"), [
    ("eGFR 46 mL/min/1.73m2", {"egfr": "46"}), ("MMSE 22/30", {"mmse": "22"}), ("creatinine 120 umol/L",
                                                                               {"creatinine": "120"}),
    ("ferritin 15 ug/L", {"ferritin": "15 ug/L"}), ("CRP <5 mg/L", {"CRP": "<5 mg/L"}),
])
def test_well_formed_readings_with_units_are_honoured(value: str, expected: dict[str, str]) -> None:
    assert _case({"labs": value}).labs == expected


@pytest.mark.parametrize(("key", "value", "expected"), [
    ("vitals", "pulse ox 98", {"pulse ox": "98"}), ("vitals", "pulse ox 98%", {"pulse ox": "98 %"}),
])
def test_only_an_exact_known_name_takes_the_extractors_canonical_name(key, value, expected) -> None:
    """MEDIUM-3: the extractor's loose patterns must not reclassify `pulse ox` as heart rate.

    `pulse ox` is in the closed reading vocabulary (SR-09) and is NOT an alias of `heart_rate`, which is the whole
    of MEDIUM-3: a known name the extractor would reclassify keeps the name the caller wrote.
    """
    assert getattr(_case({key: value}), key) == expected


@pytest.mark.parametrize(("key", "value"), [("vitals", "tempo 44"), ("labs", "nasal 140")])
def test_a_name_outside_the_closed_vocabulary_establishes_nothing(key, value) -> None:
    """SR-09 (senior review 2026-12-07), P05. These two were carried verbatim (`{"tempo": "44"}`) while the grammar
    admitted up to three FREE alphabetic tokens, which is how `labs: "Nkemdirim 5"` put a surname in the
    projection. They now establish nothing, exactly as a malformed entry does; MEDIUM-3's property - no
    reclassification of a name the extractor's loose patterns would capture - is asserted above, where it belongs.
    """
    assert getattr(_case({key: value}), key) == getattr(_case({}), key)


def test_every_canonical_reading_name_is_one_the_extractor_produces() -> None:
    """The alias table cannot drift from the extractor: each alias, written in a document, extracts to its name."""
    from mao.trust.handoff.effective import CANONICAL_READINGS

    samples = {"blood_pressure": "128/76", "temperature": "37.5", "weight": "70 kg", "inr": "2.5", "sodium": "139"}
    for kind, aliases in CANONICAL_READINGS.items():
        for alias, canonical in aliases.items():
            facts = extract(f"{alias} {samples.get(canonical, '44')}\n")
            assert canonical in dict(getattr(facts, kind)), (kind, alias, canonical)
