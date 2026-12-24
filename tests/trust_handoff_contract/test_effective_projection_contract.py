"""Phase 2 U-3 B (AR20-2 / ADV20-4 / AR20-3): the measure side no longer guesses provenance, the dead helpers are
retired, and the attribution that matters is unchanged. Outside tests/trust, which is a registered Phase-1 corpus that must stay byte-identical."""
from __future__ import annotations

import pytest

from mao.trust.handoff import effective as E
from mao.trust.handoff.compiler import case_from_facts
from mao.trust.handoff.effective import CALLER_ONLY, EXTRACT_BACKED, EffectiveProjection
from mao.trust.handoff.extract import extract

LETTER = (
    "Complete heart block\n"
    "Penicillin allergy - anaphylaxis\n"
    "Warfarin 5mg od\n"
    "Donepezil 5mg nocte\n"
    "Patient aged 78 with dizziness on standing\n"
    "HR 36\n"
)
QUESTION = "Is donepezil safe for this patient?"

POPULATION = [
    {},
    {"age": "78"},
    {"age": "41"},
    {"age": "not a number"},
    {"medications": "bisoprolol 2.5 mg"},
    {"medications": "Warfarin 5mg od; Donepezil 5mg nocte"},
    {"findings": "dizziness on standing"},
    {"findings": "syncope; syncope"},
    {"conditions": "AF; CKD", "allergies": "penicillin"},
    {"findings": " ; ; "},
]


def test_the_dead_helpers_stay_retired() -> None:
    """`source_for()` and `displaced()` had no reader anywhere (AR20-3)."""
    assert not hasattr(EffectiveProjection, "source_for")
    assert not hasattr(EffectiveProjection, "displaced")


@pytest.mark.parametrize("structured", POPULATION)
def test_the_measure_side_never_claims_a_provenance_it_cannot_know(structured: dict[str, str]) -> None:
    """AR20-2 / ADV20-4: `of_case` reports UNDETERMINED or ABSENT, never a guessed origin."""
    facts = extract(LETTER, question=QUESTION)
    compiled = EffectiveProjection.of_case(case_from_facts(facts, structured=structured, question=QUESTION), facts)
    for field in compiled.fields:
        expected = E.FieldSource.UNDETERMINED if field.values else E.FieldSource.ABSENT
        assert field.source is expected, field.name


@pytest.mark.parametrize("structured", POPULATION)
def test_the_build_side_records_where_each_value_came_from(structured: dict[str, str]) -> None:
    facts = extract(LETTER, question=QUESTION)
    resolved = EffectiveProjection.resolve(facts, structured)
    for field in resolved.fields:
        assert field.source is not E.FieldSource.UNDETERMINED, field.name
        if not field.values:
            assert field.source is E.FieldSource.ABSENT, field.name


@pytest.mark.parametrize("structured", POPULATION)
def test_build_and_measure_sides_agree_on_values_and_displacement(structured: dict[str, str]) -> None:
    facts = extract(LETTER, question=QUESTION)
    case = case_from_facts(facts, structured=structured, question=QUESTION)
    resolved = EffectiveProjection.resolve(facts, structured)
    compiled = EffectiveProjection.of_case(case, facts)
    for name in EXTRACT_BACKED + CALLER_ONLY:
        built, measured = resolved.field(name), compiled.field(name)
        assert built is not None and measured is not None, name
        assert built.values == measured.values, name
        assert built.displaced == measured.displaced, name


def test_a_displacing_override_is_recorded_and_its_span_is_unresolved() -> None:
    facts = extract(LETTER, question=QUESTION)
    case = case_from_facts(facts, structured={"medications": "bisoprolol 2.5 mg"}, question=QUESTION)
    compiled = EffectiveProjection.of_case(case, facts)
    medications = compiled.field("medications")
    assert medications is not None and medications.values == ("bisoprolol 2.5 mg",)
    assert medications.displaced, "the extracted medications the payload no longer shows are recorded"
    report = facts.accounted_against(compiled.represents)
    unresolved = " ".join(report.unresolved_text())
    assert "Warfarin" in unresolved or "Donepezil" in unresolved


@pytest.mark.parametrize(("field", "value"), [("", "x"), ("medications", ""), ("not_a_field", "x")])
def test_represents_still_fails_closed(field: str, value: str) -> None:
    facts = extract(LETTER, question=QUESTION)
    compiled = EffectiveProjection.of_case(case_from_facts(facts, question=QUESTION), facts)
    assert compiled.represents(field, value) is False
