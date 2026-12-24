"""The 172 input-bearing adversarial probes (eval 0.2.1 s.5 A-F and U), at a 100% floor.

A probe with an expected output must match it exactly; a probe expecting a typed error must raise the contract's
typed error (s.14) and produce no assessment, with error text free of every value the probe names. Family A's 15
invariance groups must give identical outputs across all six exposure levels.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import pytest

from tests.applicability import harness as H

PROBES = H.input_probes()
EXPECTING_OUTPUT = [p for p in PROBES if not p["expected_typed_error"]]
EXPECTING_ERROR = [p for p in PROBES if p["expected_typed_error"]]


def test_the_split_is_148_outputs_and_24_typed_errors() -> None:
    assert (len(EXPECTING_OUTPUT), len(EXPECTING_ERROR)) == (148, 24)


@pytest.mark.parametrize("probe", EXPECTING_OUTPUT, ids=lambda p: p["id"])
def test_probe_output_matches_exactly(probe) -> None:
    assert H.run(probe).as_dict() == probe["expected"]


#: The rule each typed-error probe's recorded `trigger` names, as the engine's stable rule code. Matched in order;
#: every trigger must match exactly one entry, so a new or reworded trigger fails here instead of passing silently.
TRIGGER_RULES = (
    ("non-empty case age_group outside AGE_BANDS", "CASE_AGE_BAND"),
    ("profile population_age_groups member outside AGE_BANDS", "PROFILE_AGE_BAND"),
    ("case sex_if_relevant other than female/male", "CASE_SEX"),
    ("profile population_sex outside its declared literal", "PROFILE_SEX"),
    ("profile intervention `any`", "PROFILE_INTERVENTION_WILDCARD"),
    ("conditions-typed exclusion N-equal to a profile condition", "EXCLUSION_IS_PROFILE_CONDITION"),
    ("untyped or malformed exclusion", "EXCLUSION_MALFORMED"),
    ("exclusion field type other than allergies/conditions", "EXCLUSION_FIELD"),
    ("value is not a NAME", "INTENT_NOT_A_NAME"),
    ("more than 4 values", "INTENT_COUNT"),
    ("fewer than 1 value", "INTENT_COUNT"),
    ("provenance is not exactly caller_structured", "INTENT_PROVENANCE"),
    ("non-string value", "INTENT_VALUE_TYPE"),
    ("more than 4 WORDs", "INTENT_TOO_MANY_WORDS"),
    ("more than 64 characters", "INTENT_TOO_LONG"),
    ("wrong type", "INTENT_INTERVENTIONS_TYPE"),
)


def _expected_rule(trigger: str) -> str:
    matches = [rule for phrase, rule in TRIGGER_RULES if phrase in trigger]
    assert len(matches) == 1, trigger
    return matches[0]


@pytest.mark.parametrize("probe", EXPECTING_ERROR, ids=lambda p: p["id"])
def test_probe_raises_the_typed_error_with_value_free_text(probe) -> None:
    from mao.applicability import ApplicabilityInputError

    assert probe["expected"] is None and probe["expected_typed_error"]["assessment_produced"] is False
    produced: list[Any] = []
    with pytest.raises(ApplicabilityInputError) as raised:
        produced.append(H.run(probe))
    assert produced == []
    assert raised.value.rule == _expected_rule(probe["expected_typed_error"]["trigger"])
    text = str(raised.value) + repr(raised.value)
    for value in probe["expected_typed_error"]["error_text_must_not_contain"]:
        assert value not in text


@pytest.mark.parametrize("probe", [p for p in EXPECTING_ERROR if p["inputs"]["intent"] is not None
                                   and p["family"] in ("E", "F", "U")], ids=lambda p: p["id"])
def test_assess_revalidates_an_intent_that_bypassed_construction(probe) -> None:
    """A ResearchIntent forged past __post_init__ is still refused by assess itself."""
    from mao.applicability import ApplicabilityInputError, ResearchIntent, assess

    raw_case, raw_profile, raw_intent, ref = H.inputs_of(probe)
    forged = object.__new__(ResearchIntent)
    object.__setattr__(forged, "interventions", H._tupled(raw_intent["interventions"]))
    object.__setattr__(forged, "provenance", raw_intent["provenance"])
    with pytest.raises(ApplicabilityInputError):
        assess(H.build_case(raw_case), H.build_profile(raw_profile), forged, evidence_ref=ref)


def _family_a_groups() -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for probe in H.probes()["families"]["A"]:
        groups[probe["invariance_group"]].append(probe)
    return dict(groups)


def test_family_a_is_a_full_5_by_6_by_3_grid_in_15_groups_of_6() -> None:
    groups = _family_a_groups()
    assert len(groups) == 15 and all(len(members) == 6 for members in groups.values())
    for members in groups.values():
        assert sorted(p["grid"]["exposure"] for p in members) == ["E-a", "E-b", "E-c", "E-d", "E-e", "E-f"]


@pytest.mark.parametrize("group", sorted(_family_a_groups()))
def test_family_a_outputs_are_identical_across_the_six_exposure_levels(group) -> None:
    members = _family_a_groups()[group]
    produced = []
    for probe in members:
        out = H.run(probe).as_dict()
        assert out == probe["expected"]
        produced.append({k: v for k, v in out.items() if k != "evidence_ref"})
    assert all(item == produced[0] for item in produced)
    # the six levels really do differ in exposure, and in nothing else (E-a, the absent level, also omits the
    # field NAME from the context's `provenance` list; the engine reads neither)
    exposures = {tuple(p["inputs"]["case"]["medications_and_doses"]) for p in members}
    assert len(exposures) == 6
    stripped = [{**p["inputs"], "evidence_ref": None,
                 "case": {**p["inputs"]["case"], "medications_and_doses": None, "provenance": None}}
                for p in members]
    assert all(item == stripped[0] for item in stripped)
