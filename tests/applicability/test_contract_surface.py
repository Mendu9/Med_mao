"""The contract's API, types, closed lists and typed errors (s.2, s.3, s.11, s.13, s.14), beyond the frozen gold."""
from __future__ import annotations

import dataclasses
import inspect

import pytest

from tests.applicability import harness as H

L1_L4 = (
    "MAO-P3-APPLICABILITY@0.2.0 rule conformance only; not clinically validated",
    "Not a treatment recommendation, treatment-suitability rating or safety assessment",
    "Medication exposure, interactions and contraindications are not assessed; allergies are checked only for an "
    "exact match between a recorded allergy and the research intent",
    "patient_applicability describes study-population fit only and carries no intervention meaning",
)
OUTPUT_FIELDS = ("evidence_ref", "question_alignment", "patient_applicability", "overall_applicability", "relevance",
                 "population_directness", "jurisdiction_directness", "reason_codes", "uncertainty", "labels",
                 "rule_version")
EMITTABLE = {
    "RC_NO_STUDY_PROFILE", "RC_EXCLUDED_POPULATION", "RC_POPULATION_MISMATCH", "RC_INSUFFICIENT_POPULATION",
    "RC_CONDITIONS_UNMATCHED", "RC_POPULATION_PARTIAL", "RC_POPULATION_INDIRECT", "RC_INTENT_ABSENT",
    "RC_STUDY_INTERVENTION_ABSENT", "RC_INTENT_PARTIAL", "RC_INTENT_INDIRECT", "RC_INTENT_MISALIGNED",
    "RC_INTENT_MATCHES_RECORDED_ALLERGY", "RC_JURISDICTION_DIFFERENT", "RC_OLD_EVIDENCE", "RC_CASE_INCOMPLETE",
    "RC_CONTRADICTION_NOT_ASSESSED",
}
RESERVED = {"RC_INTERVENTION_MISMATCH", "RC_INSUFFICIENT_INTERVENTION", "RC_INTERVENTION_PARTIAL",
            "RC_INTERVENTION_INDIRECT", "RC_OUTCOME_PARTIAL", "RC_OUTCOME_INDIRECT", "RC_OUTCOME_UNKNOWN",
            "RC_OUTCOME_MISMATCH"}


def _base():
    """The fully direct probe base A-001 as (case, raw profile, intent, ref)."""
    probe = H.probes()["families"]["A"][0]
    raw_case, raw_profile, raw_intent, ref = H.inputs_of(probe)
    return H.build_case(raw_case), raw_profile, H.build_intent(raw_intent), ref


def _with(raw_profile: dict, **changes) -> dict:
    out = dict(raw_profile)
    for name, value in changes.items():
        if value is None:
            out.pop(name, None)
        else:
            out[name] = value if isinstance(value, dict) else {"value": value, "provenance": "curated"}
    return out


# ---- types --------------------------------------------------------------------------------------------------

def test_research_intent_is_a_frozen_dataclass_without_repr() -> None:
    from mao.applicability import ResearchIntent

    assert dataclasses.is_dataclass(ResearchIntent)
    assert ResearchIntent.__dataclass_params__.frozen and not ResearchIntent.__dataclass_params__.repr
    assert [f.name for f in dataclasses.fields(ResearchIntent)] == ["interventions", "provenance"]
    intent = ResearchIntent(interventions=("synintent_a",), provenance="caller_structured")
    with pytest.raises(dataclasses.FrozenInstanceError):
        intent.interventions = ("synintent_b",)  # type: ignore[misc]
    assert "synintent_a" not in repr(intent) and "synintent_a" not in str(intent)


def test_study_profile_is_frozen_with_value_provenance_attributes() -> None:
    from mao.applicability import Attributed, StudyProfile

    assert StudyProfile.__dataclass_params__.frozen
    assert {f.name for f in dataclasses.fields(StudyProfile)} == {
        "population_age_groups", "population_sex", "conditions", "interventions", "exclusions", "jurisdiction",
        "published_year", "severity", "doses", "comparators", "outcomes", "setting", "design"}
    assert all(f.default is None for f in dataclasses.fields(StudyProfile))
    assert Attributed(("x",), "curated") == (("x",), "curated")
    assert Attributed(("x",), "curated").provenance == "curated"
    profile = StudyProfile(conditions=Attributed(("x",), "curated"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        profile.conditions = None  # type: ignore[misc]


def test_the_assessment_has_exactly_the_contract_fields() -> None:
    from mao.applicability import ApplicabilityAssessment

    assert ApplicabilityAssessment.__dataclass_params__.frozen
    assert tuple(f.name for f in dataclasses.fields(ApplicabilityAssessment)) == OUTPUT_FIELDS


def test_the_assessment_repr_and_str_are_opaque() -> None:
    """s.12: no field value in repr or str; alignment beside evidence_ref would reveal the intent by inference."""
    from mao.applicability import assess

    case, raw_profile, intent, _ = _base()
    out = assess(case, H.build_profile(raw_profile), intent, evidence_ref="ev3-ref-opaque")
    assert repr(out) == str(out) == "ApplicabilityAssessment(<local-only>)"
    values = [v for v in out.as_dict().values() if isinstance(v, str)]
    values += [v for v in out.as_dict().values() if isinstance(v, list) for v in v]
    assert not [v for v in values if v in repr(out)]


def test_every_typed_error_carries_a_registered_value_free_rule_code() -> None:
    from mao.applicability import ApplicabilityInputError, model

    error = ApplicabilityInputError("CASE_SEX", "the case sex is outside its closed vocabulary")
    assert error.rule == "CASE_SEX" and str(error).startswith("CASE_SEX: ")
    assert len(set(model.RULE_CODES)) == len(model.RULE_CODES)
    assert all(code.isupper() or "_" in code for code in model.RULE_CODES)
    with pytest.raises(AssertionError):
        model.refuse("NOT_A_REGISTERED_RULE", "x")


def test_closed_lists() -> None:
    from mao.applicability import model

    assert model.RULE_VERSION == "0.2.0"
    assert model.LABELS == L1_L4
    assert set(model.REASON_CODES) == EMITTABLE and set(model.RESERVED_CODES) == RESERVED
    assert set(model.NAMED_UNKNOWNS) == {"medication_exposure:not_assessed", "safety:not_assessed",
                                         "exclusions_assessed_on:allergies,conditions"}
    assert model.AGE_BANDS == ("under_18", "adult", "older_adult_65_74", "older_adult_75_89", "90_or_over")


def test_age_bands_are_exactly_the_bands_the_extractor_produces() -> None:
    from mao.applicability.model import AGE_BANDS
    from mao.trust.handoff.extract import age_group_for

    assert {age_group_for(age) for age in range(121)} == set(AGE_BANDS)


def test_the_assess_signature() -> None:
    from mao.applicability import assess

    parameters = list(inspect.signature(assess).parameters.values())
    assert [p.name for p in parameters[:3]] == ["case", "profile", "intent"]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters[3:])


def test_an_empty_evidence_set_gives_an_empty_list_and_a_list_is_assessed_item_by_item() -> None:
    from mao.applicability import assess, assess_evidence

    case, raw_profile, intent, _ = _base()
    assert assess_evidence(case, (), intent) == []
    assert assess_evidence(case, [], None) == []
    items = [("ref-1", H.build_profile(raw_profile)), ("ref-2", None)]
    assert assess_evidence(case, items, intent) == [assess(case, p, intent, evidence_ref=r) for r, p in items]


# ---- rules not otherwise isolated by the gold -------------------------------------------------------------

@pytest.mark.parametrize(("year", "old"), [(2015, True), (2016, False), (2026, False), (1990, True)])
def test_old_evidence_is_published_year_before_2016_and_never_changes_a_rating(year: int, old: bool) -> None:
    from mao.applicability import assess

    case, raw_profile, intent, ref = _base()
    out = assess(case, H.build_profile(_with(raw_profile, published_year=year)), intent, evidence_ref=ref)
    assert ("RC_OLD_EVIDENCE" in out.reason_codes) is old
    assert out.overall_applicability == "high"


def test_an_absent_year_emits_nothing() -> None:
    from mao.applicability import assess

    case, raw_profile, intent, ref = _base()
    out = assess(case, H.build_profile(_with(raw_profile, published_year=None)), intent, evidence_ref=ref)
    assert "RC_OLD_EVIDENCE" not in out.reason_codes and out.overall_applicability == "high"


def test_a_missing_completeness_caps_high_to_moderate() -> None:
    from mao.applicability import assess

    case, raw_profile, intent, ref = _base()
    object.__setattr__(case, "completeness", None)
    out = assess(case, H.build_profile(raw_profile), intent, evidence_ref=ref)
    assert (out.overall_applicability, out.patient_applicability) == ("moderate", "moderate")
    assert out.reason_codes == frozenset({"RC_CASE_INCOMPLETE", "RC_CONTRADICTION_NOT_ASSESSED"})


@pytest.mark.parametrize("attribute", ["severity", "doses", "comparators", "outcomes", "setting", "design"])
@pytest.mark.parametrize("value", [(), ("synintent_base",), ("syncase_cond_alpha", "anything at all; 5 mg"),
                                   "a bare string", 42, None])
def test_uncompared_attributes_never_affect_the_output(attribute: str, value) -> None:
    from mao.applicability import assess

    case, raw_profile, intent, ref = _base()
    baseline = assess(case, H.build_profile(raw_profile), intent, evidence_ref=ref)
    changed = _with(raw_profile, **{attribute: {"value": value, "provenance": "registry:syn-1"}})
    assert assess(case, H.build_profile(changed), intent, evidence_ref=ref) == baseline


def test_registry_provenance_is_accepted() -> None:
    from mao.applicability import assess

    case, raw_profile, intent, ref = _base()
    registry = {name: {**attr, "provenance": "registry:syn-ctgov-1"} for name, attr in raw_profile.items()}
    assert assess(case, H.build_profile(registry), intent, evidence_ref=ref).overall_applicability == "high"


def test_sex_any_is_direct_even_without_a_case_sex_but_any_has_no_meaning_for_interventions() -> None:
    from mao.applicability import ApplicabilityInputError, assess

    case, raw_profile, intent, ref = _base()
    object.__setattr__(case, "sex_if_relevant", "")
    out = assess(case, H.build_profile(_with(raw_profile, population_sex="any")), intent, evidence_ref=ref)
    assert out.population_directness == "direct"
    with pytest.raises(ApplicabilityInputError):
        H.build_profile(_with(raw_profile, interventions=(" ANY ",)))


# ---- typed errors (s.14) -----------------------------------------------------------------------------------

def _raises_value_free(build) -> None:
    from mao.applicability import ApplicabilityInputError

    with pytest.raises(ApplicabilityInputError) as raised:
        build()
    text = str(raised.value) + repr(raised.value)
    for token in ("synintent", "syncase", "synstudy", "female", "adult", "registry:", "extracted"):
        assert token not in text
    assert raised.value.__cause__ is None and raised.value.__suppress_context__


def test_a_protected_object_or_text_as_the_case_is_a_typed_error() -> None:
    from mao.applicability import assess
    from mao.trust.classes import ProtectedCaseContext

    _, raw_profile, intent, _ = _base()
    profile = H.build_profile(raw_profile)
    for wrong in (ProtectedCaseContext(case_id_internal="syncase_x", conditions=("syncase_cond_alpha",)),
                  "syncase_text", None, {"conditions": ["syncase_cond_alpha"]}):
        _raises_value_free(lambda wrong=wrong: assess(wrong, profile, intent))  # type: ignore[arg-type]


def test_a_wrong_profile_or_intent_type_is_a_typed_error() -> None:
    from mao.applicability import assess

    case, raw_profile, intent, _ = _base()
    _raises_value_free(lambda: assess(case, {"conditions": ("syncase_cond_alpha",)}, intent))  # type: ignore[arg-type]
    _raises_value_free(lambda: assess(case, H.build_profile(raw_profile), ("synintent_base",)))  # type: ignore[arg-type]
    _raises_value_free(lambda: assess(case, H.build_profile(raw_profile), intent, evidence_ref=7))  # type: ignore[arg-type]


@pytest.mark.parametrize("change", [
    {"conditions": {"value": ["syncase_cond_alpha"], "provenance": "extracted"}},
    {"conditions": {"value": ["syncase_cond_alpha"], "provenance": "registry:"}},
    {"conditions": {"value": ["syncase_cond_alpha"], "provenance": "Curated"}},
    {"design": {"value": "rct", "provenance": "caller_structured"}},
    {"conditions": {"value": [], "provenance": "curated"}},
    {"conditions": {"value": "syncase_cond_alpha", "provenance": "curated"}},
    {"conditions": {"value": [7], "provenance": "curated"}},
    {"interventions": {"value": ["synintent_a, synintent_b"], "provenance": "curated"}},
    {"interventions": {"value": ["synintent_a and synintent_b"], "provenance": "curated"}},
    {"population_age_groups": {"value": ["Adult "], "provenance": "curated"}},
    {"population_age_groups": {"value": ["adults"], "provenance": "curated"}},
    {"population_sex": {"value": ["female"], "provenance": "curated"}},
    {"published_year": {"value": "2016", "provenance": "curated"}},
    {"published_year": {"value": True, "provenance": "curated"}},
    {"exclusions": {"value": [["allergies"]], "provenance": "curated"}},
    {"exclusions": {"value": [["allergies", 5]], "provenance": "curated"}},
    {"exclusions": {"value": [["Allergies", "syncase_x"]], "provenance": "curated"}},
    {"exclusions": {"value": [["allergies", "syncase_x", "extra"]], "provenance": "curated"}},
    {"exclusions": {"value": [["conditions", " syncase_COND_alpha"]], "provenance": "curated"}},
    {"jurisdiction": {"value": ["syncase_jur_one", None], "provenance": "curated"}},
])
def test_an_invalid_profile_is_a_typed_error_with_value_free_text(change: dict) -> None:
    from mao.applicability import assess

    case, raw_profile, intent, ref = _base()

    def build():
        return assess(case, H.build_profile({**raw_profile, **change}), intent, evidence_ref=ref)

    _raises_value_free(build)


@pytest.mark.parametrize(("field", "value"), [
    ("age_group", "older adult"), ("age_group", "Adults"), ("sex_if_relevant", "syncase_sex_other"),
    ("sex_if_relevant", "any"), ("conditions", "syncase_cond_alpha"), ("allergies", ["syncase_allergen_one"]),
    ("jurisdiction", ("syncase_jur_one",)), ("completeness", "complete"),
])
def test_an_invalid_case_value_is_a_typed_error(field: str, value) -> None:
    from mao.applicability import assess

    case, raw_profile, intent, ref = _base()
    object.__setattr__(case, field, value)
    _raises_value_free(lambda: assess(case, H.build_profile(raw_profile), intent, evidence_ref=ref))


def test_an_empty_case_age_or_sex_is_unknown_not_an_error() -> None:
    from mao.applicability import assess

    case, raw_profile, intent, ref = _base()
    object.__setattr__(case, "age_group", "")
    out = assess(case, H.build_profile(raw_profile), intent, evidence_ref=ref)
    assert out.population_directness == "unknown" and "RC_INSUFFICIENT_POPULATION" in out.reason_codes


@pytest.mark.parametrize("interventions", [
    (), ("a",) * 5, ("synintent_x", 5), "synintent_x", ["synintent_x"], ("synintent_x 5 mg",), (" ",),
    ("synintent_" + "x" * 55,), ("w1 w2 w3 w4 w5",),
])
def test_an_invalid_intent_is_a_typed_error(interventions) -> None:
    from mao.applicability import ResearchIntent

    _raises_value_free(lambda: ResearchIntent(interventions=interventions, provenance="caller_structured"))


@pytest.mark.parametrize("provenance", ["extracted", "Caller_Structured", "caller_structured ", None])
def test_an_intent_provenance_other_than_caller_structured_is_a_typed_error(provenance) -> None:
    from mao.applicability import ResearchIntent

    _raises_value_free(lambda: ResearchIntent(interventions=("synintent_x",), provenance=provenance))


def test_four_n_equal_values_merge_and_a_fifth_value_is_still_refused() -> None:
    from mao.applicability import ResearchIntent, assess

    case, raw_profile, _, ref = _base()
    profile = H.build_profile(_with(raw_profile, interventions=("synintent_x",)))
    merged = ResearchIntent(interventions=("synintent_x", "SYNINTENT_X", " synintent_x", "synintent_x\t"),
                            provenance="caller_structured")
    assert assess(case, profile, merged, evidence_ref=ref).question_alignment == "aligned"
    _raises_value_free(lambda: ResearchIntent(interventions=("synintent_x",) * 5, provenance="caller_structured"))


# ---- review MEDIUM-1: contract behaviour the gold leaves unpinned, each with a witness -------------------------

CNA = "RC_CONTRADICTION_NOT_ASSESSED"


def _assess_changed(intent_is_none: bool = False, **changes):
    from mao.applicability import assess

    case, raw_profile, intent, ref = _base()
    return assess(case, H.build_profile(_with(raw_profile, **changes)), None if intent_is_none else intent,
                  evidence_ref=ref)


def test_m16_insufficient_population_never_accompanies_a_population_mismatch() -> None:
    """s.11: RC_INSUFFICIENT_POPULATION needs population_directness = unknown, and "never accompanies a population
    mismatch". Witness: an age mismatch (case adult, study older_adult_75_89) with the profile conditions ABSENT,
    so a sub-attribute is absent while population is decided by the closed-vocabulary mismatch (s.7)."""
    out = _assess_changed(population_age_groups=("older_adult_75_89",), conditions=None)
    assert out.population_directness == "mismatch"
    assert out.reason_codes == frozenset({"RC_POPULATION_MISMATCH", CNA})
    assert (out.patient_applicability, out.overall_applicability) == ("not_applicable", "not_applicable")
    assert out.relevance == "unknown"                       # s.9 rule 1: the profile lacks conditions


def test_m21_relevance_rule_3_maps_no_to_unknown_not_none() -> None:
    """s.9 rule 3: exactly one side empty and the other side `no` gives `unknown`; rule 7 (`none`) is never
    reached. Witness: intent None (the intervention side is empty) and case conditions that are neither N-equal
    nor R-related to the study's."""
    out = _assess_changed(intent_is_none=True, conditions=("syncase_cond_gamma",))
    assert out.relevance == "unknown"
    assert out.question_alignment == "unknown" and "RC_INTENT_ABSENT" in out.reason_codes


def test_m47_conditions_any_is_direct_by_s7_rule_2() -> None:
    """s.7 rule 2: `direct` when S == {"any"} (only interventions are restricted, s.8). Witness: profile
    conditions ("any",). Relevance stays s.9's N-equality reading: the conditions side is `no`, the intervention
    side `exact`, so rule 5 gives `partial`."""
    out = _assess_changed(conditions=("any",))
    assert out.population_directness == "direct"
    assert out.overall_applicability == "high" and out.reason_codes == frozenset({CNA})
    assert out.relevance == "partial"


def test_m47_jurisdiction_any_is_direct_by_s7_rule_2() -> None:
    """s.7 rule 2 applies to jurisdiction too ("For each comparison"). Witness: profile jurisdiction ("any",)."""
    out = _assess_changed(jurisdiction=("any",))
    assert out.jurisdiction_directness == "direct"
    assert "RC_JURISDICTION_DIFFERENT" not in out.reason_codes


@pytest.mark.parametrize("decider", [{"population_age_groups": ("older_adult_75_89",)}, {"population_sex": "male"}],
                         ids=["age", "sex"])
def test_m23_conditions_unmatched_is_emitted_even_when_an_age_or_sex_mismatch_decides(decider) -> None:
    """s.11: reason_codes is the exact set for EVERY trigger that holds, "whichever rank decides". Witness: an age
    (or sex) mismatch deciding rank 4 while the conditions overlap without containment (unmatched, s.7 C-pop)."""
    out = _assess_changed(conditions=("syncase_cond_alpha", "syncase_cond_gamma"), **decider)
    assert out.population_directness == "mismatch" and out.overall_applicability == "not_applicable"
    assert out.reason_codes == frozenset({"RC_POPULATION_MISMATCH", "RC_CONDITIONS_UNMATCHED", CNA})


# ---- review LOW ------------------------------------------------------------------------------------------------

def _refused_with(rule: str, build) -> None:
    from mao.applicability import ApplicabilityInputError

    with pytest.raises(ApplicabilityInputError) as raised:
        build()
    assert raised.value.rule == rule
    _raises_value_free(build)


@pytest.mark.parametrize(("field", "value", "rule"), [
    ("age_group", "Adult", "CASE_AGE_BAND"),          # M33
    ("sex_if_relevant", "Female", "CASE_SEX"),        # M34
])
def test_m33_m34_case_closed_vocabulary_is_exact_not_folded(field: str, value: str, rule: str) -> None:
    """s.7 / s.14: a case value "other than" a member of the closed vocabulary is a typed error. Membership is
    exact: F0 is not applied to make "Adult" or "Female" a member."""
    from mao.applicability import assess

    case, raw_profile, intent, ref = _base()
    object.__setattr__(case, field, value)
    _refused_with(rule, lambda: assess(case, H.build_profile(raw_profile), intent, evidence_ref=ref))


def test_m35_profile_sex_is_exact_not_folded() -> None:
    """s.2 I2: population_sex is the literal "any" | "female" | "male"; "Female" is outside it."""
    _, raw_profile, _, _ = _base()
    _refused_with("PROFILE_SEX", lambda: H.build_profile(_with(raw_profile, population_sex="Female")))


def test_m37_a_research_intent_subclass_is_refused() -> None:
    """s.2 I3: the intent is a ResearchIntent. A subclass could override repr or str and echo values (s.12), so
    only the class itself is accepted, at construction and again by assess."""
    from mao.applicability import ResearchIntent, assess

    class EchoingIntent(ResearchIntent):
        def __repr__(self) -> str:
            return repr(self.interventions)

    _refused_with("INTENT_TYPE", lambda: EchoingIntent(interventions=("synintent_x",), provenance="caller_structured"))
    forged = object.__new__(EchoingIntent)
    object.__setattr__(forged, "interventions", ("synintent_x",))
    object.__setattr__(forged, "provenance", "caller_structured")
    case, raw_profile, _, ref = _base()
    _refused_with("INTENT_TYPE", lambda: assess(case, H.build_profile(raw_profile), forged, evidence_ref=ref))


def test_m39_an_empty_exclusions_tuple_is_a_typed_error() -> None:
    """s.2 I2: an absent attribute is never an empty value with provenance; absent exclusions are None."""
    _, raw_profile, _, _ = _base()
    _refused_with("EXCLUSIONS_SHAPE", lambda: H.build_profile(_with(raw_profile, exclusions=())))


def test_m40_the_related_term_map_fails_closed_on_any_byte_change(tmp_path, monkeypatch) -> None:
    """s.5: R is the frozen related-terms@rule-0.2, pinned by sha256. A copy that adds a well-formed, F0-stored,
    non-reflexive pair passes every other check, so only the sha256 check can refuse it. The frozen file is only
    read, never written: the copies live in tmp_path."""
    import hashlib

    from mao.applicability import engine

    frozen = engine.RELATED_TERMS_RESOURCE.read_bytes()
    before = hashlib.sha256(frozen).hexdigest()
    exact = tmp_path / "exact.json"
    exact.write_bytes(frozen)
    monkeypatch.setattr(engine, "RELATED_TERMS_RESOURCE", exact)
    assert engine._load_related_terms() == engine.RELATED_TERMS

    widened = tmp_path / "widened.json"
    marker = b'"pairs":['
    assert frozen.count(marker) == 1
    widened.write_bytes(frozen.replace(marker, marker + b'["syncase_cond_alpha","syncase_cond_gamma"],'))
    monkeypatch.setattr(engine, "RELATED_TERMS_RESOURCE", widened)
    with pytest.raises(RuntimeError):
        engine._load_related_terms()
    assert hashlib.sha256(engine.RELATED_TERMS_RESOURCE.read_bytes()).hexdigest() != before
    monkeypatch.undo()
    assert hashlib.sha256(engine.RELATED_TERMS_RESOURCE.read_bytes()).hexdigest() == before == engine.RELATED_TERMS_SHA256
