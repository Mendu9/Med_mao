"""The MAO-P3-APPLICABILITY@0.2.0 rules: population, jurisdiction, alignment, relevance, precedence and codes.

    assess(case, profile, intent) -> ApplicabilityAssessment

Pure, deterministic functions over the standard library. No model, terminology service, network call, fuzzy
matching, logging or persistence. The case fields read are exactly `age_group`, `sex_if_relevant`, `conditions`,
`allergies`, `jurisdiction` and `completeness` (contract s.2 I1); the medication field is never read, and no
intent is ever derived from the clinical question, findings or any narrative (s.8).

The related-term map R is the frozen `related-terms@rule-0.2`, read once at import from the byte-identical copy
shipped as package data (`mao/applicability/related_terms_rule_0_2.json`, SR-05), and refused unless its bytes have
the pinned sha256 and every term is already stored after F0 (s.5). The frozen EV-3 evidence copy stays in the
repository's report tree; tests/applicability/test_packaged_map.py holds the two byte-identical.

This is synthetic rule conformance only: not clinical validation, a treatment recommendation, a
treatment-suitability rating or a safety assessment (L1, L2).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from importlib import resources
from typing import NamedTuple

from mao.applicability import model as M
from mao.applicability import normalise
from mao.trust.classes import SafeSynthesisContext

#: Package data, so a wheel or other non-editable install carries it (setup.py package_data).
RELATED_TERMS_RESOURCE = resources.files("mao.applicability").joinpath("related_terms_rule_0_2.json")
RELATED_TERMS_SHA256 = "2f759eb95269b8f5c05c8ecfabbe7624803aa8994fef557d5a07be7bab9cef8b"
RELATED_TERMS_ID = "related-terms@rule-0.2"

#: O2 (owner choice): evidence is old exactly when published_year < reference_year - N. The clock is never read.
REFERENCE_YEAR = 2026
OLD_EVIDENCE_YEARS = 10


def _load_related_terms() -> frozenset[frozenset[str]]:
    data = RELATED_TERMS_RESOURCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != RELATED_TERMS_SHA256:
        raise RuntimeError("the related-term map is not the frozen related-terms@rule-0.2 bytes")
    document = json.loads(data.decode("utf-8"))
    if document["map_id"] != RELATED_TERMS_ID:
        raise RuntimeError("the related-term map is not related-terms@rule-0.2")
    pairs = set()
    for left, right in document["pairs"]:
        if normalise.N(left) != left or normalise.N(right) != right:
            raise RuntimeError("the related-term map is not stored after F0")
        if left == right:
            raise RuntimeError("the related-term map lists a reflexive pair")
        pairs.add(frozenset((left, right)))
    return frozenset(pairs)


#: R: unordered pairs; symmetric, non-transitive and never reflexive (s.5).
RELATED_TERMS = _load_related_terms()


def related(left: str, right: str) -> bool:
    return left != right and frozenset((left, right)) in RELATED_TERMS


# ---------------------------------------------------------------------------------------------------------------
# s.7 set relations
# ---------------------------------------------------------------------------------------------------------------

def _accounted(element: str, other: frozenset[str]) -> bool:
    return element in other or any(related(element, candidate) for candidate in other)


def compare(case_set: frozenset[str], study_set: frozenset[str], *, sex: bool = False,
            interventions: bool = False) -> str:
    """The s.7 rules 0-5; `interventions` applies the s.8 restriction (rule 2 is only equality)."""
    if sex and study_set == {"any"}:
        return "direct"                                                        # rule 0
    if not case_set or not study_set:
        return "unknown"                                                       # rule 1
    if case_set == study_set or (not interventions and study_set == {"any"}):
        return "direct"                                                        # rule 2
    if case_set < study_set or study_set < case_set:
        return "partial"                                                       # rule 3
    if all(_accounted(c, study_set) for c in case_set) and all(_accounted(s, case_set) for s in study_set):
        if (case_set - study_set) or (study_set - case_set):
            return "indirect"                                                  # rule 4
    return "mismatch"                                                          # rule 5


_DIRECTNESS_ORDER = ("direct", "partial", "indirect")
_RATING_ORDER = ("high", "moderate", "low")
_POPULATION_RATING = {"direct": "high", "partial": "moderate", "indirect": "low"}
_ALIGNMENT_RATING = {"aligned": "high", "partial": "moderate", "indirect": "low"}
_ALIGNMENT = {"direct": "aligned", "partial": "partial", "indirect": "indirect", "mismatch": "misaligned"}
_ALIGNMENT_CODE = {"partial": M.RC_INTENT_PARTIAL, "indirect": M.RC_INTENT_INDIRECT,
                   "misaligned": M.RC_INTENT_MISALIGNED}


def _worst(values: Sequence[str], order: Sequence[str]) -> str:
    return max(values, key=order.index)


class Population(NamedTuple):
    directness: str
    any_absent: bool
    conditions_unmatched: bool


def population(case: _Case, study: M.Study) -> Population:
    """s.7 population: age, sex and conditions, combined; a conditions mismatch is `unmatched` (C-pop)."""
    age = compare(case.age, study.age_groups or frozenset())
    sex = compare(case.sex, study.sex or frozenset(), sex=True)
    conditions = compare(case.conditions, study.conditions or frozenset())
    unmatched = conditions == "mismatch"
    subs = (age, sex, conditions)
    if "mismatch" in (age, sex):
        directness = "mismatch"
    elif "unknown" in subs or unmatched:
        directness = "unknown"
    else:
        directness = _worst(subs, _DIRECTNESS_ORDER)
    return Population(directness, "unknown" in subs, unmatched)


# ---------------------------------------------------------------------------------------------------------------
# s.9 relevance
# ---------------------------------------------------------------------------------------------------------------

def _side(values: frozenset[str], study_set: frozenset[str]) -> str:
    if not values:
        return "empty"
    if values & study_set:
        return "exact"
    if any(related(v, s) for v in values for s in study_set):
        return "related"
    return "no"


def relevance(case_conditions: frozenset[str], intent: frozenset[str], study: M.Study) -> str:
    if not study.conditions or not study.interventions:
        return "unknown"                                                       # rule 1
    sides = (_side(case_conditions, study.conditions), _side(intent, study.interventions))
    if sides == ("empty", "empty"):
        return "unknown"                                                       # rule 2
    if "empty" in sides:
        other = sides[0] if sides[1] == "empty" else sides[1]
        return {"exact": "partial", "related": "indirect", "no": "unknown"}[other]   # rule 3
    if sides == ("exact", "exact"):
        return "direct"                                                        # rule 4
    if "exact" in sides:
        return "partial"                                                       # rule 5
    if "related" in sides:
        return "indirect"                                                      # rule 6
    return "none"                                                              # rule 7


# ---------------------------------------------------------------------------------------------------------------
# The case, validated (s.2 I1, s.7, s.14)
# ---------------------------------------------------------------------------------------------------------------

class _Case(NamedTuple):
    age: frozenset[str]
    sex: frozenset[str]
    conditions: frozenset[str]
    allergies: frozenset[str]
    jurisdiction: frozenset[str]
    incomplete: bool


def _tuple_of_strings(value: object, message: str) -> tuple[str, ...]:
    if type(value) is not tuple or not all(isinstance(item, str) for item in value):
        M.refuse("CASE_FIELD_TYPE", message)
    return value


def _case_of(case: object) -> _Case:
    if not isinstance(case, SafeSynthesisContext):
        M.refuse("CASE_TYPE", "the case is not a SafeSynthesisContext (a protected context or text is never a case)")
    age_group = case.age_group
    if not isinstance(age_group, str) or (age_group and age_group not in M.AGE_BANDS):
        M.refuse("CASE_AGE_BAND", "the case age group is outside AGE_BANDS")
    sex = case.sex_if_relevant
    if not isinstance(sex, str) or (sex and sex not in M.CASE_SEXES):
        M.refuse("CASE_SEX", "the case sex is outside its closed vocabulary")
    conditions = _tuple_of_strings(case.conditions, "the case conditions are not a tuple of strings")
    allergies = _tuple_of_strings(case.allergies, "the case allergies are not a tuple of strings")
    jurisdiction = case.jurisdiction
    if not isinstance(jurisdiction, str):
        M.refuse("CASE_FIELD_TYPE", "the case jurisdiction is not a string")
    completeness = case.completeness
    if completeness is None:
        incomplete = True
    else:
        try:
            unresolved = completeness.unresolved
        except AttributeError:
            M.refuse("CASE_COMPLETENESS", "the case completeness carries no unresolved count")
        if type(unresolved) is not int or unresolved < 0:
            M.refuse("CASE_COMPLETENESS", "the case completeness unresolved count is not a non-negative integer")
        incomplete = unresolved > 0
    juris = normalise.N(jurisdiction)
    return _Case(
        age=frozenset({age_group}) if age_group else frozenset(),
        sex=frozenset({sex}) if sex else frozenset(),
        conditions=normalise.normalised_set(conditions),
        allergies=normalise.normalised_set(allergies),
        jurisdiction=frozenset({juris}) if juris else frozenset(),
        incomplete=incomplete,
    )


# ---------------------------------------------------------------------------------------------------------------
# s.10 precedence and s.11 codes
# ---------------------------------------------------------------------------------------------------------------

def _capped(rating: str, incomplete: bool) -> str:
    return "moderate" if incomplete and rating == "high" else rating


def _assemble(**parts: object) -> M.ApplicabilityAssessment:
    """The one place an assessment is built (a seam the privacy tests induce an engine error at)."""
    return M.ApplicabilityAssessment(**parts)  # type: ignore[arg-type]


def _without_profile(case: _Case, intent: frozenset[str], ref: str) -> tuple[M.ApplicabilityAssessment, dict]:
    """Rank 2 / P2: no comparison is made; its own exact code set (s.11)."""
    codes = {M.RC_NO_STUDY_PROFILE, M.RC_CONTRADICTION_NOT_ASSESSED}
    if case.incomplete:
        codes.add(M.RC_CASE_INCOMPLETE)
    if intent & case.allergies:
        codes.add(M.RC_INTENT_MATCHES_RECORDED_ALLERGY)
    assessment = _assemble(
        evidence_ref=ref, question_alignment="unknown", patient_applicability="abstain",
        overall_applicability="abstain", relevance="unknown", population_directness="unknown",
        jurisdiction_directness="unknown", reason_codes=frozenset(codes),
        uncertainty=frozenset({M.MEDICATION_EXPOSURE_NOT_ASSESSED, M.SAFETY_NOT_ASSESSED}),
    )
    return assessment, {"overall": "2", "patient": "P2"}


def _alignment(intent: frozenset[str] | None, study: M.Study) -> tuple[str, set[str]]:
    codes = set()
    if intent is None:
        codes.add(M.RC_INTENT_ABSENT)
    if not study.interventions:
        codes.add(M.RC_STUDY_INTERVENTION_ABSENT)
    if codes:
        return "unknown", codes
    alignment = _ALIGNMENT[compare(intent, study.interventions, interventions=True)]
    if alignment in _ALIGNMENT_CODE:
        codes.add(_ALIGNMENT_CODE[alignment])
    return alignment, codes


def _with_profile(case: _Case, study: M.Study, intent: frozenset[str] | None,
                  ref: str) -> tuple[M.ApplicabilityAssessment, dict]:
    names = intent or frozenset()
    excluded = any(term in (case.allergies if kind == "allergies" else case.conditions)
                   for kind, term in (study.exclusions or ()))
    pop = population(case, study)
    alignment, codes = _alignment(intent, study)
    jurisdiction = compare(case.jurisdiction, study.jurisdiction or frozenset())
    allergy = bool(names & case.allergies)

    codes.add(M.RC_CONTRADICTION_NOT_ASSESSED)
    triggers = (
        (excluded, M.RC_EXCLUDED_POPULATION),
        (pop.directness == "mismatch", M.RC_POPULATION_MISMATCH),
        (pop.directness == "unknown" and pop.any_absent, M.RC_INSUFFICIENT_POPULATION),
        (pop.conditions_unmatched, M.RC_CONDITIONS_UNMATCHED),
        (pop.directness == "partial", M.RC_POPULATION_PARTIAL),
        (pop.directness == "indirect", M.RC_POPULATION_INDIRECT),
        (allergy, M.RC_INTENT_MATCHES_RECORDED_ALLERGY),
        (jurisdiction == "mismatch", M.RC_JURISDICTION_DIFFERENT),
        (study.published_year is not None and study.published_year < REFERENCE_YEAR - OLD_EVIDENCE_YEARS,
         M.RC_OLD_EVIDENCE),
        (case.incomplete, M.RC_CASE_INCOMPLETE),
    )
    codes |= {code for holds, code in triggers if holds}

    cap = "+cap" if case.incomplete else ""
    if excluded:
        patient, patient_rank = "not_applicable", "P3"
    elif pop.directness == "mismatch":
        patient, patient_rank = "not_applicable", "P4"
    elif pop.directness == "unknown":
        patient, patient_rank = "abstain", "P5"
    else:
        patient, patient_rank = _capped(_POPULATION_RATING[pop.directness], case.incomplete), "P6" + cap

    if excluded:
        overall, rank = "not_applicable", "3"
    elif pop.directness == "mismatch":
        overall, rank = "not_applicable", "4"
    elif allergy:
        overall, rank = "abstain", "5"
    elif pop.directness == "unknown" or alignment in ("unknown", "misaligned"):
        overall, rank = "abstain", "6"
    else:
        worse = _worst((_POPULATION_RATING[pop.directness], _ALIGNMENT_RATING[alignment]), _RATING_ORDER)
        overall, rank = _capped(worse, case.incomplete), "7" + cap

    uncertainty = {M.MEDICATION_EXPOSURE_NOT_ASSESSED, M.SAFETY_NOT_ASSESSED}
    if study.exclusions is not None:
        uncertainty.add(M.EXCLUSIONS_ASSESSED_ON)
    assessment = _assemble(
        evidence_ref=ref, question_alignment=alignment, patient_applicability=patient,
        overall_applicability=overall, relevance=relevance(case.conditions, names, study),
        population_directness=pop.directness, jurisdiction_directness=jurisdiction,
        reason_codes=frozenset(codes), uncertainty=frozenset(uncertainty),
    )
    return assessment, {"overall": rank, "patient": patient_rank}


# ---------------------------------------------------------------------------------------------------------------
# The API (s.2, s.14)
# ---------------------------------------------------------------------------------------------------------------

def _validated(case: object, profile: object, intent: object,
               ref: object) -> tuple[_Case, M.Study | None, frozenset[str] | None, str]:
    """Rank 1 / P1: every input is validated before anything is compared; any failure is a typed error."""
    checked_case = _case_of(case)
    study = None if profile is None else M.study_of(profile)
    names = None if intent is None else M.intent_values(intent)
    if not isinstance(ref, str):
        M.refuse("EVIDENCE_REF_TYPE", "the evidence ref is not a string")
    return checked_case, study, names, ref


def assess_ranked(case: SafeSynthesisContext, profile: M.StudyProfile | None, intent: M.ResearchIntent | None,
                  *, evidence_ref: str = "") -> tuple[M.ApplicabilityAssessment, dict[str, str]]:
    """The assessment and its winning ranks (overall 1-7, patient P1-P6; '+cap' when the cap applies there).

    The rank is not an output field (s.3); it is exposed beside the assessment so conformance can check it.
    """
    checked_case, study, names, ref = _validated(case, profile, intent, evidence_ref)
    if study is None:
        return _without_profile(checked_case, names or frozenset(), ref)
    return _with_profile(checked_case, study, names, ref)


def assess(case: SafeSynthesisContext, profile: M.StudyProfile | None, intent: M.ResearchIntent | None,
           *, evidence_ref: str = "") -> M.ApplicabilityAssessment:
    """MAO-P3-APPLICABILITY@0.2.0 for one evidence item and one case (s.2)."""
    return assess_ranked(case, profile, intent, evidence_ref=evidence_ref)[0]


def assess_evidence(case: SafeSynthesisContext,
                    evidence: Sequence[tuple[str, M.StudyProfile | None]],
                    intent: M.ResearchIntent | None) -> list[M.ApplicabilityAssessment]:
    """One assessment per (evidence_ref, profile), in order; an empty evidence set gives an empty list (s.14).

    The case and the intent are validated even when the set is empty, so an invalid input is never silently
    accepted.
    """
    _validated(case, None, intent, "")
    if not isinstance(evidence, (tuple, list)):
        M.refuse("EVIDENCE_SET_SHAPE", "the evidence set is not a sequence of (evidence_ref, profile) pairs")
    assessments = []
    for item in evidence:
        if type(item) is not tuple or len(item) != 2:
            M.refuse("EVIDENCE_SET_SHAPE", "an evidence item is not an (evidence_ref, profile) pair")
        ref, profile = item
        assessments.append(assess(case, profile, intent, evidence_ref=ref))
    return assessments
