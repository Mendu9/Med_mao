"""The MAO-P3-APPLICABILITY@0.3.0 rules: population, jurisdiction, alignment, relevance, precedence and codes.

    assess(case, profile, intent) -> ApplicabilityAssessment

Pure, deterministic functions over the standard library. No model, terminology service, network call, fuzzy
matching, logging or persistence. The case fields read are exactly `age_group`, `sex_if_relevant`, `conditions`,
`allergies`, `jurisdiction` and `completeness` (contract s.2 I1); the medication field is never read, and no
intent is ever derived from the clinical question, findings or any narrative (s.8).

The related-term map R is the frozen `related-terms@rule-0.2`, read once at import from the byte-identical copy
shipped as package data (`mao/applicability/related_terms_rule_0_2.json`, SR-05), and refused unless its bytes have
the pinned sha256 and every term is already stored after F0 (s.5). The frozen EV-3 evidence copy stays in the
repository's report tree; tests/applicability/test_packaged_map.py holds the two byte-identical.

Amendment 0.3.0 adds the directed map `narrower-terms@0.2`, loaded the same way from its own package copy. Its rules
are marked N1 to N11 below. The engine follows no chain of pairs: the file is closed and holds every decision.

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


NARROWER_TERMS_RESOURCE = resources.files("mao.applicability").joinpath("narrower_terms_0_2.json")
NARROWER_TERMS_SHA256 = "976c2f68a2d61b31f23f7f0ce71fd4e7096d83cc5bd1fa32f3ebb16f78b59235"


def _load_narrower_terms() -> dict:
    data = NARROWER_TERMS_RESOURCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != NARROWER_TERMS_SHA256:
        raise RuntimeError("the narrower-terms map is not the frozen narrower-terms@0.2 bytes")
    document = json.loads(data.decode("utf-8"))
    for entry in (*document["pairs"], *document["doubtful"]):
        if any(normalise.N(entry[side]) != entry[side] for side in ("narrower", "broader")):
            raise RuntimeError("the narrower-terms map is not stored after F0")
        if entry["narrower"] == entry["broader"]:
            raise RuntimeError("the narrower-terms map lists a reflexive pair")
    return document


def _pairs(document: dict, listed_in: str, kind: str) -> frozenset[tuple[str, str]]:
    return frozenset((entry["narrower"], entry["broader"]) for entry in document[listed_in] if entry["kind"] == kind)


def _by_case_field(document: dict) -> tuple[dict[str, frozenset], dict[str, frozenset]]:
    """The two kinds are never mixed: conditions use `condition` pairs, allergies use `drug_class` pairs."""
    narrower = {"conditions": _pairs(document, "pairs", "condition"),
                "allergies": _pairs(document, "pairs", "drug_class")}
    doubtful = {"conditions": _pairs(document, "doubtful", "condition"),
                "allergies": _pairs(document, "doubtful", "drug_class")}
    return narrower, {field: frozenset(map(frozenset, pairs)) for field, pairs in doubtful.items()}


#: NARROWER: (narrower, broader), true by definition. DOUBTFUL: unordered; it only ever stops a rating (N2b, N9, N10).
NARROWER, DOUBTFUL = _by_case_field(_load_narrower_terms())
#: N6 reads the drug class pairs from the question to the study: (class asked about, member studied). A member asked
#: about and a class studied is not in it (N7).
CLASS_OF_MEMBER = frozenset((broader, narrower) for narrower, broader in NARROWER["allergies"])


def _excluded(kind: str, excluded: str, recorded: frozenset[str]) -> str:
    """Whether a recorded term falls under a study's exclusion: `yes`, `possible` or `no` (N1, N2, N2b, N3)."""
    pairs = NARROWER[kind]
    if any(term == excluded or (term, excluded) in pairs for term in recorded):
        return "yes"
    if any((excluded, term) in pairs or frozenset((term, excluded)) in DOUBTFUL[kind] for term in recorded):
        return "possible"
    return "no"


def _near(kind: str, near: str, recorded: frozenset[str], own: frozenset[str]) -> str:
    """N10: whether a clause that `near` meets only in part may reach this patient: `yes`, `own` or `no`.

    It may for that term, a narrower, a broader or a doubtful one. `own`: only a condition of the study itself is
    broader or in doubt, so the study enrolled such patients. That does not stop the rating, and is always reported.
    """
    if any(term == near or (term, near) in NARROWER[kind] for term in recorded):
        return "yes"
    wider = {term for term in recorded
             if (near, term) in NARROWER[kind] or frozenset((term, near)) in DOUBTFUL[kind]}
    if wider - own:
        return "yes"
    return "own" if wider else "no"


def _matches_allergy(names: frozenset[str], allergies: frozenset[str]) -> bool:
    """s.10 rank 5, and N8: the question names the recorded allergy, its class or a member of it."""
    pairs = NARROWER["allergies"]
    return bool(names & allergies) or any(
        (name, allergy) in pairs or (allergy, name) in pairs for name in names for allergy in allergies)


def _may_match_allergy(names: frozenset[str], allergies: frozenset[str]) -> bool:
    """N9: the question and a recorded allergy name a doubtful drug pair, such as a sulfonylurea and sulfonamide."""
    return any(frozenset((name, allergy)) in DOUBTFUL["allergies"] for name in names for allergy in allergies)


def related(left: str, right: str) -> bool:
    return left != right and frozenset((left, right)) in RELATED_TERMS


# ---------------------------------------------------------------------------------------------------------------
# s.7 set relations
# ---------------------------------------------------------------------------------------------------------------

def _linked(case_term: str, study_term: str, accounted: frozenset[tuple[str, str]]) -> bool:
    return case_term == study_term or related(case_term, study_term) or (case_term, study_term) in accounted


def compare(case_set: frozenset[str], study_set: frozenset[str], *, sex: bool = False, interventions: bool = False,
            accounted: frozenset[tuple[str, str]] = frozenset()) -> str:
    """The s.7 rules 0-5; `interventions` applies the s.8 restriction (rule 2 is only equality).

    `accounted` holds further (case term, study term) pairs that rule 4 accepts beside R (N4, N6), in that direction
    only, so a match through one is never better than `indirect`.
    """
    if sex and study_set == {"any"}:
        return "direct"                                                        # rule 0
    if not case_set or not study_set:
        return "unknown"                                                       # rule 1
    if case_set == study_set or (not interventions and study_set == {"any"}):
        return "direct"                                                        # rule 2
    if case_set < study_set or study_set < case_set:
        return "partial"                                                       # rule 3
    if (all(any(_linked(c, s, accounted) for s in study_set) for c in case_set)
            and all(any(_linked(c, s, accounted) for c in case_set) for s in study_set)):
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
    conditions = compare(case.conditions, study.conditions or frozenset(), accounted=NARROWER["conditions"])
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

def _side(values: frozenset[str], study_set: frozenset[str], accounted: frozenset[tuple[str, str]]) -> str:
    if not values:
        return "empty"
    if values & study_set:
        return "exact"
    if any(_linked(v, s, accounted) for v in values for s in study_set):
        return "related"
    return "no"


def relevance(case_conditions: frozenset[str], intent: frozenset[str], study: M.Study) -> str:
    if not study.conditions or not study.interventions:
        return "unknown"                                                       # rule 1
    sides = (_side(case_conditions, study.conditions, NARROWER["conditions"]),
             _side(intent, study.interventions, CLASS_OF_MEMBER))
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
    if _matches_allergy(intent, case.allergies):
        codes.add(M.RC_INTENT_MATCHES_RECORDED_ALLERGY)
    if _may_match_allergy(intent, case.allergies):
        codes.add(M.RC_INTENT_ALLERGY_POSSIBLE)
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
    alignment = _ALIGNMENT[compare(intent, study.interventions, interventions=True, accounted=CLASS_OF_MEMBER)]
    if alignment in _ALIGNMENT_CODE:
        codes.add(_ALIGNMENT_CODE[alignment])
    return alignment, codes


def _with_profile(case: _Case, study: M.Study, intent: frozenset[str] | None,
                  ref: str) -> tuple[M.ApplicabilityAssessment, dict]:
    names = intent or frozenset()
    recorded = {"allergies": case.allergies, "conditions": case.conditions}
    exclusions = {_excluded(kind, term, recorded[kind]) for kind, term in (study.exclusions or ())}
    excluded = "yes" in exclusions
    own = {"allergies": frozenset(), "conditions": study.conditions or frozenset()}
    near = {_near(kind, term, recorded[kind], own[kind]) for kind, term in (study.possible_exclusions or ())}
    possible = "possible" in exclusions or "yes" in near
    pop = population(case, study)
    alignment, codes = _alignment(intent, study)
    jurisdiction = compare(case.jurisdiction, study.jurisdiction or frozenset())
    allergy = _matches_allergy(names, case.allergies)
    allergy_possible = _may_match_allergy(names, case.allergies)

    codes.add(M.RC_CONTRADICTION_NOT_ASSESSED)
    triggers = (
        (excluded, M.RC_EXCLUDED_POPULATION),
        (possible, M.RC_EXCLUSION_POSSIBLE),
        (pop.directness == "mismatch", M.RC_POPULATION_MISMATCH),
        (pop.directness == "unknown" and pop.any_absent, M.RC_INSUFFICIENT_POPULATION),
        (pop.conditions_unmatched, M.RC_CONDITIONS_UNMATCHED),
        (pop.directness == "partial", M.RC_POPULATION_PARTIAL),
        (pop.directness == "indirect", M.RC_POPULATION_INDIRECT),
        (allergy, M.RC_INTENT_MATCHES_RECORDED_ALLERGY),
        (allergy_possible, M.RC_INTENT_ALLERGY_POSSIBLE),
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
    elif possible:
        patient, patient_rank = "abstain", "P4b"
    elif pop.directness == "unknown":
        patient, patient_rank = "abstain", "P5"
    else:
        patient, patient_rank = _capped(_POPULATION_RATING[pop.directness], case.incomplete), "P6" + cap

    if excluded:
        overall, rank = "not_applicable", "3"
    elif pop.directness == "mismatch":
        overall, rank = "not_applicable", "4"
    elif possible:
        overall, rank = "abstain", "4b"
    elif allergy or allergy_possible:
        overall, rank = "abstain", "5"
    elif pop.directness == "unknown" or alignment in ("unknown", "misaligned"):
        overall, rank = "abstain", "6"
    else:
        worse = _worst((_POPULATION_RATING[pop.directness], _ALIGNMENT_RATING[alignment]), _RATING_ORDER)
        overall, rank = _capped(worse, case.incomplete), "7" + cap

    uncertainty = {M.MEDICATION_EXPOSURE_NOT_ASSESSED, M.SAFETY_NOT_ASSESSED}
    if study.exclusions is not None or study.possible_exclusions is not None:
        uncertainty.add(M.EXCLUSIONS_ASSESSED_ON)
    if study.untyped_exclusions:
        uncertainty.add(M.EXCLUSIONS_NOT_COMPARED)
    if "own" in near:
        uncertainty.add(M.EXCLUSION_POSSIBLE_ON_STUDY_CONDITION)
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

    `4b` and `P4b` are the possible exclusion of amendment 0.3.0 (N2, N2b, N10), after rank 4 and before every rating.

    The rank is not an output field (s.3); it is exposed beside the assessment so conformance can check it.
    """
    checked_case, study, names, ref = _validated(case, profile, intent, evidence_ref)
    if study is None:
        return _without_profile(checked_case, names or frozenset(), ref)
    return _with_profile(checked_case, study, names, ref)


def assess(case: SafeSynthesisContext, profile: M.StudyProfile | None, intent: M.ResearchIntent | None,
           *, evidence_ref: str = "") -> M.ApplicabilityAssessment:
    """MAO-P3-APPLICABILITY@0.3.0 for one evidence item and one case (s.2)."""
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
