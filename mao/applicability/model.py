"""Types, closed lists and input validation of MAO-P3-APPLICABILITY@0.3.0 (contract s.2, s.3, s.11, s.13, s.14).

Every validation failure is an `ApplicabilityInputError` whose message is FIXED TEXT: it names the rule that failed
and never the value that failed it (contract s.2 I3, s.12 "no echo"). Errors are raised `from None`, so no chained
exception can carry a value into a traceback either.

`ResearchIntent` and `ApplicabilityAssessment` are local-only (s.12). Beyond the contract's `repr=False`, both
refuse to be formatted into text (`format`, f-strings, `str.format`), pickled or copied, so a payload builder that
interpolates or serialises one fails instead of carrying it. `str()` and `repr()` still work and are value-free (the
assessment's are opaque). Explicit field access (`dataclasses.asdict`, `vars`, attribute reads) is not prevented.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, NoReturn

from mao.applicability import normalise

RULE_VERSION = "0.3.0"

#: Exactly the bands `age_group_for` produces in mao/trust/handoff/extract.py (s.7).
AGE_BANDS = ("under_18", "adult", "older_adult_65_74", "older_adult_75_89", "90_or_over")
CASE_SEXES = ("female", "male")
PROFILE_SEXES = ("any", "female", "male")
#: The two case fields a typed exclusion may name; both are caller-only on the production path (s.6).
EXCLUSION_FIELDS = ("allergies", "conditions")
INTENT_PROVENANCE = "caller_structured"
INTENT_MAX_VALUES = 4
INTENT_MAX_WORDS = 4
INTENT_MAX_CHARACTERS = 64

LABELS = (
    "MAO-P3-APPLICABILITY@0.3.0 rule conformance only; not clinically validated",
    "Not a treatment recommendation, treatment-suitability rating or safety assessment",
    "Medication exposure, interactions and contraindications are not assessed; allergies are checked only for a "
    "match, exact or between a drug class and its member, between a recorded allergy and the research intent",
    "patient_applicability describes study-population fit only and carries no intervention meaning",
)

RC_NO_STUDY_PROFILE = "RC_NO_STUDY_PROFILE"
RC_EXCLUDED_POPULATION = "RC_EXCLUDED_POPULATION"
RC_EXCLUSION_POSSIBLE = "RC_EXCLUSION_POSSIBLE"
RC_POPULATION_MISMATCH = "RC_POPULATION_MISMATCH"
RC_INSUFFICIENT_POPULATION = "RC_INSUFFICIENT_POPULATION"
RC_CONDITIONS_UNMATCHED = "RC_CONDITIONS_UNMATCHED"
RC_POPULATION_PARTIAL = "RC_POPULATION_PARTIAL"
RC_POPULATION_INDIRECT = "RC_POPULATION_INDIRECT"
RC_INTENT_ABSENT = "RC_INTENT_ABSENT"
RC_STUDY_INTERVENTION_ABSENT = "RC_STUDY_INTERVENTION_ABSENT"
RC_INTENT_PARTIAL = "RC_INTENT_PARTIAL"
RC_INTENT_INDIRECT = "RC_INTENT_INDIRECT"
RC_INTENT_MISALIGNED = "RC_INTENT_MISALIGNED"
RC_INTENT_MATCHES_RECORDED_ALLERGY = "RC_INTENT_MATCHES_RECORDED_ALLERGY"
RC_INTENT_ALLERGY_POSSIBLE = "RC_INTENT_ALLERGY_POSSIBLE"
RC_JURISDICTION_DIFFERENT = "RC_JURISDICTION_DIFFERENT"
RC_OLD_EVIDENCE = "RC_OLD_EVIDENCE"
RC_CASE_INCOMPLETE = "RC_CASE_INCOMPLETE"
RC_CONTRADICTION_NOT_ASSESSED = "RC_CONTRADICTION_NOT_ASSESSED"

#: The closed list of codes 0.3.0 may emit (s.11 and amendment 0.3.0).
REASON_CODES = (
    RC_NO_STUDY_PROFILE, RC_EXCLUDED_POPULATION, RC_EXCLUSION_POSSIBLE, RC_POPULATION_MISMATCH,
    RC_INSUFFICIENT_POPULATION,
    RC_CONDITIONS_UNMATCHED, RC_POPULATION_PARTIAL, RC_POPULATION_INDIRECT, RC_INTENT_ABSENT,
    RC_STUDY_INTERVENTION_ABSENT, RC_INTENT_PARTIAL, RC_INTENT_INDIRECT, RC_INTENT_MISALIGNED,
    RC_INTENT_MATCHES_RECORDED_ALLERGY, RC_INTENT_ALLERGY_POSSIBLE, RC_JURISDICTION_DIFFERENT, RC_OLD_EVIDENCE,
    RC_CASE_INCOMPLETE, RC_CONTRADICTION_NOT_ASSESSED,
)
#: Reserved and never emitted in 0.3.0 (s.11).
RESERVED_CODES = (
    "RC_INTERVENTION_MISMATCH", "RC_INSUFFICIENT_INTERVENTION", "RC_INTERVENTION_PARTIAL",
    "RC_INTERVENTION_INDIRECT", "RC_OUTCOME_PARTIAL", "RC_OUTCOME_INDIRECT", "RC_OUTCOME_UNKNOWN",
    "RC_OUTCOME_MISMATCH",
)

MEDICATION_EXPOSURE_NOT_ASSESSED = "medication_exposure:not_assessed"
SAFETY_NOT_ASSESSED = "safety:not_assessed"
EXCLUSIONS_ASSESSED_ON = "exclusions_assessed_on:allergies,conditions"
#: N11: the study left people out by a clause that no term holds completely. The clause itself is never repeated here.
EXCLUSIONS_NOT_COMPARED = "exclusions_not_compared:clause_without_term"
#: N10: a possible exclusion did not stop the patient, because it is only near a condition the study itself is about.
EXCLUSION_POSSIBLE_ON_STUDY_CONDITION = "exclusion_possible_on_study_condition"
NAMED_UNKNOWNS = (MEDICATION_EXPOSURE_NOT_ASSESSED, SAFETY_NOT_ASSESSED, EXCLUSIONS_ASSESSED_ON,
                  EXCLUSIONS_NOT_COMPARED, EXCLUSION_POSSIBLE_ON_STUDY_CONDITION)

ALIGNMENTS = ("aligned", "partial", "indirect", "misaligned", "unknown")
RATINGS = ("high", "moderate", "low", "not_applicable", "abstain")
RELEVANCES = ("direct", "partial", "indirect", "none", "unknown")
DIRECTNESS = ("direct", "partial", "indirect", "mismatch", "unknown")
ENUMERATION_VALUES = tuple(sorted(set(ALIGNMENTS + RATINGS + RELEVANCES + DIRECTNESS)))


#: The stable, value-free identifier of every rule a typed error can name (s.14).
RULE_CODES = (
    "CASE_TYPE", "CASE_AGE_BAND", "CASE_SEX", "CASE_FIELD_TYPE", "CASE_COMPLETENESS",
    "PROFILE_TYPE", "PROFILE_ATTRIBUTE_SHAPE", "PROFILE_PROVENANCE", "PROFILE_VALUE_SHAPE", "PROFILE_VALUE_TYPE",
    "PROFILE_AGE_BAND", "PROFILE_SEX", "PROFILE_INTERVENTION_NOT_A_NAME", "PROFILE_INTERVENTION_WILDCARD",
    "PROFILE_YEAR", "EXCLUSIONS_SHAPE", "EXCLUSION_MALFORMED", "EXCLUSION_FIELD", "EXCLUSION_TERM",
    "EXCLUSION_IS_PROFILE_CONDITION", "INTENT_TYPE", "INTENT_INTERVENTIONS_TYPE", "INTENT_COUNT",
    "INTENT_PROVENANCE", "INTENT_VALUE_TYPE", "INTENT_NOT_A_NAME", "INTENT_TOO_MANY_WORDS", "INTENT_TOO_LONG",
    "EVIDENCE_REF_TYPE", "EVIDENCE_SET_SHAPE",
)


class ApplicabilityInputError(ValueError):
    """The contract's typed error (s.14): invalid input, so no assessment is produced (rank 1 / P1).

    `rule` is one of `RULE_CODES`: a stable identifier of the rule that refused the input. It and the message
    are fixed text and never contain an input value.
    """

    def __init__(self, rule: str, message: str) -> None:
        super().__init__(f"{rule}: {message}")
        self.rule = rule


def refuse(rule: str, message: str) -> NoReturn:
    """Raise the typed error for `rule` (one of `RULE_CODES`); the message is fixed text, never a value."""
    if rule not in RULE_CODES:
        raise AssertionError("unregistered rule code")
    raise ApplicabilityInputError(rule, message) from None


class _LocalOnly:
    """Refuses the IMPLICIT routes into text or storage: `format` (f-strings, `str.format`), pickle and copy.

    It does not and cannot stop EXPLICIT field access: attribute reads, `dataclasses.asdict`, `astuple` and
    `replace`, and `vars()` still expose the field values. Local-only (contract s.12) is therefore a property of
    where these objects are passed, which the tests assert (nothing outside this package imports it), not a
    property the type can enforce.
    """

    __slots__ = ()

    def __format__(self, spec: str) -> str:
        raise TypeError(f"{type(self).__name__} is local-only and cannot be formatted into text")

    def __reduce_ex__(self, protocol: object) -> NoReturn:
        raise TypeError(f"{type(self).__name__} is local-only and cannot be pickled or copied")


class Attributed(NamedTuple):
    """One present profile attribute: `(value, provenance)`, provenance `curated` or `registry:<id>` (s.2 I2)."""

    value: Any
    provenance: str


@dataclass(frozen=True, repr=False)
class ResearchIntent(_LocalOnly):
    """The caller-stated research intent (s.2 I3): one regimen of 1 to 4 NAMEs. Optional and never inferred."""

    interventions: tuple[str, ...]
    provenance: Literal["caller_structured"]

    def __post_init__(self) -> None:
        intent_values(self)


@dataclass(frozen=True)
class StudyProfile:
    """The study's curated attributes (s.2 I2). Every present attribute is an `Attributed`; absent is `None`.

    `severity`, `doses`, `comparators`, `outcomes`, `setting` and `design` are accepted and never compared: only
    their (value, provenance) envelope is validated, and their value never affects any output.

    Amendment 0.3.0 adds two attributes for exclusions that `exclusions` cannot hold. `possible_exclusions` has the
    same (field, term) entries for a clause that a term meets only in part, such as a time window (N10).
    `untyped_exclusions` holds, as text, clauses that no term holds completely; only their presence is ever reported (N11).
    """

    population_age_groups: Attributed | None = None
    population_sex: Attributed | None = None
    conditions: Attributed | None = None
    interventions: Attributed | None = None
    exclusions: Attributed | None = None
    possible_exclusions: Attributed | None = None
    untyped_exclusions: Attributed | None = None
    jurisdiction: Attributed | None = None
    published_year: Attributed | None = None
    severity: Attributed | None = None
    doses: Attributed | None = None
    comparators: Attributed | None = None
    outcomes: Attributed | None = None
    setting: Attributed | None = None
    design: Attributed | None = None

    def __post_init__(self) -> None:
        study_of(self)


@dataclass(frozen=True, repr=False)
class ApplicabilityAssessment(_LocalOnly):
    """The per-evidence-ref assessment (s.3). Content-free: enumerations, codes, fixed labels, named unknowns.

    Its `repr` and `str` are opaque and carry no field value: alignment beside `evidence_ref` would reveal the
    intent by inference (s.12), so even a repr that leaks into a payload says nothing.
    """

    evidence_ref: str
    question_alignment: str
    patient_applicability: str
    overall_applicability: str
    relevance: str
    population_directness: str
    jurisdiction_directness: str
    reason_codes: frozenset[str]
    uncertainty: frozenset[str]
    labels: tuple[str, ...] = LABELS
    rule_version: str = RULE_VERSION

    def __repr__(self) -> str:
        return "ApplicabilityAssessment(<local-only>)"

    __str__ = __repr__

    def as_dict(self) -> dict[str, Any]:
        """The serialized output: sets as sorted lists, labels as the ordered L1-L4 list."""
        return {
            "evidence_ref": self.evidence_ref,
            "question_alignment": self.question_alignment,
            "patient_applicability": self.patient_applicability,
            "overall_applicability": self.overall_applicability,
            "relevance": self.relevance,
            "population_directness": self.population_directness,
            "jurisdiction_directness": self.jurisdiction_directness,
            "reason_codes": sorted(self.reason_codes),
            "uncertainty": sorted(self.uncertainty),
            "labels": list(self.labels),
            "rule_version": self.rule_version,
        }


# ---------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------

def intent_values(intent: object) -> frozenset[str]:
    """The intent's F0 values, N-equal values merged (s.2 I3); a typed error if the intent is invalid."""
    if type(intent) is not ResearchIntent:
        refuse("INTENT_TYPE", "the intent is not a ResearchIntent")
    values = intent.interventions
    if type(values) is not tuple:
        refuse("INTENT_INTERVENTIONS_TYPE", "intent interventions must be a tuple")
    if not 1 <= len(values) <= INTENT_MAX_VALUES:
        refuse("INTENT_COUNT", "intent interventions must hold one to four values")
    provenance = intent.provenance
    if not isinstance(provenance, str) or provenance != INTENT_PROVENANCE:
        refuse("INTENT_PROVENANCE", "intent provenance must be exactly the caller-structured literal")
    normalised = []
    for value in values:
        if not isinstance(value, str):
            refuse("INTENT_VALUE_TYPE", "an intent value is not a string")
        name = normalise.N(value)
        if not normalise.is_name(name):
            refuse("INTENT_NOT_A_NAME", "an intent value is not a single NAME")
        if len(normalise.words_of(name)) > INTENT_MAX_WORDS:
            refuse("INTENT_TOO_MANY_WORDS", "an intent value has more than four WORDs")
        if len(name) > INTENT_MAX_CHARACTERS:
            refuse("INTENT_TOO_LONG", "an intent value is longer than 64 characters")
        normalised.append(name)
    return frozenset(normalised)


class Study(NamedTuple):
    """A validated profile, compared fields only, each after F0. `None` is an absent attribute."""

    age_groups: frozenset[str] | None
    sex: frozenset[str] | None
    conditions: frozenset[str] | None
    interventions: frozenset[str] | None
    exclusions: tuple[tuple[str, str], ...] | None
    possible_exclusions: tuple[tuple[str, str], ...] | None
    untyped_exclusions: bool
    jurisdiction: frozenset[str] | None
    published_year: int | None


def _provenance_ok(provenance: object) -> bool:
    if not isinstance(provenance, str):
        return False
    if provenance == "curated":
        return True
    prefix = "registry:"
    identifier = provenance[len(prefix):]
    return provenance.startswith(prefix) and bool(identifier) and not any(c.isspace() for c in identifier)


def _envelope(attribute: object) -> tuple[bool, Any]:
    """(present, value) of one attribute; a typed error if it is not a well-formed (value, provenance) pair."""
    if attribute is None:
        return False, None
    if not isinstance(attribute, tuple) or len(attribute) != 2:
        refuse("PROFILE_ATTRIBUTE_SHAPE", "a profile attribute is not a (value, provenance) pair")
    value, provenance = attribute
    if not _provenance_ok(provenance):
        refuse("PROFILE_PROVENANCE", "a profile provenance is outside the curated and registry forms")
    return True, value


def _strings(attribute: object) -> tuple[str, ...] | None:
    present, value = _envelope(attribute)
    if not present:
        return None
    if type(value) is not tuple or not value:
        refuse("PROFILE_VALUE_SHAPE", "a profile attribute must be a non-empty tuple; an absent attribute is None")
    if not all(isinstance(item, str) for item in value):
        refuse("PROFILE_VALUE_TYPE", "a profile attribute holds a value that is not a string")
    return value


def _age_groups(attribute: object) -> frozenset[str] | None:
    values = _strings(attribute)
    if values is None:
        return None
    if not all(value in AGE_BANDS for value in values):
        refuse("PROFILE_AGE_BAND", "a profile age band is outside AGE_BANDS")
    return frozenset(values)


def _sex(attribute: object) -> frozenset[str] | None:
    present, value = _envelope(attribute)
    if not present:
        return None
    if not isinstance(value, str) or value not in PROFILE_SEXES:
        refuse("PROFILE_SEX", "the profile population sex is outside its declared literal")
    return frozenset({value})


def _interventions(attribute: object) -> frozenset[str] | None:
    values = _strings(attribute)
    if values is None:
        return None
    names = frozenset(normalise.N(value) for value in values)
    if not all(normalise.is_name(name) for name in names):
        refuse("PROFILE_INTERVENTION_NOT_A_NAME", "a profile intervention is not a single NAME")
    if "any" in names:
        refuse("PROFILE_INTERVENTION_WILDCARD", "a profile intervention may not be the universal wildcard")
    return names


def _exclusions(attribute: object, conditions: frozenset[str] | None) -> tuple[tuple[str, str], ...] | None:
    present, value = _envelope(attribute)
    if not present:
        return None
    if type(value) is not tuple or not value:
        refuse("EXCLUSIONS_SHAPE", "profile exclusions must be a non-empty tuple; an absent attribute is None")
    typed = []
    for entry in value:
        if type(entry) is not tuple or len(entry) != 2:
            refuse("EXCLUSION_MALFORMED", "an exclusion is untyped or malformed")
        field_name, term = entry
        if not isinstance(field_name, str) or field_name not in EXCLUSION_FIELDS:
            refuse("EXCLUSION_FIELD", "an exclusion names a case field other than allergies or conditions")
        if not isinstance(term, str) or not normalise.N(term):
            refuse("EXCLUSION_TERM", "an exclusion term is not a non-empty string")
        term = normalise.N(term)
        if field_name == "conditions" and conditions is not None and term in conditions:
            refuse("EXCLUSION_IS_PROFILE_CONDITION", "a conditions-typed exclusion is N-equal to a profile condition")
        typed.append((field_name, term))
    return tuple(typed)


def _has_untyped_exclusions(attribute: object) -> bool:
    values = _strings(attribute)
    if values is not None and not all(normalise.N(value) for value in values):
        refuse("EXCLUSION_TERM", "an exclusion term is not a non-empty string")
    return values is not None


def _year(attribute: object) -> int | None:
    present, value = _envelope(attribute)
    if not present:
        return None
    if type(value) is not int:
        refuse("PROFILE_YEAR", "the profile published year is not an integer")
    return value


def study_of(profile: object) -> Study:
    """The validated, F0-normalised compared fields of a profile; a typed error if the profile is invalid."""
    if type(profile) is not StudyProfile:
        refuse("PROFILE_TYPE", "the profile is not a StudyProfile")
    for uncompared in (profile.severity, profile.doses, profile.comparators, profile.outcomes, profile.setting,
                       profile.design):
        _envelope(uncompared)
    conditions_values = _strings(profile.conditions)
    conditions = None if conditions_values is None else normalise.normalised_set(conditions_values)
    jurisdiction_values = _strings(profile.jurisdiction)
    return Study(
        age_groups=_age_groups(profile.population_age_groups),
        sex=_sex(profile.population_sex),
        conditions=conditions,
        interventions=_interventions(profile.interventions),
        exclusions=_exclusions(profile.exclusions, conditions),
        possible_exclusions=_exclusions(profile.possible_exclusions, conditions),
        untyped_exclusions=_has_untyped_exclusions(profile.untyped_exclusions),
        jurisdiction=None if jurisdiction_values is None else normalise.normalised_set(jurisdiction_values),
        published_year=_year(profile.published_year),
    )
