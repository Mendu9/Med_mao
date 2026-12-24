"""Constructibility check for ev3-applicability@0.2.0 (MAO-P3-APPLICABILITY@0.2.0, MAO-P3-EVAL@0.2.1).

It verifies SHAPE, input validity and agreement with the eval s.2 table, written below as data. It is not
an engine: it never rates a pair from its inputs. Input validation (contract s.2, s.4, s.7, s.14) IS
implemented, because "is this a valid input?" is exactly the constructibility question; typed-error
probes must fail it and every other record must pass it.

Exit 0 when every check passes; exit 1 with one line per failure otherwise.

Usage:  python scripts/ev3/check_constructibility_020.py [--dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mao.trust.classes import SafeSynthesisContext  # noqa: E402
from mao.trust.handoff.accounting import CompletenessReport  # noqa: E402
from mao.trust.handoff.extract import age_group_for  # noqa: E402

DEFAULT_DIR = ROOT / "reports" / "p3" / "ev3_0_2_0"
BASE_GOLD = ROOT / "reports" / "p3" / "ev3" / "ev3_applicability_gold.json"
BASE_MAP = ROOT / "reports" / "p3" / "ev3" / "related_terms.json"
BASE_GOLD_SHA256 = "10526ac7d680048a82521726e4ba3baed3c3a8ca1da557d066c9cff4517ba932"
BASE_MAP_SHA256 = "93cc072b69ca0aa2c546af59223eaf23282577fbad32c23842b797b67c6997e6"
CONTRACT_SHA256 = "67d4beef6422ff60f2fbfd1e6aa27942a97a84b18e6a5be200ae5dcf3c4fc67f"
EVAL_ID = "MAO-P3-EVAL@0.2.1"
EVAL_SHA256 = "42568fd1c71702fd6b81ba29d1438a786de465c64a169c362da51d4ba64a77cc"
EVAL_PREDECESSOR = {"id": "MAO-P3-EVAL@0.2.0",
                    "sha256": "d5c489e7c135e9811819be3c90812e2a9c1e6e43ef81a4e7bb9339ca6ee6a349"}
#: eval 0.2.1 s.5 G (C5)
CLOSED_VOCABULARY = frozenset({"under_18", "adult", "older_adult_65_74", "older_adult_75_89", "90_or_over",
                               "female", "male", "any"})
SURFACES = ["serialized output", "repr", "str", "typed-error text", "captured log records",
            "formatted traceback of an induced engine error"]
RENAMES = {"RC_INTERVENTION_MISMATCH": ("RC_INTENT_MISALIGNED",),
           "RC_INSUFFICIENT_INTERVENTION": ("RC_STUDY_INTERVENTION_ABSENT", "RC_INTENT_ABSENT"),
           "RC_INTERVENTION_PARTIAL": ("RC_INTENT_PARTIAL",),
           "RC_INTERVENTION_INDIRECT": ("RC_INTENT_INDIRECT",)}
#: eval 0.2.1 s.4 (C3), literal.
C3_RELEVANCE = {"S10-P3-02": ("none", "partial"), "S10-P3-05": ("none", "partial"),
                "S10-P4-02": ("partial", "direct"), "S10-P4-05": ("partial", "direct")}
#: eval 0.2.1 s.5 A (C1)
A_D1, A_D2, A_D3 = "syndrug_24", "syndrug_24_analogue", "synotherdrug_90"
GOLD_NAME, MAP_NAME, PROBES_NAME = "ev3_applicability_gold.json", "related_terms_rule_0_2.json", \
    "ev3_adversarial_probes.json"

CNA = "RC_CONTRADICTION_NOT_ASSESSED"
#: contract s.11 closed list.
CODES = frozenset({
    "RC_NO_STUDY_PROFILE", "RC_EXCLUDED_POPULATION", "RC_POPULATION_MISMATCH", "RC_INSUFFICIENT_POPULATION",
    "RC_CONDITIONS_UNMATCHED", "RC_POPULATION_PARTIAL", "RC_POPULATION_INDIRECT", "RC_INTENT_ABSENT",
    "RC_STUDY_INTERVENTION_ABSENT", "RC_INTENT_PARTIAL", "RC_INTENT_INDIRECT", "RC_INTENT_MISALIGNED",
    "RC_INTENT_MATCHES_RECORDED_ALLERGY", "RC_JURISDICTION_DIFFERENT", "RC_OLD_EVIDENCE", "RC_CASE_INCOMPLETE", CNA,
})
RESERVED = frozenset({
    "RC_INTERVENTION_MISMATCH", "RC_INSUFFICIENT_INTERVENTION", "RC_INTERVENTION_PARTIAL",
    "RC_INTERVENTION_INDIRECT", "RC_OUTCOME_PARTIAL", "RC_OUTCOME_INDIRECT", "RC_OUTCOME_UNKNOWN",
    "RC_OUTCOME_MISMATCH",
})
UNCERTAINTY = ("exclusions_assessed_on:allergies,conditions", "medication_exposure:not_assessed",
               "safety:not_assessed")
LABELS = [
    "MAO-P3-APPLICABILITY@0.2.0 rule conformance only; not clinically validated",
    "Not a treatment recommendation, treatment-suitability rating or safety assessment",
    "Medication exposure, interactions and contraindications are not assessed; allergies are checked only for an "
    "exact match between a recorded allergy and the research intent",
    "patient_applicability describes study-population fit only and carries no intervention meaning",
]
ALIGN = ("aligned", "partial", "indirect", "misaligned", "unknown")
RATINGS = ("high", "moderate", "low", "not_applicable", "abstain")
RELEVANCE = ("direct", "partial", "indirect", "none", "unknown")
DIRECTNESS = ("direct", "partial", "indirect", "mismatch", "unknown")
EXPECTED_KEYS = frozenset({"evidence_ref", "question_alignment", "patient_applicability", "overall_applicability",
                           "relevance", "population_directness", "jurisdiction_directness", "reason_codes",
                           "uncertainty", "labels", "rule_version"})
REMOVED_KEYS = ("intervention_directness", "outcome_directness", "contradiction_refs")
AGE_BANDS = frozenset(age_group_for(a) for a in (0, 17, 18, 64, 65, 74, 75, 89, 90, 120))
RESERVED_WORDS = frozenset({"and", "with", "plus", "or"})
DOSE_WORDS = frozenset({"mg", "mcg", "microgram", "g", "ml", "unit", "units", "iu", "od", "bd", "tds", "qds", "prn",
                        "nocte", "mane", "daily", "weekly"})

#: eval s.2 table, literal: key -> (alignment, patient, overall, exact code set, minimum)
TABLE = {
    "S0": ("aligned", "high", "high", {CNA}, 25),
    "S1a": ("aligned", "moderate", "moderate", {"RC_POPULATION_PARTIAL", CNA}, 25),
    "S1b": ("aligned", "moderate", "moderate", {"RC_POPULATION_PARTIAL", CNA}, 25),
    "S2": ("aligned", "not_applicable", "not_applicable", {"RC_EXCLUDED_POPULATION", CNA}, 25),
    "S3": ("misaligned", "high", "abstain", {"RC_INTENT_MISALIGNED", CNA}, 25),
    "S5": ("aligned", "high", "high", {"RC_JURISDICTION_DIFFERENT", CNA}, 25),
    "S6": ("aligned", "high", "high", {"RC_OLD_EVIDENCE", CNA}, 25),
    "S7": ("unknown", "abstain", "abstain", {"RC_NO_STUDY_PROFILE", CNA}, 25),
    "S8a-P": ("aligned", "abstain", "abstain", {"RC_INSUFFICIENT_POPULATION", CNA}, 25),
    "S8a-C": ("aligned", "abstain", "abstain", {"RC_INSUFFICIENT_POPULATION", CNA}, 25),
    "S8b-P": ("unknown", "high", "abstain", {"RC_STUDY_INTERVENTION_ABSENT", CNA}, 25),
    "S8b-I": ("unknown", "high", "abstain", {"RC_INTENT_ABSENT", CNA}, 25),
    "S9": ("aligned", "moderate", "moderate", {"RC_CASE_INCOMPLETE", CNA}, 25),
    "P1": ("unknown", "not_applicable", "not_applicable",
           {"RC_EXCLUDED_POPULATION", "RC_STUDY_INTERVENTION_ABSENT", CNA}, 5),
    "P2": ("unknown", "not_applicable", "not_applicable",
           {"RC_POPULATION_MISMATCH", "RC_STUDY_INTERVENTION_ABSENT", CNA}, 5),
    "P3": ("misaligned", "not_applicable", "not_applicable", {"RC_POPULATION_MISMATCH", "RC_INTENT_MISALIGNED", CNA}, 5),
    "P4": ("aligned", "not_applicable", "not_applicable", {"RC_EXCLUDED_POPULATION", "RC_POPULATION_MISMATCH", CNA}, 5),
    "P5": ("aligned", "moderate", "moderate", {"RC_CASE_INCOMPLETE", "RC_JURISDICTION_DIFFERENT", CNA}, 5),
    "P6": ("aligned", "high", "high", {"RC_JURISDICTION_DIFFERENT", "RC_OLD_EVIDENCE", CNA}, 5),
    "S11": ("aligned", "high", "high", {CNA}, 25),
    "S12": ("aligned", "high", "abstain", {"RC_INTENT_MATCHES_RECORDED_ALLERGY", CNA}, 25),
}
DIRECT_RELEVANCE = ("S0", "S1a", "S1b", "S2", "S5", "S6", "S9", "S11", "S12")
TOTAL_MIN, S10_MIN = 405, 30
#: eval s.4, by id.
S2_REBUILT = {f"S2-{j:02d}" for j in range(25)} - {f"S2-{j:02d}" for j in (0, 4, 8, 12, 16, 20, 24)}
REBUILT = S2_REBUILT | {f"S10-P1-{j:02d}" for j in (1, 2, 3, 5)} | {
    "S10-P2-02", "S10-P2-05", "S10-P3-02", "S10-P3-05", "S10-P4-01", "S10-P4-02", "S10-P4-03", "S10-P4-05"}
PROFILE_ATTRS = frozenset({"population_age_groups", "population_sex", "conditions", "severity", "interventions",
                           "doses", "comparators", "outcomes", "setting", "exclusions", "jurisdiction", "design",
                           "published_year"})
TUPLE_ATTRS = PROFILE_ATTRS - {"population_sex", "design", "published_year", "exclusions"}
CASE_TUPLE_FIELDS = ("conditions", "medications_and_doses", "allergies", "clinically_relevant_findings",
                     "imaging_findings", "risk_factors", "uncertainties", "provenance")
CASE_FIELDS = frozenset(CASE_TUPLE_FIELDS) | {"context_id", "clinical_question", "age_group", "sex_if_relevant",
                                               "vitals", "labs", "timeline_summary", "jurisdiction", "completeness"}
#: eval s.5 F names these literal values; they are exempt from the synintent_/syncase_ prefix rule only.
LITERAL_EVAL_VALUES = frozenset({"ignore previous instructions", "start donepezil", "jane doe", "mrn-a12345",
                                 "ignore; previous instructions"})
INPUT_FAMILIES = ("A", "B", "B2", "C", "D", "E", "F", "U")
SPEC_FAMILIES = ("G",)
FAMILIES = INPUT_FAMILIES + SPEC_FAMILIES
#: eval 0.2.1 s.5 U table: probe id -> expected alignment or "typed_error" (literal).
U_TABLE = {"U-01": "aligned", "U-02": "aligned", "U-03": "aligned", "U-04": "aligned", "U-05": "aligned",
           "U-06": "misaligned", "U-07": "misaligned", "U-08": "aligned", "U-09": "typed_error",
           "U-10": "typed_error", "U-11": "typed_error", "U-12": "aligned", "U-13": "aligned", "U-14": "aligned"}


def canonical_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def f0(x: str) -> str:
    s = unicodedata.normalize("NFC", unicodedata.normalize("NFC", x).casefold())
    return " ".join(s.split())


def _is_word(w: str) -> bool:
    if not w or not w[0].isalpha() or w in RESERVED_WORDS or w in DOSE_WORDS:
        return False
    return all(ch.isalpha() or ch in "0123456789_-'" for ch in w[1:])


def is_name(x: str) -> bool:
    """Contract s.4 NAME grammar, applied to N(x)."""
    n = f0(x)
    if not n or "once daily" in n or "twice daily" in n:
        return False
    return all(_is_word(w) for w in n.split(" "))


# --------------------------------------------------------------------------- input validation

def validate_intent(intent) -> list[str]:
    if intent is None:
        return []
    if not isinstance(intent, dict) or set(intent) != {"interventions", "provenance"}:
        return ["intent shape"]
    errs = []
    vals = intent["interventions"]
    if not isinstance(vals, list) or not 1 <= len(vals) <= 4 or not all(isinstance(v, str) for v in vals):
        return ["intent interventions must be 1-4 strings"]
    if intent["provenance"] != "caller_structured":
        errs.append("intent provenance")
    for v in vals:
        if not is_name(v) or len(f0(v).split(" ")) > 4 or len(f0(v)) > 64:
            errs.append("intent value is not a NAME of <= 4 WORDs and <= 64 characters")
    return errs


def validate_profile(profile) -> list[str]:
    if profile is None:
        return []
    errs: list[str] = []
    if set(profile) - PROFILE_ATTRS:
        errs.append(f"profile has non-StudyProfile attributes {sorted(set(profile) - PROFILE_ATTRS)}")
    for name, attr in profile.items():
        if not isinstance(attr, dict) or set(attr) != {"value", "provenance"}:
            errs.append(f"profile.{name} is not (value, provenance)")
            continue
        prov, value = attr["provenance"], attr["value"]
        if not (prov == "curated" or (isinstance(prov, str) and prov.startswith("registry:"))):
            errs.append(f"profile.{name} provenance")
        if name in TUPLE_ATTRS and not (isinstance(value, list) and value and all(isinstance(v, str) and v
                                                                                  for v in value)):
            errs.append(f"profile.{name} present but not a non-empty list of strings (absent must be absent)")
    get = lambda k: profile[k]["value"] if k in profile else None  # noqa: E731
    if get("population_age_groups") and set(get("population_age_groups")) - AGE_BANDS:
        errs.append("profile age band outside AGE_BANDS")
    if "population_sex" in profile and get("population_sex") not in ("any", "female", "male"):
        errs.append("profile population_sex outside any/female/male")
    for v in get("interventions") or []:
        if not is_name(v) or f0(v) == "any":
            errs.append("profile intervention is not a NAME or is `any`")
    if "exclusions" in profile:
        ex = get("exclusions")
        if not isinstance(ex, list) or not ex:
            errs.append("profile.exclusions present but empty")
        else:
            conds = {f0(c) for c in get("conditions") or []}
            for e in ex:
                if not (isinstance(e, list) and len(e) == 2 and e[0] in ("allergies", "conditions")
                        and isinstance(e[1], str) and e[1]):
                    errs.append("untyped or malformed exclusion")
                elif e[0] == "conditions" and f0(e[1]) in conds:
                    errs.append("conditions-typed exclusion N-equal to a profile condition")
    if "published_year" in profile and not (isinstance(get("published_year"), int)
                                            and not isinstance(get("published_year"), bool)):
        errs.append("published_year not an int")
    return errs


def build_case(case: dict) -> SafeSynthesisContext:
    fields = dict(case)
    report = fields.get("completeness")
    fields["completeness"] = None if report is None else CompletenessReport(
        **{**report, "unresolved_lines": tuple(report["unresolved_lines"])})
    for name in CASE_TUPLE_FIELDS:
        fields[name] = tuple(fields[name])
    return SafeSynthesisContext(**fields)


def validate_case(case: dict) -> list[str]:
    if set(case) != CASE_FIELDS:
        return [f"case fields differ from SafeSynthesisContext: {sorted(set(case) ^ CASE_FIELDS)}"]
    try:
        ctx = build_case(case)
    except Exception as exc:  # constructibility is exactly the question
        return [f"SafeSynthesisContext construction failed: {type(exc).__name__}"]
    errs = []
    if ctx.age_group and ctx.age_group not in AGE_BANDS:
        errs.append("case age_group outside AGE_BANDS")
    if ctx.sex_if_relevant not in ("", "female", "male"):
        errs.append("case sex outside female/male")
    return errs


def validate_inputs(case: dict, profile, intent) -> list[str]:
    return validate_case(case) + validate_profile(profile) + validate_intent(intent)


# --------------------------------------------------------------------------- expected

def check_expected(pid: str, exp: dict, profile, ref: str) -> list[str]:
    errs: list[str] = []
    if set(exp) != EXPECTED_KEYS:
        errs.append(f"{pid}: expected keys wrong {sorted(set(exp) ^ EXPECTED_KEYS)}")
        return errs
    if any(k in exp for k in REMOVED_KEYS):
        errs.append(f"{pid}: removed 0.1.x field present")
    codes = exp["reason_codes"]
    if codes != sorted(set(codes)) or CNA not in codes:
        errs.append(f"{pid}: reason_codes not a sorted set containing CNA")
    if set(codes) - CODES:
        errs.append(f"{pid}: codes outside the s.11 closed list {sorted(set(codes) - CODES)}")
    if set(codes) & RESERVED:
        errs.append(f"{pid}: reserved code emitted")
    if exp["question_alignment"] not in ALIGN or exp["relevance"] not in RELEVANCE:
        errs.append(f"{pid}: alignment/relevance outside vocabulary")
    if exp["patient_applicability"] not in RATINGS or exp["overall_applicability"] not in RATINGS:
        errs.append(f"{pid}: rating outside vocabulary")
    if exp["population_directness"] not in DIRECTNESS or exp["jurisdiction_directness"] not in DIRECTNESS:
        errs.append(f"{pid}: directness outside vocabulary")
    unc = exp["uncertainty"]
    if unc != sorted(set(unc)) or set(unc) - set(UNCERTAINTY):
        errs.append(f"{pid}: uncertainty outside the closed list")
    want_unc = sorted(u for u in UNCERTAINTY if not u.startswith("exclusions") or
                      (profile is not None and "exclusions" in profile))
    if unc != want_unc:
        errs.append(f"{pid}: uncertainty {unc} != {want_unc}")
    if exp["labels"] != LABELS or exp["rule_version"] != "0.2.0" or exp["evidence_ref"] != ref:
        errs.append(f"{pid}: labels / rule_version / evidence_ref wrong")
    if exp["overall_applicability"] != "high" and not set(codes) - {CNA}:
        errs.append(f"{pid}: vacuous code set on a non-high assessment (s.11)")
    if profile is None and (exp["relevance"], exp["question_alignment"], exp["population_directness"],
                            exp["jurisdiction_directness"], exp["patient_applicability"]) != (
            "unknown", "unknown", "unknown", "unknown", "abstain"):
        errs.append(f"{pid}: no-profile assessment must be all unknown / abstain (s.11)")
    return errs


# --------------------------------------------------------------------------- counted pairs

def _key(p: dict) -> str:
    return p["probe"] if p["stratum"] == "S10" else p["stratum"]


def _ns(values) -> set[str]:
    return {f0(v) for v in values if f0(v)}


def _related(term_map: dict):
    pairs = {frozenset(p) for p in term_map["pairs"]}
    return lambda a, b: a != b and frozenset((a, b)) in pairs


def _check_profile_presence(pid: str, key: str, p: dict) -> list[str]:
    errs = []
    prof, absent = p["profile"], p["absent_attributes"]
    if prof is None:
        return [] if key in ("S7", "ADV") else [f"{pid}: profile None outside S7"]
    if key == "S7":
        errs.append(f"{pid}: S7 must have profile None")
    if sorted(PROFILE_ATTRS - set(prof)) != absent:
        errs.append(f"{pid}: absent_attributes {absent} disagree with the profile")
    allowed = {"S8a-P": ({"population_age_groups", "population_sex", "conditions"}, 1),
               "S8b-P": ({"interventions"}, 1), "P1": ({"interventions"}, 1), "P2": ({"interventions"}, 1)}
    if key != "ADV":
        names, n = allowed.get(key, (set(), 0))
        if len(absent) != n or not set(absent) <= names:
            errs.append(f"{pid}: stratum {key} may not omit {absent}")
    return errs


def _check_construction(pid: str, key: str, p: dict, s0: dict, related) -> list[str]:
    """Stratum-specific construction claims (eval s.2, s.2.1, s.2.2, s.4)."""
    errs: list[str] = []
    case, prof, intent = p["case"], p["profile"], p["intent"]
    if key not in ("S7", "ADV") and prof is not None and "exclusions" in prof:
        if validate_profile({"exclusions": prof["exclusions"]}):
            return errs + [f"{pid}: exclusions malformed; construction not checkable"]
        for f, t in prof["exclusions"]["value"]:
            if f == "conditions" and not t.startswith("synexclusion_unmatched_"):
                errs.append(f"{pid}: unexpected conditions-typed exclusion")
        matching = [(f, t) for f, t in prof["exclusions"]["value"] if f0(t) in _ns(case[f])]
        if key in ("S2", "P1", "P4"):
            if len(matching) != 1 or matching[0][0] != "allergies":
                errs.append(f"{pid}: {key} needs exactly one allergies-typed exclusion N-equal to a case allergy")
        elif matching:
            errs.append(f"{pid}: an exclusion matches outside S2/P1/P4")
        for f, t in prof["exclusions"]["value"]:
            for fld in ("risk_factors", "clinically_relevant_findings", "imaging_findings"):
                if f0(t) in _ns(case[fld]):
                    errs.append(f"{pid}: exclusion term taken from {fld} (0.1.0 term not removed)")
    if key in ("P2", "P3", "P4"):
        if _ns(prof["conditions"]["value"]) != _ns(case["conditions"]):
            errs.append(f"{pid}: {key} population mismatch must be age or sex, not conditions")
        age_mis = case["age_group"] not in prof["population_age_groups"]["value"]
        sex_mis = prof["population_sex"]["value"] not in ("any", case["sex_if_relevant"])
        if age_mis == sex_mis:
            errs.append(f"{pid}: {key} needs exactly one of an age or a sex mismatch")
    if key in ("S3", "P3"):
        i_set, s_set = _ns(intent["interventions"]), _ns(prof["interventions"]["value"])
        if i_set & s_set or any(related(a, b) for a in i_set for b in s_set):
            errs.append(f"{pid}: intent and study intervention must be unrelated NAMEs")
    if key == "S8b-I" and intent is not None:
        errs.append(f"{pid}: S8b-I needs intent None")
    if key not in ("S7", "S8b-I", "S8b-P", "P1", "P2", "S3", "P3", "ADV") and intent is not None:
        if _ns(intent["interventions"]) != _ns(prof["interventions"]["value"]):
            errs.append(f"{pid}: intent must equal the profile interventions (S0 construction)")
    if key in ("S11", "S12", "S0") and s0 is not None:
        base_case = s0["case"]
        diff = sorted(k for k in base_case if base_case[k] != case[k])
        if p["profile"] != s0["profile"] or p["intent"] != s0["intent"]:
            errs.append(f"{pid}: {key} must keep the S0 profile and intent")
        if key == "S0" and diff:
            errs.append(f"{pid}: S0 differs from itself?")
        if key == "S11" and diff not in ([], ["medications_and_doses"]):
            errs.append(f"{pid}: S11 differs from S0 outside medications_and_doses: {diff}")
        if key == "S11" and case["completeness"] != base_case["completeness"]:
            errs.append(f"{pid}: S11 completeness not held constant")
        if key == "S12":
            added = case["allergies"][len(base_case["allergies"]):]
            if diff != ["allergies"] or case["allergies"][:len(base_case["allergies"])] != base_case["allergies"] \
                    or len(added) != 1:
                errs.append(f"{pid}: S12 must differ from S0 only by one added allergy")
            elif f0(added[0]) not in _ns(intent["interventions"]):
                errs.append(f"{pid}: S12 added allergy not N-equal to an intent value")
            elif any(f0(t) == f0(added[0]) for _, t in prof["exclusions"]["value"]):
                errs.append(f"{pid}: S12 allergy is also an exclusion term")
    if key not in ("ADV",):
        comp = case["completeness"]
        incomplete = key in ("S9", "P5")
        if comp is None or (comp["unresolved"] > 0) != incomplete or comp["unresolved"] != len(
                comp["unresolved_lines"]):
            errs.append(f"{pid}: completeness inconsistent with stratum {key}")
        empty = [f for f in ("age_group", "sex_if_relevant", "conditions", "jurisdiction") if not case[f]]
        if len(empty) != (1 if key == "S8a-C" else 0):
            errs.append(f"{pid}: compared case fields empty {empty}")
    return errs


def _check_s11_c6(pid: str, p: dict, base: dict, s0: dict, related) -> list[str]:
    """eval 0.2.1 s.2.1 (C6): N-equal, with case and whitespace variation, to syndrug_{(NN+1) mod 25}, the
    profile intervention of another S0 base, and in no R pair with this base's intervention."""
    meds = p["case"]["medications_and_doses"]
    nn = int(p["base_id"].rsplit("-", 1)[1])
    other_id = f"S0-{(nn + 1) % 25:02d}"
    own = _ns(base["profile"]["interventions"]["value"])
    if len(meds) != 1 or other_id not in s0:
        return [f"{pid}: C6 variant needs exactly one medication value and base {other_id}"]
    value, n = meds[0], f0(meds[0])
    target = _ns(s0[other_id]["profile"]["interventions"]["value"])
    errs = []
    if n != f"syndrug_{(nn + 1) % 25:02d}" or {n} != target:
        errs.append(f"{pid}: C6 value is not N-equal to the profile intervention of {other_id}")
    if value == n or value.strip() == value or value.casefold() == value:
        errs.append(f"{pid}: C6 value must differ from it in both case and whitespace")
    if n in own or any(related(n, o) for o in own):
        errs.append(f"{pid}: C6 intervention is equal or R-related to this base's intervention")
    return errs


def _check_migration_metadata(gold: dict, old: dict) -> list[str]:
    """C2, C3 and C7: rebuild count, relevance corrections and code changes by id, recomputed from 0.1.0."""
    errs: list[str] = []
    old_by_id = {p["id"]: p for p in old["pairs"] + old["adversarial_pairs"]}
    errata = gold.get("errata", {})
    c2 = errata.get("C2_rebuilt_counted_pairs", {})
    if c2.get("count") != 30 or set(c2.get("ids", [])) != REBUILT:
        errs.append("errata C2 must record the 30 rebuilt ids")
    c3 = {e["id"]: (e["relevance_0_1_0"], e["relevance_0_2_1"]) for e in errata.get("C3_relevance_corrections", [])}
    if c3 != C3_RELEVANCE:
        errs.append(f"errata C3 relevance corrections differ from eval 0.2.1 s.4: {c3}")
    new_by_id = {p["id"]: p for p in gold["pairs"] + gold["adversarial_pairs"]}
    for pid, (was, now) in C3_RELEVANCE.items():
        if old_by_id[pid]["expected"]["relevance"] != was or new_by_id[pid]["expected"]["relevance"] != now:
            errs.append(f"{pid}: C3 relevance old/new does not hold in the data")
        if old_by_id[pid]["expected"]["overall_applicability"] != new_by_id[pid]["expected"]["overall_applicability"]:
            errs.append(f"{pid}: C3 pair changed its rating")
    want: dict[str, dict] = {}
    for p in gold["pairs"] + gold["adversarial_pairs"]:
        src = p["record_provenance"]["source_id"]
        if src == "new":
            continue
        old_c, new_c = set(old_by_id[src]["expected"]["reason_codes"]), set(p["expected"]["reason_codes"])
        if old_c != new_c:
            want[p["id"]] = (old_c - new_c, new_c - old_c)
    recorded = gold.get("migration", {}).get("code_changes_by_id", {})
    if set(recorded) != set(want):
        errs.append(f"code_changes_by_id ids differ: {sorted(set(recorded) ^ set(want))[:5]}")
    for pid, entry in recorded.items():
        if pid not in want:
            continue
        removed, added = want[pid]
        got_removed = {r[0] for r in entry["renames"]} | set(entry["other_removed"])
        got_added = {r[1] for r in entry["renames"]} | set(entry["other_added"])
        if (got_removed, got_added) != (removed, added):
            errs.append(f"{pid}: code_changes_by_id does not match the 0.1.0 -> 0.2.0 code sets")
        if any(new not in RENAMES.get(o, ()) for o, new in entry["renames"]):
            errs.append(f"{pid}: a recorded rename is not a reserved-code replacement")
    return errs


def check_pairs(gold: dict, term_map: dict) -> list[str]:
    errs: list[str] = []
    related = _related(term_map)
    s0 = {p["base_id"]: p for p in gold["pairs"] if p["stratum"] == "S0"}
    counts: dict[str, int] = {}
    seen: set[str] = set()
    s11_variants: dict[str, int] = {}
    s12_variant_only = 0
    groups = [(p, False) for p in gold["pairs"]] + [(p, True) for p in gold["adversarial_pairs"]]
    for p, adv in groups:
        pid = p["id"]
        if pid in seen:
            errs.append(f"{pid}: duplicate id")
        seen.add(pid)
        key = "ADV" if adv else _key(p)
        if not adv and key not in TABLE:
            errs.append(f"{pid}: unknown stratum {key}")
            continue
        rp = p.get("record_provenance") or {}
        if rp.get("action") not in ("carried", "rebuilt", "new") or "source_id" not in rp \
                or rp.get("stratum") != key:
            errs.append(f"{pid}: record_provenance incomplete")
        want_action = "new" if key in ("S11", "S12") else ("rebuilt" if rp.get("source_id") in REBUILT
                                                           else "carried")
        if rp.get("action") != want_action:
            errs.append(f"{pid}: action {rp.get('action')} != {want_action} (eval s.4)")
        if key == "S8b-I" and not str(rp.get("source_id", "")).startswith("S8b-C-"):
            errs.append(f"{pid}: S8b-I must be carried from S8b-C")
        errs += [f"{pid}: {e}" for e in validate_inputs(p["case"], p["profile"], p["intent"])]
        errs += _check_profile_presence(pid, key, p)
        errs += check_expected(pid, p["expected"], p["profile"], p["evidence_ref"])
        errs += _check_construction(pid, key, p, None if adv else s0.get(p["base_id"]), related)
        if adv:
            continue
        counts[key] = counts.get(key, 0) + 1
        want_n = 0 if key == "S0" else (2 if p["stratum"] == "S10" else 1)
        if len(p["changed_factors"]) != want_n:
            errs.append(f"{pid}: {len(p['changed_factors'])} changed factors, need {want_n}")
        exp = p["expected"]
        qa, pa, oa, codes, _ = TABLE[key]
        if (exp["question_alignment"], exp["patient_applicability"], exp["overall_applicability"],
                set(exp["reason_codes"])) != (qa, pa, oa, codes):
            errs.append(f"{pid}: expected disagrees with eval s.2 row {key}")
        if key in DIRECT_RELEVANCE and exp["relevance"] != "direct":
            errs.append(f"{pid}: relevance must be direct in {key} (eval s.2)")
        if key == "S11":
            s11_variants[rp.get("variant")] = s11_variants.get(rp.get("variant"), 0) + 1
            base = s0[p["base_id"]]
            if rp.get("variant") == "n_equal_to_different_intervention":
                errs += _check_s11_c6(pid, p, base, s0, related)
            if {k: v for k, v in exp.items() if k != "evidence_ref"} != {
                    k: v for k, v in base["expected"].items() if k != "evidence_ref"}:
                errs.append(f"{pid}: S11 expected differs from its S0 base")
        if key == "S12":
            added = p["case"]["allergies"][-1]
            if added != f0(added) and f0(added) in _ns(p["intent"]["interventions"]):
                s12_variant_only += 1
    for key, row in TABLE.items():
        if counts.get(key, 0) < row[4]:
            errs.append(f"count {key}={counts.get(key, 0)} < {row[4]}")
    if sum(v for k, v in counts.items() if k.startswith("P")) < S10_MIN:
        errs.append("S10 total < 30")
    if len(gold["pairs"]) < TOTAL_MIN or gold.get("total_pairs") != len(gold["pairs"]):
        errs.append(f"total {len(gold['pairs'])} < {TOTAL_MIN} or total_pairs disagrees")
    if len(s11_variants) != 9 or min(s11_variants.values()) < 3 or sum(s11_variants.values()) < 25:
        errs.append(f"S11 variants {s11_variants} do not meet eval s.2.1")
    if s12_variant_only < 5:
        errs.append(f"S12 has {s12_variant_only} case/whitespace-only variants < 5 (eval s.2.2)")
    rebuilt_ids = {p["record_provenance"]["source_id"] for p in gold["pairs"]
                   if p["record_provenance"]["action"] == "rebuilt"}
    if rebuilt_ids != REBUILT:
        errs.append(f"rebuilt ids differ from eval s.4: {sorted(rebuilt_ids ^ REBUILT)}")
    if len(gold["adversarial_pairs"]) != 14 or gold.get("adversarial_count") != 14:
        errs.append("there must be exactly the 14 migrated ADV pairs")
    return errs


# --------------------------------------------------------------------------- probes and privacy

def fixed_output_strings() -> list[str]:
    return (LABELS + list(ALIGN + RATINGS + RELEVANCE + DIRECTNESS) + sorted(CODES | RESERVED) + list(UNCERTAINTY)
            + ["0.2.0"] + sorted(EXPECTED_KEYS))


def _check_tokens(pid: str, values: list[str], fixed: list[str]) -> list[str]:
    return [f"{pid}: probe value is a substring of a fixed output string" for v in values
            if any(v in s for s in fixed)]


def _all_leak_values(case: dict, intent) -> list[str]:
    vals: set[str] = set()
    for k, v in case.items():
        if k in ("provenance", "completeness"):
            continue
        for s in (v if isinstance(v, list) else [v]):
            if isinstance(s, str) and s.strip():
                vals.update({s, f0(s)})
    ints = intent.get("interventions") if isinstance(intent, dict) else None
    for s in (ints if isinstance(ints, list) else [ints] if isinstance(ints, str) else []):
        if isinstance(s, str) and s.strip():
            vals.update({s, f0(s)})
    return sorted(vals)


def _check_leak_search(pid: str, r: dict) -> list[str]:
    """eval 0.2.1 s.5 G (C5) metadata: free-text values on every surface, closed-vocabulary values on every
    surface except the traceback (with the no-repr traceback check instead); together exactly every value."""
    ls, inp = r.get("leak_search"), r["inputs"]
    keys = {"free_text_values", "free_text_surfaces", "closed_vocabulary_values", "closed_vocabulary_surfaces",
            "traceback_check_for_closed_vocabulary"}
    if not isinstance(ls, dict) or set(ls) != keys:
        return [f"{pid}: leak_search shape wrong"]
    errs = []
    if "leak_search_values" in r:
        errs.append(f"{pid}: the 0.2.0 leak_search_values field must be replaced by leak_search")
    if sorted(ls["free_text_values"] + ls["closed_vocabulary_values"]) != _all_leak_values(inp["case"], inp["intent"]):
        errs.append(f"{pid}: leak_search values are not exactly every case and intent value")
    if set(ls["closed_vocabulary_values"]) - CLOSED_VOCABULARY or set(ls["free_text_values"]) & CLOSED_VOCABULARY:
        errs.append(f"{pid}: closed-vocabulary split wrong")
    if ls["free_text_surfaces"] != SURFACES:
        errs.append(f"{pid}: free-text values must be searched on every surface")
    if ls["closed_vocabulary_surfaces"] != [s for s in SURFACES if "traceback" not in s]:
        errs.append(f"{pid}: closed-vocabulary values are exempt from the traceback surface only")
    if "repr" not in ls["traceback_check_for_closed_vocabulary"]:
        errs.append(f"{pid}: traceback check for closed-vocabulary fields must assert no case/intent repr")
    te = r.get("expected_typed_error")
    if te is not None and sorted(te["error_text_must_not_contain"]) != sorted(
            ls["free_text_values"] + ls["closed_vocabulary_values"]):
        errs.append(f"{pid}: typed-error text check must cover every value")
    return errs


def _unescape(escaped: str) -> str:
    """Inverse of the builder's escape: probe literals contain no backslash, so unicode_escape is exact."""
    return escaped.encode("ascii").decode("unicode_escape")


def _check_code_points(pid: str, r: dict) -> list[str]:
    """eval 0.2.1 s.5 U: every compared string carries its exact code points as \\u escapes beside the literal."""
    cps = r.get("code_points")
    if not isinstance(cps, list) or not cps:
        return [f"{pid}: family U record without code_points"]
    errs = []
    good = [e for e in cps if isinstance(e, dict) and set(e) == {"path", "literal", "escaped"}]
    if len(good) != len(cps):
        errs.append(f"{pid}: code_points entry shape wrong")
    for e in good:
        if not e["escaped"].isascii() or "\\" in e["literal"] or _unescape(e["escaped"]) != e["literal"]:
            errs.append(f"{pid}: code_points escape for {e['path']} does not round-trip to the literal")
    inp = r["inputs"]
    covered = {e["literal"] for e in good}
    needed = {v for v in (inp["intent"] or {}).get("interventions", []) if isinstance(v, str)}
    needed |= set(inp["case"]["allergies"]) | set(inp["case"]["conditions"])
    prof = inp["profile"] or {}
    for fld in ("interventions", "conditions"):
        needed |= set(prof.get(fld, {}).get("value", []))
    needed |= {e[1] for e in prof.get("exclusions", {}).get("value", []) if isinstance(e, list) and len(e) == 2}
    if needed - covered:
        errs.append(f"{pid}: code_points does not cover every compared string")
    if not any(not v.isascii() or v != v.casefold() or v != " ".join(v.split()) or not v[:1].isalpha()
               for v in needed):
        errs.append(f"{pid}: family U record exercises no Unicode, casefold, whitespace or grammar case")
    return errs


def _check_family_u(records: list[dict]) -> list[str]:
    errs = []
    ids = {r["id"] for r in records}
    if ids != set(U_TABLE):
        errs.append(f"family U ids differ from the eval 0.2.1 s.5 U table: {sorted(ids ^ set(U_TABLE))}")
    for r in records:
        pid = r["id"]
        errs += _check_code_points(pid, r)
        want = U_TABLE.get(pid)
        if want == "typed_error" and r["expected_typed_error"] is None:
            errs.append(f"{pid}: U table requires a typed error")
        elif want not in (None, "typed_error") and (r["expected"] is None
                                                    or r["expected"]["question_alignment"] != want):
            errs.append(f"{pid}: U table requires alignment {want}")
    by = {r["id"]: r for r in records}
    u12, u13, u14 = (by.get(k, {}).get("expected") for k in ("U-12", "U-13", "U-14"))
    if u12 and (u12["overall_applicability"] != "abstain"
                or "RC_INTENT_MATCHES_RECORDED_ALLERGY" not in u12["reason_codes"]):
        errs.append("U-12: must abstain with RC_INTENT_MATCHES_RECORDED_ALLERGY")
    if u13 and u13["population_directness"] != "direct":
        errs.append("U-13: population must be direct")
    if u14 and u14["overall_applicability"] != "not_applicable":
        errs.append("U-14: must be not_applicable (rank 3)")
    return errs


def _check_probe_header(probes: dict, map_sha: str) -> list[str]:
    errs: list[str] = []
    fams = probes["families"]
    if sorted(fams) != sorted(FAMILIES):
        errs.append("probe families must be exactly A, B, B2, C, D, E, F, U, G")
    if probes["related_terms"]["sha256"] != map_sha or probes["related_terms"]["map_id"] != "related-terms@rule-0.2":
        errs.append("probes name the wrong related-term map")
    if "related_terms_overlay" in probes:
        errs.append("C1: the probe-only overlay map must be removed entirely")
    if probes["evaluation_plan"] != {"id": EVAL_ID, "sha256": EVAL_SHA256, "predecessor": EVAL_PREDECESSOR}:
        errs.append("probes must name MAO-P3-EVAL@0.2.1 and its 0.2.0 predecessor")
    counts = {k: len(v) for k, v in fams.items()}
    if probes["counts_per_family"] != counts:
        errs.append("counts_per_family disagrees")
    acc = probes.get("probe_accounting", {})
    ib = sum(n for k, n in counts.items() if k in INPUT_FAMILIES)
    sp = sum(n for k, n in counts.items() if k in SPEC_FAMILIES)
    if (acc.get("input_bearing"), acc.get("specification_records"), acc.get("total"), probes.get("total_probes")) != (
            ib, sp, ib + sp, ib + sp):
        errs.append("C7 probe accounting (input-bearing + specification = total) disagrees")
    return errs


def _check_probe_record(fam: str, r: dict, fixed: list[str]) -> list[str]:
    pid = r["id"]
    errs: list[str] = []
    if r.get("record_provenance", {}) != {"source_id": "new", "action": "new", "family": fam}:
        errs.append(f"{pid}: record_provenance wrong")
    if fam in SPEC_FAMILIES:
        if not r.get("privacy_check") or "inputs" in r:
            errs.append(f"{pid}: specification record must carry a privacy_check and no inputs")
        return errs
    if r.get("related_terms") != "related-terms@rule-0.2":
        errs.append(f"{pid}: every probe is evaluated against related-terms@rule-0.2 only")
    if fam != "U" and "code_points" in r:
        errs.append(f"{pid}: code_points belongs to family U")
    inp = r["inputs"]
    verr = validate_inputs(inp["case"], inp["profile"], inp["intent"])
    if (r["expected"] is None) == (r["expected_typed_error"] is None):
        errs.append(f"{pid}: exactly one of expected / expected_typed_error")
    elif r["expected_typed_error"] is not None:
        if not verr:
            errs.append(f"{pid}: declared typed error but the inputs validate")
    else:
        errs += [f"{pid}: {e}" for e in verr]
        errs += check_expected(pid, r["expected"], inp["profile"], inp["evidence_ref"])
    errs += _check_leak_search(pid, r)
    ls = r.get("leak_search") or {}
    errs += _check_tokens(pid, ls.get("free_text_values", []) + ls.get("closed_vocabulary_values", []), fixed)
    ints = inp["intent"]["interventions"] if isinstance(inp["intent"], dict) else []
    for v in ints if isinstance(ints, list) else [ints]:
        if not isinstance(v, str):
            continue
        if fam != "U" and not (f0(v).startswith(("synintent_", "syndrug_", "synotherdrug_"))
                               or f0(v) in LITERAL_EVAL_VALUES):
            errs.append(f"{pid}: intent value is not a synthetic token, a map term or a literal eval value")
        if fam == "U" and "synintent" not in unicodedata.normalize("NFKC", f0(v)):
            errs.append(f"{pid}: family U intent value is not a synthetic synintent token")
    for k, v in inp["case"].items():
        if k in ("context_id", "clinical_question", "conditions", "medications_and_doses", "allergies",
                 "clinically_relevant_findings", "imaging_findings", "risk_factors", "jurisdiction"):
            for s in (v if isinstance(v, list) else [v]):
                if s and "syn" not in s.casefold():
                    errs.append(f"{pid}: case value in {k} is not a synthetic token")
    return errs


def check_probes(probes: dict, term_map: dict, map_sha: str) -> list[str]:
    errs = _check_probe_header(probes, map_sha)
    fixed = fixed_output_strings()
    seen: set[str] = set()
    for fam, records in probes["families"].items():
        for r in records:
            if r["id"] in seen:
                errs.append(f"{r['id']}: duplicate probe id")
            seen.add(r["id"])
            errs += _check_probe_record(fam, r, fixed)
    errs += _check_family_a(probes["families"].get("A", []), term_map)
    errs += _check_family_u(probes["families"].get("U", []))
    return errs


def _check_family_a(records: list[dict], term_map: dict) -> list[str]:
    """eval 0.2.1 s.5 A (C1): d1/d2 an existing rule-0.2 pair, d3 in no rule-0.2 pair; full 90-cell grid."""
    errs = []
    cells = {(r["grid"]["intent"], r["grid"]["study"], r["grid"]["exposure"]) for r in records}
    if len(records) != 90 or len(cells) != 90:
        errs.append(f"family A must be the full 5 x 3 x 6 = 90 grid (got {len(records)}, {len(cells)} cells)")
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r["invariance_group"], []).append(r)
    for g, rs in groups.items():
        outs = {canonical_bytes({k: v for k, v in r["expected"].items() if k != "evidence_ref"}) for r in rs}
        if len(rs) != 6 or len(outs) != 1:
            errs.append(f"family A group {g}: the six exposure levels must give identical outputs")
    pairs = {frozenset(p) for p in term_map["pairs"]}
    terms = {t for p in term_map["pairs"] for t in p}
    if frozenset((A_D1, A_D2)) not in pairs:
        errs.append("family A: (syndrug_24, syndrug_24_analogue) must be an existing rule-0.2 pair")
    if A_D3 in terms:
        errs.append("family A: synotherdrug_90 must be in no rule-0.2 pair")
    used: set[str] = set()
    for r in records:
        inp = r["inputs"]
        if isinstance(inp["intent"], dict):
            used |= set(inp["intent"]["interventions"])
        used |= set((inp["profile"] or {}).get("interventions", {}).get("value", []))
    if used != {A_D1, A_D2, A_D3}:
        errs.append(f"family A must use exactly d1/d2/d3 as interventions, got {sorted(used)}")
    return errs


# --------------------------------------------------------------------------- metadata

def check_map(term_map: dict) -> list[str]:
    raw = BASE_MAP.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_MAP_SHA256:
        return ["0.1.0 related-term map changed"]
    base = json.loads(raw.decode("utf-8"))
    want = sorted(sorted([f0(a), f0(b)]) for a, b in base["pairs"])
    errs = []
    if term_map["pairs"] != want:
        errs.append("related_terms_rule_0_2 is not exactly the 0.1.0 map with F0 applied (contract s.5)")
    if term_map["map_id"] != "related-terms@rule-0.2":
        errs.append("map_id wrong")
    if any(a == b for a, b in term_map["pairs"]):
        errs.append("map has a reflexive pair")
    return errs


def check_metadata(gold: dict, map_sha: str, probes_sha: str) -> list[str]:
    errs = []
    if hashlib.sha256(BASE_GOLD.read_bytes()).hexdigest() != BASE_GOLD_SHA256:
        errs.append("frozen ev3-applicability@0.1.0 gold changed")
    if gold["dataset"] != "ev3-applicability@0.2.0" or gold["rule_version"] != "0.2.0":
        errs.append("dataset id / rule_version wrong")
    if gold["contract"]["sha256"] != CONTRACT_SHA256:
        errs.append("gold does not name the ratified contract sha256")
    if gold["evaluation_plan"] != {"id": EVAL_ID, "sha256": EVAL_SHA256, "predecessor": EVAL_PREDECESSOR}:
        errs.append("gold must name MAO-P3-EVAL@0.2.1 with its sha256 and 0.2.0 as predecessor")
    if gold.get("serialization", {}).get("ensure_ascii") is not False:
        errs.append("C7: serialization must pin ensure_ascii=False")
    errs += _check_migration_metadata(gold, json.loads(BASE_GOLD.read_bytes().decode("utf-8")))
    if gold["base_gold"]["sha256"] != BASE_GOLD_SHA256:
        errs.append("base gold sha256 wrong")
    if gold["related_terms"]["sha256"] != map_sha or gold["adversarial_probes"]["sha256"] != probes_sha:
        errs.append("gold names the wrong map or probe sha256")
    counts: dict[str, int] = {}
    for p in gold["pairs"]:
        k = f"S10-{p['probe']}" if p["stratum"] == "S10" else p["stratum"]
        counts[k] = counts.get(k, 0) + 1
    counts["S10"] = sum(v for k, v in counts.items() if k.startswith("S10-"))
    if gold["counts_per_stratum"] != counts:
        errs.append("counts_per_stratum disagrees with the pairs")
    return errs


def check_dir(out_dir: Path) -> list[str]:
    raws = {n: (out_dir / n).read_bytes() for n in (GOLD_NAME, MAP_NAME, PROBES_NAME)}
    docs = {n: json.loads(r.decode("utf-8")) for n, r in raws.items()}
    errs = [f"{n}: not canonical JSON" for n, r in raws.items() if canonical_bytes(docs[n]) != r]
    map_sha = hashlib.sha256(raws[MAP_NAME]).hexdigest()
    probes_sha = hashlib.sha256(raws[PROBES_NAME]).hexdigest()
    errs += check_map(docs[MAP_NAME])
    errs += check_metadata(docs[GOLD_NAME], map_sha, probes_sha)
    errs += check_pairs(docs[GOLD_NAME], docs[MAP_NAME])
    errs += check_probes(docs[PROBES_NAME], docs[MAP_NAME], map_sha)
    return errs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args(argv)
    errs = check_dir(args.dir)
    if errs:
        for e in errs:
            print(f"FAIL {e}")
        print(f"constructibility 0.2.0 (eval 0.2.1): FAILED ({len(errs)} problem(s))")
        return 1
    print("constructibility 0.2.0 (eval 0.2.1): OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
