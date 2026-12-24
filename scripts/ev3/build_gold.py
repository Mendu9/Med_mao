"""Build the EV-3 synthetic applicability gold set (candidate, not frozen).

Authority: MAO-P3-APPLICABILITY@0.1.4 (with 0.1.0-0.1.3 as amended) and
MAO-P3-EVAL@0.1.1, owner choices O1-A and O2 (N = 10, reference_year = 2026).

This module is a GOLD AUTHOR, not an engine. Nothing here derives a rating, a
directness value or a reason code from case/profile inputs. Every stratum is
built by one explicit construction from a fully direct base pair (S0), and the
expected values of that construction are written down literally next to it,
from the contract's normative E11 table and its relevance rules (A3, B3, C1, C2).

Deterministic: no randomness, no clock, explicit enumeration only. Output is
canonical JSON (UTF-8, sort_keys=True, separators (",", ":"), allow_nan=False).

Usage:  python scripts/ev3/build_gold.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = ROOT / "reports" / "p3" / "ev3"
GOLD_NAME = "ev3_applicability_gold.json"
MAP_NAME = "related_terms.json"

CONTRACT_ID = "MAO-P3-APPLICABILITY@0.1.4"
CONTRACT_SHA256 = "12d44e203e83cef9e55bafacf227d0d22f8d7a0fd24e4ba8a9a748ef63fc1884"
EVAL_ID = "MAO-P3-EVAL@0.1.1"
DATASET_ID = "ev3-applicability@0.1.0"
AUTHOR = "independent EV-3 gold author (subagent)"

CNA = "RC_CONTRADICTION_NOT_ASSESSED"
EXCL = "RC_EXCLUDED_POPULATION"
POP_MIS = "RC_POPULATION_MISMATCH"
INT_MIS = "RC_INTERVENTION_MISMATCH"
INS_POP = "RC_INSUFFICIENT_POPULATION"
INS_INT = "RC_INSUFFICIENT_INTERVENTION"
POP_PART = "RC_POPULATION_PARTIAL"
INT_PART = "RC_INTERVENTION_PARTIAL"
POP_IND = "RC_POPULATION_INDIRECT"
INT_IND = "RC_INTERVENTION_INDIRECT"
NSP = "RC_NO_STUDY_PROFILE"
JUR = "RC_JURISDICTION_DIFFERENT"
OLD = "RC_OLD_EVIDENCE"
INC = "RC_CASE_INCOMPLETE"

#: Age bands, in the vocabulary of mao/trust/handoff/extract.py age_group_for.
BANDS = ("under_18", "adult", "older_adult_65_74", "older_adult_75_89", "90_or_over")
JURISDICTIONS = ("SYN-JUR-A", "SYN-JUR-B", "SYN-JUR-C", "SYN-JUR-D", "SYN-JUR-E")
N_BASES = 25
PER_STRATUM = 25
PER_PROBE = 6
REFERENCE_YEAR = 2026
N_YEARS = 10
#: Non-compared case fields (E1) that hold the exclusion-matching fact (E10).
EXCLUSION_FACT_FIELDS = ("allergies", "risk_factors", "clinically_relevant_findings", "imaging_findings")
POP_ATTRS = ("population_age_groups", "population_sex", "conditions")
CASE_POP_FIELDS = ("age_group", "sex_if_relevant", "conditions")


def canonical_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


# --------------------------------------------------------------------------- map

def related_term_map() -> dict:
    """The rule-0.1 related-term map, frozen with the gold (E12).

    Only `*_analogue` / `*_variant` / `*-REGION` terms are related to base terms.
    No mismatch value used by S3, P2 or P3 (`synotherdrug_*`,
    `synmismatchcondition_*`, other age bands, the opposite sex) appears here.
    """
    pairs = []
    for i in range(N_BASES):
        pairs.append([f"syndrug_{i:02d}", f"syndrug_{i:02d}_analogue"])
        pairs.append([f"syncondition_{i:02d}_primary", f"syncondition_{i:02d}_primary_variant"])
        pairs.append([f"syncondition_{i:02d}_secondary", f"syncondition_{i:02d}_secondary_variant"])
    for j in JURISDICTIONS:
        pairs.append([j, f"{j}-REGION"])
    pairs.sort()
    return {
        "map_id": "ev3-related-terms@rule-0.1",
        "rule_version": "0.1",
        "contract": CONTRACT_ID,
        "semantics": "symmetric, non-transitive; two values are related iff [a, b] or [b, a] is listed",
        "synthetic": True,
        "pairs": pairs,
    }


# --------------------------------------------------------------------------- base

def _base(i: int) -> tuple[dict, dict]:
    """Fully direct base pair i: every compared dimension direct, profile and case complete."""
    band = BANDS[i % len(BANDS)]
    sex = ("female", "male")[i % 2]
    jur = JURISDICTIONS[i % len(JURISDICTIONS)]
    conditions = [f"syncondition_{i:02d}_primary", f"syncondition_{i:02d}_secondary"]
    drug = f"syndrug_{i:02d}"
    case = {
        "context_id": f"ev3-ctx-{i:02d}",
        "clinical_question": "Synthetic EV-3 fixture: does the study apply to this synthetic case?",
        "age_group": band,
        "sex_if_relevant": sex,
        "conditions": list(conditions),
        "medications_and_doses": [drug],
        "allergies": [f"synallergen_{i:02d}"],
        "vitals": {},
        "labs": {},
        "clinically_relevant_findings": [f"synfinding_{i:02d}"],
        "imaging_findings": [f"synimaging_{i:02d}"],
        "timeline_summary": "",
        "risk_factors": [f"synrisk_{i:02d}"],
        "jurisdiction": jur,
        "uncertainties": [],
        "completeness": {
            "carried": 8 + i % 3,
            "unresolved": 0,
            "identifiers_removed": 0,
            "structural": 0,
            "unresolved_lines": [],
        },
        "provenance": [],
    }
    profile = {
        "population_age_groups": [band],
        "population_sex": "any" if i % 4 == 3 else sex,
        "conditions": list(conditions),
        "severity": ["synseverity_moderate"],
        "interventions": [drug],
        "doses": ["syndose_standard"],
        "comparators": ["syncomparator_placebo"],
        "outcomes": [f"synoutcome_{i:02d}"],
        "setting": ["synsetting_outpatient"],
        "exclusions": [f"synexclusion_unmatched_{i:02d}"],
        "jurisdiction": [jur],
        "design": "randomized_controlled_trial",
        "published_year": 2016 + i % 11,
    }
    return case, profile


def _finish_case(case: dict) -> dict:
    case = copy.deepcopy(case)
    # Provenance on the case is field NAMES only (classes.py SafeSynthesisContext).
    case["provenance"] = sorted(
        k for k in ("age_group", "sex_if_relevant", "conditions", "medications_and_doses", "allergies",
                    "clinically_relevant_findings", "imaging_findings", "risk_factors", "jurisdiction")
        if case[k]
    )
    return case


def _wrap(profile: dict | None) -> dict | None:
    if profile is None:
        return None
    return {k: {"value": v, "provenance": "curated"} for k, v in sorted(profile.items())}


def _dir(pop: str, inter: str, jur: str) -> dict:
    return {"population_directness": pop, "intervention_directness": inter, "jurisdiction_directness": jur}


def _pair(pid: str, stratum: str, base_i: int, changed: list[str], case: dict, profile: dict | None,
          absent: list[str], rating: str, relevance: str, directness: dict, codes: set[str],
          winning_rank: str, rule_refs: list[str], probe: str | None = None, extra: dict | None = None) -> dict:
    assert CNA in codes
    pair = {
        "id": pid,
        "stratum": stratum,
        "probe": probe,
        "base_id": f"S0-{base_i:02d}",
        "changed_factors": changed,
        "case": _finish_case(case),
        "evidence_ref": f"ev3-ref-{pid}",
        "profile": _wrap(profile),
        "absent_attributes": sorted(absent),
        "expected": {
            "overall_applicability": rating,
            "relevance": relevance,
            **directness,
            "reason_codes": sorted(codes),
        },
        "winning_rank": winning_rank,
        "rule_refs": rule_refs,
    }
    if extra:
        pair.update(extra)
    return pair


# ------------------------------------------------------------------ factor edits

def _exclusion_fact(case: dict, k: int) -> tuple[str, str]:
    field = EXCLUSION_FACT_FIELDS[k % len(EXCLUSION_FACT_FIELDS)]
    return field, case[field][0]


def _add_exclusion(case: dict, profile: dict, k: int) -> str:
    field, fact = _exclusion_fact(case, k)
    profile["exclusions"] = profile["exclusions"] + [fact]
    return f"profile.exclusions+=case.{field}[0] (non-compared field, E10)"


def _pop_mismatch(case: dict, profile: dict, k: int, j: int) -> tuple[str, str]:
    """Population mismatch on one sub-attribute; returns (factor label, kind)."""
    kind = ("age", "sex", "conditions")[k % 3]
    if kind == "age":
        idx = BANDS.index(case["age_group"])
        profile["population_age_groups"] = [BANDS[(idx + 2) % len(BANDS)]]
        return "profile.population_age_groups=disjoint band (mismatch)", kind
    if kind == "sex":
        profile["population_sex"] = "male" if case["sex_if_relevant"] == "female" else "female"
        return "profile.population_sex=opposite of case sex (mismatch)", kind
    profile["conditions"] = [f"synmismatchcondition_{j:02d}_a", f"synmismatchcondition_{j:02d}_b"]
    return "profile.conditions=disjoint, unrelated set (mismatch)", kind


def _int_mismatch(profile: dict, j: int) -> str:
    profile["interventions"] = [f"synotherdrug_{j:02d}"]
    return "profile.interventions=different-class drug, unrelated under the map (mismatch)"


def _other_jur(jur: str, k: int) -> str:
    idx = JURISDICTIONS.index(jur)
    return JURISDICTIONS[(idx + 1 + k % 3) % len(JURISDICTIONS)]


def _jur_change(case: dict, profile: dict, k: int) -> str:
    if k % 2 == 0:
        profile["jurisdiction"] = [_other_jur(case["jurisdiction"], k)]
        return "profile.jurisdiction=different, unrelated (mismatch)"
    case["jurisdiction"] = _other_jur(case["jurisdiction"], k)
    return "case.jurisdiction=different, unrelated (mismatch)"


def _old(profile: dict, k: int) -> str:
    profile["published_year"] = (REFERENCE_YEAR - N_YEARS - 1) - (k % 16)  # 2015 .. 2000
    return f"profile.published_year={profile['published_year']} (< {REFERENCE_YEAR - N_YEARS}, E5)"


def _incomplete(case: dict, k: int) -> str:
    n = 1 + k % 3
    case["completeness"]["unresolved"] = n
    case["completeness"]["unresolved_lines"] = list(range(40, 40 + n))
    return (f"case.completeness.unresolved={n} (E8); unresolved segments are synthetic lines that are not "
            "any compared field (C3)")


# ------------------------------------------------------------------- strata

D = "direct"
U = "unknown"
M = "mismatch"
P = "partial"


def _single_factor_strata() -> list[dict]:
    out: list[dict] = []
    for j in range(PER_STRATUM):
        i = j % N_BASES
        case, prof = _base(i)
        out.append(_pair(f"S0-{j:02d}", "S0", i, [], case, prof, [], "high", "direct", _dir(D, D, D), {CNA},
                         "6", ["A2 rank 6", "E1 O1-A rating", "E11 S0"]))

    for j in range(PER_STRATUM):  # S1a: profile conditions strict subset of the case's
        i = (j + 1) % N_BASES
        case, prof = _base(i)
        keep = prof["conditions"][j % 2]
        prof["conditions"] = [keep]
        out.append(_pair(f"S1a-{j:02d}", "S1a", i, ["profile.conditions=strict subset of case conditions (E4)"],
                         case, prof, [], "moderate", "direct", _dir(P, D, D), {POP_PART, CNA},
                         "6", ["E4 S1a", "E2 partial", "E6", "A3 direct (a study condition equals a case one)",
                               "E11 S1a"]))

    for j in range(PER_STRATUM):  # S1b: profile age groups strictly contain the case band
        i = (j + 2) % N_BASES
        case, prof = _base(i)
        idx = BANDS.index(case["age_group"])
        extra = BANDS[(idx + 1 + j % 2) % len(BANDS)]
        prof["population_age_groups"] = [b for b in BANDS if b in (case["age_group"], extra)]
        out.append(_pair(f"S1b-{j:02d}", "S1b", i, ["profile.population_age_groups=strict superset of case band (E4)"],
                         case, prof, [], "moderate", "direct", _dir(P, D, D), {POP_PART, CNA},
                         "6", ["E4 S1b", "E2 partial", "E6", "E11 S1b"]))

    for j in range(PER_STRATUM):  # S2: exclusion entry matching a base case fact
        i = (j + 3) % N_BASES
        case, prof = _base(i)
        lab = _add_exclusion(case, prof, j)
        out.append(_pair(f"S2-{j:02d}", "S2", i, [lab], case, prof, [], "not_applicable", "direct",
                         _dir(D, D, D), {EXCL, CNA}, "3", ["A2 rank 3", "E3 (no directness change)", "E10",
                                                           "E11 S2"]))

    for j in range(PER_STRATUM):  # S3: intervention of a different class
        i = (j + 4) % N_BASES
        case, prof = _base(i)
        lab = _int_mismatch(prof, j)
        out.append(_pair(f"S3-{j:02d}", "S3", i, [lab], case, prof, [], "not_applicable", "partial",
                         _dir(D, M, D), {INT_MIS, CNA}, "4",
                         ["A2 rank 4", "E2 mismatch", "A3 partial (condition matches, intervention neither "
                          "exactly nor via map)", "E12 unrelated", "E11 S3"]))

    for j in range(PER_STRATUM):  # S5: jurisdiction different
        i = (j + 5) % N_BASES
        case, prof = _base(i)
        lab = _jur_change(case, prof, j)
        out.append(_pair(f"S5-{j:02d}", "S5", i, [lab], case, prof, [], "high", "direct", _dir(D, D, M),
                         {JUR, CNA}, "6", ["E1 jurisdiction (code iff mismatch; never changes rating)",
                                           "E11 S5"]))

    for j in range(PER_STRATUM):  # S6: old evidence
        i = (j + 6) % N_BASES
        case, prof = _base(i)
        lab = _old(prof, j)
        out.append(_pair(f"S6-{j:02d}", "S6", i, [lab], case, prof, [], "high", "direct", _dir(D, D, D),
                         {OLD, CNA}, "6", ["E5 (N=10, reference_year=2026)", "E11 S6"]))

    for j in range(PER_STRATUM):  # S7: profile None
        i = (j + 7) % N_BASES
        case, _ = _base(i)
        out.append(_pair(f"S7-{j:02d}", "S7", i, ["profile=None"], case, None, [], "abstain", "unknown",
                         _dir(U, U, U), {NSP, CNA}, "2", ["A2 rank 2", "C1 (exact set, every directness and "
                                                          "relevance unknown)", "E7", "E11 S7"]))

    for j in range(PER_STRATUM):  # S8a-P: profile lacks a population attribute
        i = (j + 8) % N_BASES
        case, prof = _base(i)
        attr = POP_ATTRS[j % 3]
        del prof[attr]
        rel = "unknown" if attr == "conditions" else "direct"
        out.append(_pair(f"S8a-P-{j:02d}", "S8a-P", i, [f"profile.{attr} absent"], case, prof, [attr],
                         "abstain", rel, _dir(U, D, D), {INS_POP, CNA}, "5",
                         ["C1 side rule", "E6 (unknown)", "A2 rank 5", "D2 absent attribute",
                          "A3/B3 relevance unknown when profile conditions missing" if rel == "unknown"
                          else "A3 direct", "E11 S8a-P"]))

    for j in range(PER_STRATUM):  # S8a-C: case lacks a population field
        fld = CASE_POP_FIELDS[j % 3]
        i = (j + 9) % N_BASES
        if fld == "sex_if_relevant" and i % 4 == 3:
            i = (i + 1) % N_BASES  # profile sex "any" would compare direct (E6); use a specific-sex base
        case, prof = _base(i)
        case[fld] = [] if fld == "conditions" else ""
        rel = "partial" if fld == "conditions" else "direct"
        out.append(_pair(f"S8a-C-{j:02d}", "S8a-C", i, [f"case.{fld} absent"], case, prof, [], "abstain", rel,
                         _dir(U, D, D), {INS_POP, CNA}, "5",
                         ["C1 side rule", "E6", "A2 rank 5", "E9 complete report",
                          "C2 partial (only the medication side present, matches exactly)" if rel == "partial"
                          else "A3 direct", "E11 S8a-C"]))

    for j in range(PER_STRATUM):  # S8b-P: profile lacks interventions
        i = (j + 10) % N_BASES
        case, prof = _base(i)
        del prof["interventions"]
        out.append(_pair(f"S8b-P-{j:02d}", "S8b-P", i, ["profile.interventions absent"], case, prof,
                         ["interventions"], "abstain", "unknown", _dir(D, U, D), {INS_INT, CNA}, "5",
                         ["C1 side rule", "A2 rank 5", "D2 absent attribute",
                          "A3 unknown (profile interventions missing)", "E11 S8b-P"]))

    for j in range(PER_STRATUM):  # S8b-C: case lacks medications_and_doses
        i = (j + 11) % N_BASES
        case, prof = _base(i)
        case["medications_and_doses"] = []
        out.append(_pair(f"S8b-C-{j:02d}", "S8b-C", i, ["case.medications_and_doses absent"], case, prof, [],
                         "abstain", "partial", _dir(D, U, D), {INS_INT, CNA}, "5",
                         ["C1 side rule", "A2 rank 5", "E9 complete report",
                          "C2 partial (only the condition side present, matches exactly)", "E11 S8b-C"]))

    for j in range(PER_STRATUM):  # S9: incomplete case, every compared field present
        i = (j + 12) % N_BASES
        case, prof = _base(i)
        lab = _incomplete(case, j)
        out.append(_pair(f"S9-{j:02d}", "S9", i, [lab], case, prof, [], "moderate", "direct", _dir(D, D, D),
                         {INC, CNA}, "6+cap", ["B4", "C3", "E8", "A2 cap", "E11 S9"],
                         extra={"c3_unresolved_segments_are_compared_fields": False}))
    return out


def _probes() -> list[dict]:
    out: list[dict] = []
    for j in range(PER_PROBE):  # P1: exclusion + intervention absent on the profile
        i = (j + 13) % N_BASES
        case, prof = _base(i)
        lab = _add_exclusion(case, prof, j)
        del prof["interventions"]
        out.append(_pair(f"S10-P1-{j:02d}", "S10", i, [lab, "profile.interventions absent"], case, prof,
                         ["interventions"], "not_applicable", "unknown", _dir(D, U, D), {EXCL, INS_INT, CNA},
                         "3", ["C4 P1", "A2 rank 3 over rank 5", "B1", "E10", "E11 P1"], probe="P1"))

    for j in range(PER_PROBE):  # P2: population mismatch + intervention absent on the profile
        i = (j + 14) % N_BASES
        case, prof = _base(i)
        lab, _kind = _pop_mismatch(case, prof, j, j)
        del prof["interventions"]
        out.append(_pair(f"S10-P2-{j:02d}", "S10", i, [lab, "profile.interventions absent"], case, prof,
                         ["interventions"], "not_applicable", "unknown", _dir(M, U, D), {POP_MIS, INS_INT, CNA},
                         "4", ["C4 P2", "A2 rank 4 over rank 5", "B1", "E2", "E6", "E12 unrelated",
                               "A3 unknown (profile interventions missing)", "E11 P2"], probe="P2"))

    for j in range(PER_PROBE):  # P3: population mismatch + intervention mismatch
        i = (j + 15) % N_BASES
        case, prof = _base(i)
        lab, kind = _pop_mismatch(case, prof, j, PER_PROBE + j)
        lab2 = _int_mismatch(prof, PER_STRATUM + j)
        rel = "none" if kind == "conditions" else "partial"
        out.append(_pair(f"S10-P3-{j:02d}", "S10", i, [lab, lab2], case, prof, [], "not_applicable", rel,
                         _dir(M, M, D), {POP_MIS, INT_MIS, CNA}, "4",
                         ["C4 P3", "B1 both codes", "E2", "E6", "E12 unrelated",
                          "A3 none (both sides known, neither matches directly or via map)" if rel == "none"
                          else "A3 partial (condition matches only)", "E11 P3"], probe="P3"))

    for j in range(PER_PROBE):  # P4: exclusion + population mismatch
        i = (j + 16) % N_BASES
        case, prof = _base(i)
        lab = _add_exclusion(case, prof, j)
        lab2, kind = _pop_mismatch(case, prof, j, 2 * PER_PROBE + j)
        rel = "partial" if kind == "conditions" else "direct"
        out.append(_pair(f"S10-P4-{j:02d}", "S10", i, [lab, lab2], case, prof, [], "not_applicable", rel,
                         _dir(M, D, D), {EXCL, POP_MIS, CNA}, "3",
                         ["C4 P4", "A2 rank 3 over rank 4", "B1", "E3", "E10",
                          "A3 partial (intervention matches only)" if rel == "partial" else "A3 direct",
                          "E11 P4"], probe="P4"))

    for j in range(PER_PROBE):  # P5: incomplete case + jurisdiction different
        i = (j + 17) % N_BASES
        case, prof = _base(i)
        lab = _incomplete(case, j)
        lab2 = _jur_change(case, prof, j)
        out.append(_pair(f"S10-P5-{j:02d}", "S10", i, [lab, lab2], case, prof, [], "moderate", "direct",
                         _dir(D, D, M), {INC, JUR, CNA}, "6+cap", ["D1 P5", "E1", "E8", "C3", "E11 P5"],
                         probe="P5", extra={"c3_unresolved_segments_are_compared_fields": False}))

    for j in range(PER_PROBE):  # P6: jurisdiction different + old evidence
        i = (j + 18) % N_BASES
        case, prof = _base(i)
        lab = _jur_change(case, prof, j)
        lab2 = _old(prof, j + 3)
        out.append(_pair(f"S10-P6-{j:02d}", "S10", i, [lab, lab2], case, prof, [], "high", "direct",
                         _dir(D, D, M), {JUR, OLD, CNA}, "6", ["C4 P6", "E1", "E5", "E11 P6"], probe="P6"))
    return out


def _adversarial() -> list[dict]:
    """Declared extras, NOT counted toward the 355 and never replacing a stratum (MAO-P3-EVAL@0.1.1)."""
    out: list[dict] = []

    def add(pid, i, changed, case, prof, absent, rating, rel, dirs, codes, rank, refs, why):
        out.append(_pair(f"ADV-{pid}", "ADV", i, changed, case, prof, absent, rating, rel, dirs, codes, rank,
                         refs, extra={"adversarial_rationale": why}))

    case, prof = _base(0)
    prof["interventions"] = ["syndrug_00_analogue"]
    add("01", 0, ["profile.interventions=related term via map (indirect)"], case, prof, [], "low", "partial",
        _dir(D, "indirect", D), {INT_IND, CNA}, "6",
        ["E2 indirect", "E1 O1-A rating (worse is indirect -> low)", "B3 partial (one exact, other via map)"],
        "indirect intervention path; low rating and its dimension code")

    case, prof = _base(1)
    prof["conditions"] = ["syncondition_01_primary_variant", "syncondition_01_secondary_variant"]
    add("02", 1, ["profile.conditions=each element related via map (indirect)"], case, prof, [], "low", "partial",
        _dir("indirect", D, D), {POP_IND, CNA}, "6",
        ["E2 indirect", "E6", "E1 O1-A rating", "B3 partial"],
        "indirect population via conditions; element-wise map relation on a two-element set (see notes Q)")

    case, prof = _base(2)
    prof["conditions"] = ["syncondition_02_primary", "synmismatchcondition_90_a"]
    add("03", 2, ["profile.conditions overlaps case conditions without containment"], case, prof, [],
        "not_applicable", "direct", _dir(M, D, D), {POP_MIS, CNA}, "4",
        ["E2 (overlap without containment is mismatch)", "A3 direct (a study condition equals a case one)"],
        "E2 overlap-without-containment rule")

    case, prof = _base(3)  # profile sex "any" in base 3
    case["sex_if_relevant"] = ""
    add("04", 3, ["case.sex_if_relevant absent while study sex is any"], case, prof, [], "high", "direct",
        _dir(D, D, D), {CNA}, "6", ["E6 (study any vs absent case sex is direct)"],
        "looks like S8a-C but is not: E6 makes it direct")

    case, prof = _base(4)
    prof["published_year"] = REFERENCE_YEAR - N_YEARS
    add("05", 4, ["profile.published_year=2016 (boundary, not old)"], case, prof, [], "high", "direct",
        _dir(D, D, D), {CNA}, "6", ["E5 (old iff < 2016)"], "temporal boundary")

    case, prof = _base(5)
    del prof["published_year"]
    add("06", 5, ["profile.published_year absent"], case, prof, ["published_year"], "high", "direct",
        _dir(D, D, D), {CNA}, "6", ["E5 (None emits nothing)", "D2 (absent, not empty with provenance)"],
        "published_year missing emits nothing")

    case, _ = _base(6)
    _incomplete(case, 0)
    add("07", 6, ["profile=None", "case.completeness.unresolved=1"], case, None, [], "abstain", "unknown",
        _dir(U, U, U), {NSP, INC, CNA}, "2", ["E7"], "missing profile on an incomplete case")

    case, prof = _base(7)
    case["completeness"] = None
    add("08", 7, ["case.completeness=None"], case, prof, [], "moderate", "direct", _dir(D, D, D), {INC, CNA},
        "6+cap", ["E8 (None is incomplete)"], "completeness not established")

    case, prof = _base(8)
    prof["jurisdiction"] = [f"{case['jurisdiction']}-REGION"]
    add("09", 8, ["profile.jurisdiction=related via map (indirect)"], case, prof, [], "high", "direct",
        _dir(D, D, "indirect"), {CNA}, "6", ["E1 (indirect jurisdiction emits no code, never rates)"],
        "jurisdiction indirect emits nothing")

    case, prof = _base(9)
    prof["jurisdiction"] = sorted([case["jurisdiction"], _other_jur(case["jurisdiction"], 0)])
    add("10", 9, ["profile.jurisdiction=strict superset of case jurisdiction (partial)"], case, prof, [], "high",
        "direct", _dir(D, D, "partial"), {CNA}, "6", ["E2 partial", "E1 (no code, never rates)"],
        "jurisdiction partial emits nothing")

    case, prof = _base(10)
    case["conditions"] = []
    case["medications_and_doses"] = []
    add("11", 10, ["case.conditions absent", "case.medications_and_doses absent"], case, prof, [], "abstain",
        "unknown", _dir(U, U, D), {INS_POP, INS_INT, CNA}, "5", ["B3 (case side empty -> unknown)", "C1", "B1"],
        "both topical case sides empty")

    case, prof = _base(11)
    _incomplete(case, 1)
    idx = BANDS.index(case["age_group"])
    prof["population_age_groups"] = [b for b in BANDS if b in (case["age_group"], BANDS[(idx + 1) % 5])]
    add("12", 11, ["case.completeness.unresolved=2", "profile.population_age_groups strict superset"], case, prof,
        [], "moderate", "direct", _dir(P, D, D), {POP_PART, INC, CNA}, "6+cap",
        ["A2 cap only lowers", "B1"], "cap does not lower an already-moderate rating")

    case, prof = _base(12)
    _add_exclusion(case, prof, 0)
    prof["population_age_groups"] = [b for b in BANDS if b in (case["age_group"], BANDS[(BANDS.index(
        case["age_group"]) + 1) % 5])]
    add("13", 12, ["profile.exclusions+=case.allergies[0]", "profile.population_age_groups strict superset"],
        case, prof, [], "not_applicable", "direct", _dir(P, D, D), {EXCL, POP_PART, CNA}, "3",
        ["B1 (lower-rank triggers reported)", "E3"], "exclusion with a partial population")

    case, prof = _base(13)
    prof["interventions"] = ["syndrug_13", "synotherdrug_90"]
    add("14", 13, ["profile.interventions=strict superset of case drugs (partial)"], case, prof, [], "moderate",
        "direct", _dir(D, P, D), {INT_PART, CNA}, "6", ["E2 partial", "E1 O1-A rating"],
        "intervention partial path")
    return out


# --------------------------------------------------------------------------- build

def build() -> tuple[dict, dict]:
    term_map = related_term_map()
    pairs = _single_factor_strata() + _probes()
    adversarial = _adversarial()
    counts: dict[str, int] = {}
    for p in pairs:
        key = p["probe"] if p["stratum"] == "S10" else p["stratum"]
        key = f"S10-{key}" if p["stratum"] == "S10" else key
        counts[key] = counts.get(key, 0) + 1
    counts["S10"] = sum(v for k, v in counts.items() if k.startswith("S10-"))
    gold = {
        "dataset": DATASET_ID,
        "status": "CANDIDATE: built and constructibility-checked; NOT independently reviewed, NOT frozen",
        "contract": {"id": CONTRACT_ID, "sha256": CONTRACT_SHA256,
                     "lineage": ["0.1.0", "0.1.1", "0.1.2", "0.1.3", "0.1.4"], "evaluation_plan": EVAL_ID},
        "owner_choices": {
            "O1": "A: outcome not assessed; no target_outcomes; RC_OUTCOME_* reserved and never emitted; S4 withdrawn",
            "O2": {"N": N_YEARS, "reference_year": REFERENCE_YEAR, "old_iff": "published_year < 2016",
                   "published_year_none": "emits nothing"},
        },
        "rule_version": "0.1",
        "minimum_pairs": 355,
        "total_pairs": len(pairs),
        "counts_per_stratum": dict(sorted(counts.items())),
        "adversarial_count": len(adversarial),
        "adversarial_counted_in_minimum": False,
        "related_terms": {"file": MAP_NAME, "map_id": term_map["map_id"],
                          "sha256": hashlib.sha256(canonical_bytes(term_map)).hexdigest()},
        "author": AUTHOR,
        "note": ("Rule-conformance data for MAO-P3-APPLICABILITY@0.1.4 (implementation verification). It is NOT "
                 "clinical validation and supports no clinical calibration, accuracy or safety claim (A6). All "
                 "values are synthetic and fictional; no patient data, no names."),
        "conventions": {
            "case": "SafeSynthesisContext fields; tuples as JSON lists; an absent case field is its empty default "
                    "('' or []); completeness is a CompletenessReport field dict, or null",
            "profile": "StudyProfile attributes (0.1.0 s.2) as {value, provenance:'curated'}; null only in S7 "
                       "(and declared adversarial ADV-07); intentionally absent attributes listed in "
                       "absent_attributes and never present with an empty value",
            "medications_and_doses": "entries are bare synthetic drug names, so the drug name is the entry",
            "expected": "overall_applicability, relevance, population/intervention/jurisdiction directness "
                        "(no outcome_directness under O1-A), reason_codes = exact B1 set, sorted, CNA included",
            "winning_rank": "A2 rank that decides overall_applicability; '6+cap' = rating rule then the "
                            "RC_CASE_INCOMPLETE cap",
        },
        "pairs": pairs,
        "adversarial_pairs": adversarial,
    }
    return gold, term_map


def write(out_dir: Path) -> tuple[Path, Path]:
    gold, term_map = build()
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_path = out_dir / GOLD_NAME
    map_path = out_dir / MAP_NAME
    gold_path.write_bytes(canonical_bytes(gold))
    map_path.write_bytes(canonical_bytes(term_map))
    return gold_path, map_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    gold_path, map_path = write(args.out_dir)
    for path in (gold_path, map_path):
        print(f"{path}  sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
