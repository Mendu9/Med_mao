"""D2 constructibility check for the EV-3 gold (MAO-P3-APPLICABILITY@0.1.4 D2, C6 step 2).

It verifies the gold's SHAPE and its agreement with the contract's normative E11
table. It is not an engine: it never derives a rating or a code from a case or a
profile. The E11 table is copied below as data, keyed by stratum/probe.

Exit 0 when every check passes; exit 1 with one line per failure otherwise.

Usage:  python scripts/ev3/check_constructibility.py [--gold PATH] [--map PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mao.trust.classes import SafeSynthesisContext  # noqa: E402
from mao.trust.handoff.accounting import CompletenessReport  # noqa: E402
from mao.trust.handoff.extract import age_group_for  # noqa: E402

DEFAULT_GOLD = ROOT / "reports" / "p3" / "ev3" / "ev3_applicability_gold.json"
DEFAULT_MAP = ROOT / "reports" / "p3" / "ev3" / "related_terms.json"
CONTRACT_SHA256 = "12d44e203e83cef9e55bafacf227d0d22f8d7a0fd24e4ba8a9a748ef63fc1884"
CNA = "RC_CONTRADICTION_NOT_ASSESSED"

#: A4 closed list (0.1.1), unchanged by 0.1.2-0.1.4.
A4_CODES = frozenset({
    "RC_NO_STUDY_PROFILE", "RC_EXCLUDED_POPULATION", "RC_POPULATION_MISMATCH", "RC_INTERVENTION_MISMATCH",
    "RC_INSUFFICIENT_POPULATION", "RC_INSUFFICIENT_INTERVENTION", "RC_POPULATION_PARTIAL",
    "RC_INTERVENTION_PARTIAL", "RC_OUTCOME_PARTIAL", "RC_POPULATION_INDIRECT", "RC_INTERVENTION_INDIRECT",
    "RC_OUTCOME_INDIRECT", "RC_OUTCOME_UNKNOWN", "RC_OUTCOME_MISMATCH", "RC_JURISDICTION_DIFFERENT",
    "RC_OLD_EVIDENCE", "RC_CASE_INCOMPLETE", CNA,
})
#: Reserved under O1-A (E1): never emitted.
OUTCOME_CODES = frozenset(c for c in A4_CODES if c.startswith("RC_OUTCOME_"))

#: E11 normative table (O1-A): stratum or probe -> (rating, exact code set).
E11 = {
    "S0": ("high", {CNA}),
    "S1a": ("moderate", {"RC_POPULATION_PARTIAL", CNA}),
    "S1b": ("moderate", {"RC_POPULATION_PARTIAL", CNA}),
    "S2": ("not_applicable", {"RC_EXCLUDED_POPULATION", CNA}),
    "S3": ("not_applicable", {"RC_INTERVENTION_MISMATCH", CNA}),
    "S5": ("high", {"RC_JURISDICTION_DIFFERENT", CNA}),
    "S6": ("high", {"RC_OLD_EVIDENCE", CNA}),
    "S7": ("abstain", {"RC_NO_STUDY_PROFILE", CNA}),
    "S8a-P": ("abstain", {"RC_INSUFFICIENT_POPULATION", CNA}),
    "S8a-C": ("abstain", {"RC_INSUFFICIENT_POPULATION", CNA}),
    "S8b-P": ("abstain", {"RC_INSUFFICIENT_INTERVENTION", CNA}),
    "S8b-C": ("abstain", {"RC_INSUFFICIENT_INTERVENTION", CNA}),
    "S9": ("moderate", {"RC_CASE_INCOMPLETE", CNA}),
    "P1": ("not_applicable", {"RC_EXCLUDED_POPULATION", "RC_INSUFFICIENT_INTERVENTION", CNA}),
    "P2": ("not_applicable", {"RC_POPULATION_MISMATCH", "RC_INSUFFICIENT_INTERVENTION", CNA}),
    "P3": ("not_applicable", {"RC_POPULATION_MISMATCH", "RC_INTERVENTION_MISMATCH", CNA}),
    "P4": ("not_applicable", {"RC_EXCLUDED_POPULATION", "RC_POPULATION_MISMATCH", CNA}),
    "P5": ("moderate", {"RC_CASE_INCOMPLETE", "RC_JURISDICTION_DIFFERENT", CNA}),
    "P6": ("high", {"RC_JURISDICTION_DIFFERENT", "RC_OLD_EVIDENCE", CNA}),
}
MINIMUMS = {s: 25 for s in ("S0", "S1a", "S1b", "S2", "S3", "S5", "S6", "S7", "S9",
                            "S8a-P", "S8a-C", "S8b-P", "S8b-C")}
PROBE_MIN, S10_MIN, TOTAL_MIN = 5, 30, 355

PROFILE_ATTRS = frozenset({
    "population_age_groups", "population_sex", "conditions", "severity", "interventions", "doses",
    "comparators", "outcomes", "setting", "exclusions", "jurisdiction", "design", "published_year",
})
TUPLE_ATTRS = PROFILE_ATTRS - {"population_sex", "design", "published_year"}
#: E1 compared profile attributes.
E1_ATTRS = ("population_age_groups", "population_sex", "conditions", "interventions", "jurisdiction")
ALLOWED_ABSENT = {
    "S8a-P": {"population_age_groups", "population_sex", "conditions"},
    "S8b-P": {"interventions"},
    "P1": {"interventions"},
    "P2": {"interventions"},
}
CASE_TUPLE_FIELDS = ("conditions", "medications_and_doses", "allergies", "clinically_relevant_findings",
                     "imaging_findings", "risk_factors", "uncertainties", "provenance")
CASE_FIELDS = frozenset(CASE_TUPLE_FIELDS) | {"context_id", "clinical_question", "age_group", "sex_if_relevant",
                                               "vitals", "labs", "timeline_summary", "jurisdiction",
                                               "completeness"}
RATINGS = {"high", "moderate", "low", "not_applicable", "abstain"}
RELEVANCE = {"direct", "partial", "indirect", "none", "unknown"}
DIRECTNESS = {"direct", "partial", "indirect", "mismatch", "unknown"}
DIRECTNESS_KEYS = ("population_directness", "intervention_directness", "jurisdiction_directness")
BANDS = frozenset(age_group_for(a) for a in (0, 17, 18, 64, 65, 74, 75, 89, 90, 120))


def _key(pair: dict) -> str:
    return pair["probe"] if pair["stratum"] == "S10" else pair["stratum"]


def _build_case(case: dict) -> SafeSynthesisContext:
    fields = dict(case)
    report = fields.get("completeness")
    fields["completeness"] = None if report is None else CompletenessReport(
        **{**report, "unresolved_lines": tuple(report["unresolved_lines"])})
    for name in CASE_TUPLE_FIELDS:
        fields[name] = tuple(fields[name])
    return SafeSynthesisContext(**fields)


def _check_profile(pid: str, key: str, profile: dict, absent: list[str], adversarial: bool) -> list[str]:
    errs: list[str] = []
    unknown = set(profile) - PROFILE_ATTRS
    if unknown:
        errs.append(f"{pid}: profile has non-StudyProfile attributes {sorted(unknown)}")
    for name, attr in profile.items():
        if set(attr) != {"value", "provenance"}:
            errs.append(f"{pid}: profile.{name} is not {{value, provenance}}")
            continue
        prov = attr["provenance"]
        if prov != "curated" and not (isinstance(prov, str) and prov.startswith("registry:")):
            errs.append(f"{pid}: profile.{name} provenance {prov!r} not accepted in v0.1")
        if prov != "curated":
            errs.append(f"{pid}: profile.{name} provenance must be 'curated' for this synthetic set")
        value = attr["value"]
        if name in TUPLE_ATTRS:
            if not (isinstance(value, list) and value and all(isinstance(v, str) and v for v in value)):
                errs.append(f"{pid}: profile.{name} present but not a non-empty list of strings (D2)")
        elif name == "population_sex" and value not in ("any", "female", "male"):
            errs.append(f"{pid}: profile.population_sex {value!r} outside vocabulary")
        elif name == "design" and not (isinstance(value, str) and value):
            errs.append(f"{pid}: profile.design not a non-empty string")
        elif name == "published_year" and not (isinstance(value, int) and not isinstance(value, bool)):
            errs.append(f"{pid}: profile.published_year not an int")
    if "population_age_groups" in profile:
        bad = set(profile["population_age_groups"]["value"]) - BANDS
        if bad:
            errs.append(f"{pid}: profile age groups {sorted(bad)} outside the band vocabulary")
    if absent != sorted(absent) or len(set(absent)) != len(absent):
        errs.append(f"{pid}: absent_attributes not sorted/unique")
    missing = PROFILE_ATTRS - set(profile)
    if set(absent) != missing:
        errs.append(f"{pid}: absent_attributes {absent} != attributes missing from profile {sorted(missing)}")
    if not adversarial:
        allowed = ALLOWED_ABSENT.get(key, set())
        if len(absent) > 1 or not set(absent) <= allowed:
            errs.append(f"{pid}: stratum {key} may not omit {absent}")
        if key in ALLOWED_ABSENT and len(absent) != 1:
            errs.append(f"{pid}: stratum {key} must omit exactly one stated attribute")
        for name in E1_ATTRS:
            if name not in profile and name not in absent:
                errs.append(f"{pid}: E1 compared attribute {name} absent and not declared")
    return errs


def _check_case(pid: str, key: str, case: dict, adversarial: bool) -> list[str]:
    errs: list[str] = []
    if set(case) != CASE_FIELDS:
        errs.append(f"{pid}: case fields {sorted(set(case) ^ CASE_FIELDS)} differ from SafeSynthesisContext")
        return errs
    try:
        ctx = _build_case(case)
    except Exception as exc:  # constructibility is exactly the question
        return [f"{pid}: SafeSynthesisContext construction failed: {exc!r}"]
    if ctx.age_group and ctx.age_group not in BANDS:
        errs.append(f"{pid}: case age_group {ctx.age_group!r} outside the band vocabulary")
    if ctx.sex_if_relevant not in ("", "female", "male"):
        errs.append(f"{pid}: case sex {ctx.sex_if_relevant!r} outside vocabulary")
    if adversarial:
        return errs
    report = ctx.completeness
    if report is None:
        errs.append(f"{pid}: completeness None outside the adversarial list (E8: S9/P5 carry a report)")
        return errs
    incomplete = key in ("S9", "P5")
    if incomplete and not report.unresolved > 0:
        errs.append(f"{pid}: {key} needs a CompletenessReport with unresolved > 0 (E8)")
    if not incomplete and not report.complete:
        errs.append(f"{pid}: {key} must carry a complete report (E9 / base)")
    if report.unresolved != len(report.unresolved_lines):
        errs.append(f"{pid}: unresolved count and unresolved_lines disagree")
    empty = [f for f in ("age_group", "sex_if_relevant", "conditions", "medications_and_doses", "jurisdiction")
             if not case[f]]
    expected_empty = {"S8a-C": 1, "S8b-C": 1}.get(key, 0)
    if len(empty) != expected_empty:
        errs.append(f"{pid}: case compared fields empty {empty}; stratum {key} allows {expected_empty}")
    if key == "S8b-C" and empty != ["medications_and_doses"]:
        errs.append(f"{pid}: S8b-C must omit exactly medications_and_doses")
    if key == "S8a-C" and (len(empty) != 1 or empty[0] not in ("age_group", "sex_if_relevant", "conditions")):
        errs.append(f"{pid}: S8a-C must omit exactly one population field")
    return errs


def _check_expected(pid: str, key: str, pair: dict, adversarial: bool) -> list[str]:
    errs: list[str] = []
    exp = pair["expected"]
    allowed_keys = {"overall_applicability", "relevance", "reason_codes", *DIRECTNESS_KEYS}
    if set(exp) != allowed_keys:
        errs.append(f"{pid}: expected keys {sorted(set(exp) ^ allowed_keys)} wrong (no outcome_directness, O1-A)")
        return errs
    codes = exp["reason_codes"]
    if codes != sorted(set(codes)):
        errs.append(f"{pid}: reason_codes not a sorted set")
    if not set(codes) <= A4_CODES:
        errs.append(f"{pid}: codes outside A4 {sorted(set(codes) - A4_CODES)}")
    if set(codes) & OUTCOME_CODES:
        errs.append(f"{pid}: outcome codes emitted under O1-A")
    if CNA not in codes:
        errs.append(f"{pid}: CNA missing (A1)")
    if exp["overall_applicability"] not in RATINGS or exp["relevance"] not in RELEVANCE:
        errs.append(f"{pid}: rating/relevance outside vocabulary")
    for k in DIRECTNESS_KEYS:
        if exp[k] not in DIRECTNESS:
            errs.append(f"{pid}: {k} outside vocabulary")
    if key != "S0" and not adversarial and not (set(codes) - {CNA}):
        errs.append(f"{pid}: vacuous code set outside S0 (B2)")
    if not adversarial:
        rating, table_codes = E11[key]
        if exp["overall_applicability"] != rating or set(codes) != table_codes:
            errs.append(f"{pid}: expected disagrees with E11 row {key}: {rating} {sorted(table_codes)}")
    if pair["profile"] is None and (exp["relevance"] != "unknown"
                                    or any(exp[k] != "unknown" for k in DIRECTNESS_KEYS)):
        errs.append(f"{pid}: missing profile must have relevance and every directness unknown (C1)")
    return errs


def _related(term_map: dict) -> set[frozenset]:
    return {frozenset(p) for p in term_map["pairs"]}


def _check_unrelated(pid: str, key: str, pair: dict, related: set[frozenset], terms: set[str]) -> list[str]:
    """E12: S3, P2 and P3 mismatch values must be unrelated under the map."""
    if key not in ("S3", "P2", "P3"):
        return []
    errs: list[str] = []
    case, prof = pair["case"], pair["profile"]
    sides = [
        (set(case["medications_and_doses"]), set(prof.get("interventions", {}).get("value", []))),
        (set(case["conditions"]), set(prof["conditions"]["value"])),
        ({case["age_group"]}, set(prof["population_age_groups"]["value"])),
        ({case["sex_if_relevant"]}, {prof["population_sex"]["value"]}),
    ]
    for case_vals, prof_vals in sides:
        for a in case_vals:
            for b in prof_vals:
                if a != b and frozenset((a, b)) in related:
                    errs.append(f"{pid}: {a!r} and {b!r} are related under the map (E12)")
    for value in set(prof.get("interventions", {}).get("value", [])) | set(prof["conditions"]["value"]):
        if value.startswith(("synotherdrug_", "synmismatchcondition_")) and value in terms:
            errs.append(f"{pid}: mismatch value {value!r} appears in the related-term map")
    return errs


def check(gold: dict, term_map: dict) -> list[str]:
    errs: list[str] = []
    if gold.get("contract", {}).get("sha256") != CONTRACT_SHA256:
        errs.append("gold does not name the ratified contract sha256")
    if not gold.get("owner_choices", {}).get("O1", "").startswith("A"):
        errs.append("gold does not record O1-A")
    o2 = gold.get("owner_choices", {}).get("O2", {})
    if o2.get("N") != 10 or o2.get("reference_year") != 2026:
        errs.append("gold does not record O2 (N=10, reference_year=2026)")
    map_bytes = json.dumps(term_map, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                           allow_nan=False).encode("utf-8")
    if gold.get("related_terms", {}).get("sha256") != hashlib.sha256(map_bytes).hexdigest():
        errs.append("gold related_terms.sha256 does not match the related-term map")
    related = _related(term_map)
    terms = {t for p in term_map["pairs"] for t in p}
    seen: set[str] = set()
    counts: dict[str, int] = {}
    groups = [(p, False) for p in gold["pairs"]] + [(p, True) for p in gold["adversarial_pairs"]]
    for pair, adversarial in groups:
        pid = pair["id"]
        if pid in seen:
            errs.append(f"{pid}: duplicate id")
        seen.add(pid)
        key = "ADV" if adversarial else _key(pair)
        if adversarial and pair["stratum"] != "ADV":
            errs.append(f"{pid}: adversarial pair labelled with a counted stratum")
        if not adversarial and key not in E11:
            errs.append(f"{pid}: unknown stratum/probe {key}")
            continue
        if not adversarial:
            counts[key] = counts.get(key, 0) + 1
            n_changed = len(pair["changed_factors"])
            want = 0 if key == "S0" else (2 if pair["stratum"] == "S10" else 1)
            if n_changed != want:
                errs.append(f"{pid}: {n_changed} changed factors, construction rule needs {want} (B5/D1)")
        profile = pair["profile"]
        if profile is None:
            if not adversarial and key != "S7":
                errs.append(f"{pid}: profile None outside S7 (D2)")
            if pair["absent_attributes"]:
                errs.append(f"{pid}: absent_attributes on a None profile")
        else:
            if key == "S7":
                errs.append(f"{pid}: S7 must have profile None")
            errs += _check_profile(pid, key, profile, pair["absent_attributes"], adversarial)
        errs += _check_case(pid, key, pair["case"], adversarial)
        errs += _check_expected(pid, key, pair, adversarial)
        if not adversarial and profile is not None:
            errs += _check_unrelated(pid, key, pair, related, terms)
    for stratum, minimum in MINIMUMS.items():
        if counts.get(stratum, 0) < minimum:
            errs.append(f"count {stratum}={counts.get(stratum, 0)} < {minimum}")
    probes = {k: v for k, v in counts.items() if k.startswith("P")}
    for probe in ("P1", "P2", "P3", "P4", "P5", "P6"):
        if probes.get(probe, 0) < PROBE_MIN:
            errs.append(f"count {probe}={probes.get(probe, 0)} < {PROBE_MIN}")
    if sum(probes.values()) < S10_MIN:
        errs.append(f"S10 total {sum(probes.values())} < {S10_MIN}")
    if len(gold["pairs"]) < TOTAL_MIN:
        errs.append(f"total {len(gold['pairs'])} < {TOTAL_MIN}")
    if gold.get("adversarial_count") != len(gold["adversarial_pairs"]):
        errs.append("adversarial_count disagrees with the adversarial list")
    if gold.get("total_pairs") != len(gold["pairs"]):
        errs.append("total_pairs disagrees with the pair list")
    return errs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    args = parser.parse_args(argv)
    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    term_map = json.loads(args.map.read_text(encoding="utf-8"))
    errs = check(gold, term_map)
    if errs:
        for e in errs:
            print(f"FAIL {e}")
        print(f"constructibility: FAILED ({len(errs)} problem(s))")
        return 1
    print(f"constructibility: OK ({len(gold['pairs'])} counted pairs, "
          f"{len(gold['adversarial_pairs'])} adversarial)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
