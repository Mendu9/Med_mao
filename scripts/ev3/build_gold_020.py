"""Build the EV-3 synthetic applicability gold `ev3-applicability@0.2.0` (candidate, not frozen).

Authority: MAO-P3-APPLICABILITY@0.2.0 (ratified 2026-10-29) and MAO-P3-EVAL@0.2.1 (successor of 0.2.0), with the owner
ruling reports/p3/OWNER_RULING_P3_APPLICABILITY_0_2_0.md (C-pop).

This module is a GOLD AUTHOR, not an engine. Expected values are written literally per stratum and per
probe from the eval s.2 table and contract s.7-s.11; nothing here rates a pair from its inputs. It reads
the frozen ev3-applicability@0.1.0 gold and its related-term map (both sha256-pinned, read-only) and writes:

* ev3_applicability_gold.json      counted pairs (migrated + new S11/S12) and the 14 migrated ADV pairs
* related_terms_rule_0_2.json      contract s.5: the 0.1.0 map with F0 applied to every term
* ev3_adversarial_probes.json      eval 0.2.1 s.5 families A, B, B2, C, D, E, F, U, G

Deterministic: no randomness, no clock. Output is canonical JSON (UTF-8, sort_keys=True,
separators (",", ":"), allow_nan=False).

Usage:  python scripts/ev3/build_gold_020.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = ROOT / "reports" / "p3" / "ev3"
DEFAULT_OUT_DIR = ROOT / "reports" / "p3" / "ev3_0_2_0"
BASE_GOLD_PATH = BASE_DIR / "ev3_applicability_gold.json"
BASE_MAP_PATH = BASE_DIR / "related_terms.json"
GOLD_NAME = "ev3_applicability_gold.json"
MAP_NAME = "related_terms_rule_0_2.json"
PROBES_NAME = "ev3_adversarial_probes.json"

DATASET_ID = "ev3-applicability@0.2.0"
CONTRACT_ID = "MAO-P3-APPLICABILITY@0.2.0"
CONTRACT_SHA256 = "67d4beef6422ff60f2fbfd1e6aa27942a97a84b18e6a5be200ae5dcf3c4fc67f"
EVAL_ID = "MAO-P3-EVAL@0.2.1"
EVAL_SHA256 = "42568fd1c71702fd6b81ba29d1438a786de465c64a169c362da51d4ba64a77cc"
EVAL_PREDECESSOR = {"id": "MAO-P3-EVAL@0.2.0",
                    "sha256": "d5c489e7c135e9811819be3c90812e2a9c1e6e43ef81a4e7bb9339ca6ee6a349"}
BASE_DATASET_ID = "ev3-applicability@0.1.0"
BASE_GOLD_SHA256 = "10526ac7d680048a82521726e4ba3baed3c3a8ca1da557d066c9cff4517ba932"
BASE_MAP_SHA256 = "93cc072b69ca0aa2c546af59223eaf23282577fbad32c23842b797b67c6997e6"
MAP_ID = "related-terms@rule-0.2"
RULE_VERSION = "0.2.0"
#: eval 0.2.1 s.5 G (C5): closed-vocabulary values, searched on every surface except the traceback.
CLOSED_VOCABULARY = frozenset({"under_18", "adult", "older_adult_65_74", "older_adult_75_89", "90_or_over",
                               "female", "male", "any"})
SURFACES = ["serialized output", "repr", "str", "typed-error text", "captured log records",
            "formatted traceback of an induced engine error"]
#: eval 0.2.0 -> 0.2.1 code renames (s.4): reserved 0.1.x code -> its 0.2.0 replacement.
RENAMES = {"RC_INTERVENTION_MISMATCH": ("RC_INTENT_MISALIGNED",),
           "RC_INSUFFICIENT_INTERVENTION": ("RC_STUDY_INTERVENTION_ABSENT", "RC_INTENT_ABSENT"),
           "RC_INTERVENTION_PARTIAL": ("RC_INTENT_PARTIAL",),
           "RC_INTERVENTION_INDIRECT": ("RC_INTENT_INDIRECT",)}
AUTHOR = "independent EV-3 0.2.0 gold author (subagent; no engine seen or written)"

LABELS = [
    "MAO-P3-APPLICABILITY@0.2.0 rule conformance only; not clinically validated",
    "Not a treatment recommendation, treatment-suitability rating or safety assessment",
    "Medication exposure, interactions and contraindications are not assessed; allergies are checked only for an "
    "exact match between a recorded allergy and the research intent",
    "patient_applicability describes study-population fit only and carries no intervention meaning",
]
UNC_BASE = ["medication_exposure:not_assessed", "safety:not_assessed"]
UNC_EXCL = "exclusions_assessed_on:allergies,conditions"

CNA = "RC_CONTRADICTION_NOT_ASSESSED"
NSP = "RC_NO_STUDY_PROFILE"
EXCL = "RC_EXCLUDED_POPULATION"
POP_MIS = "RC_POPULATION_MISMATCH"
INS_POP = "RC_INSUFFICIENT_POPULATION"
COND_UN = "RC_CONDITIONS_UNMATCHED"
POP_PART = "RC_POPULATION_PARTIAL"
POP_IND = "RC_POPULATION_INDIRECT"
INT_ABS = "RC_INTENT_ABSENT"
SIA = "RC_STUDY_INTERVENTION_ABSENT"
INT_PART = "RC_INTENT_PARTIAL"
INT_IND = "RC_INTENT_INDIRECT"
INT_MIS = "RC_INTENT_MISALIGNED"
ALLERGY = "RC_INTENT_MATCHES_RECORDED_ALLERGY"
JUR = "RC_JURISDICTION_DIFFERENT"
OLD = "RC_OLD_EVIDENCE"
INC = "RC_CASE_INCOMPLETE"

BANDS = ("under_18", "adult", "older_adult_65_74", "older_adult_75_89", "90_or_over")
NON_ALLERGY_FACT_FIELDS = ("risk_factors", "clinically_relevant_findings", "imaging_findings")
CASE_PROV_FIELDS = ("age_group", "sex_if_relevant", "conditions", "medications_and_doses", "allergies",
                    "clinically_relevant_findings", "imaging_findings", "risk_factors", "jurisdiction")

# 0.1.0 pair ids that eval s.4 requires to be rebuilt (28 counted pairs).
S2_ALLERGY_IDS = tuple(f"S2-{j:02d}" for j in (0, 4, 8, 12, 16, 20, 24))
S2_REBUILD_IDS = tuple(f"S2-{j:02d}" for j in range(25) if f"S2-{j:02d}" not in S2_ALLERGY_IDS)
P1_REBUILD_IDS = tuple(f"S10-P1-{j:02d}" for j in (1, 2, 3, 5))
P2_REBUILD_IDS = ("S10-P2-02", "S10-P2-05")
P3_REBUILD_IDS = ("S10-P3-02", "S10-P3-05")
P4_EXCL_REBUILD_IDS = ("S10-P4-01", "S10-P4-03")
P4_FULL_REBUILD_IDS = ("S10-P4-02", "S10-P4-05")
REBUILD_IDS = (S2_REBUILD_IDS + P1_REBUILD_IDS + P2_REBUILD_IDS + P3_REBUILD_IDS + P4_EXCL_REBUILD_IDS
               + P4_FULL_REBUILD_IDS)
#: rebuilt conditions-mismatch pairs: which closed-vocabulary mismatch replaces it (02 -> age, 05 -> sex)
MISMATCH_KIND = {"S10-P2-02": "age", "S10-P2-05": "sex", "S10-P3-02": "age", "S10-P3-05": "sex",
                 "S10-P4-02": "age", "S10-P4-05": "sex"}

INPUT_FAMILIES = ("A", "B", "B2", "C", "D", "E", "F", "U")
SPEC_FAMILIES = ("G",)

S11_VARIANTS = ("absent", "unrelated_drug", "study_drug_plus_unrelated", "planned_line", "stopped_line",
                "declined_line", "narrative_with_dose", "unsupported_separator_bracket",
                "n_equal_to_different_intervention")
S11_PER_VARIANT = 3
S12_VARIANTS = ("exact", "upper_case", "title_case", "surrounding_whitespace", "mixed_case_tab_newline")


def canonical_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def f0(x: str) -> str:
    """Contract s.4 N(x): NFC(casefold(NFC(x))), then str.split() rejoined with single spaces."""
    s = unicodedata.normalize("NFC", unicodedata.normalize("NFC", x).casefold())
    return " ".join(s.split())


def _load_pinned(path: Path, want: str) -> dict:
    raw = path.read_bytes()
    if sha256(raw) != want:
        raise SystemExit(f"{path} sha256 differs from the pinned {want}; refusing to build")
    return json.loads(raw.decode("utf-8"))


# --------------------------------------------------------------------------- map

def related_term_map(base_map: dict) -> dict:
    """Contract s.5: the 0.1.0 map with F0 applied to every term, nothing added or removed."""
    pairs = sorted(sorted([f0(a), f0(b)]) for a, b in base_map["pairs"])
    return {
        "map_id": MAP_ID,
        "rule_version": "0.2",
        "contract": CONTRACT_ID,
        "normalisation": "F0 (contract s.4) applied to every term of the 0.1.0 map",
        "source": {"map_id": base_map["map_id"], "sha256": BASE_MAP_SHA256},
        "semantics": "symmetric, non-transitive, never reflexive; R(a, b) iff {a, b} is listed",
        "synthetic": True,
        "pairs": pairs,
    }


# --------------------------------------------------------------------------- expected

def _expected(ref: str, qa: str, pa: str, oa: str, rel: str, pop: str, jur: str, codes: set[str],
              profile_present: bool, has_exclusions: bool = True) -> dict:
    assert CNA in codes
    unc = list(UNC_BASE) + ([UNC_EXCL] if profile_present and has_exclusions else [])
    return {
        "evidence_ref": ref,
        "question_alignment": qa,
        "patient_applicability": pa,
        "overall_applicability": oa,
        "relevance": rel,
        "population_directness": pop,
        "jurisdiction_directness": jur,
        "reason_codes": sorted(codes),
        "uncertainty": sorted(unc),
        "labels": list(LABELS),
        "rule_version": RULE_VERSION,
    }


#: eval s.2 table, literal: key -> (alignment, patient, overall, codes, population, jurisdiction,
#: overall rank, patient rank, rule refs). Relevance is per pair (eval s.2 note + contract s.9).
STRATA = {
    "S0": ("aligned", "high", "high", {CNA}, "direct", "direct", "7", "P6", ["s.7 rule 2", "s.8 aligned", "s.10 rank 7"]),
    "S1a": ("aligned", "moderate", "moderate", {POP_PART, CNA}, "partial", "direct", "7", "P6",
            ["s.7 rule 3 (S strict subset of C)", "s.10 rank 7 worse-of", "s.11 RC_POPULATION_PARTIAL"]),
    "S1b": ("aligned", "moderate", "moderate", {POP_PART, CNA}, "partial", "direct", "7", "P6",
            ["s.7 rule 3 (C strict subset of S)", "s.10 rank 7 worse-of"]),
    "S2": ("aligned", "not_applicable", "not_applicable", {EXCL, CNA}, "direct", "direct", "3", "P3",
           ["s.6 allergies-typed exclusion matches by equality", "s.10 rank 3 / P3", "s.6 no directness change"]),
    "S3": ("misaligned", "high", "abstain", {INT_MIS, CNA}, "direct", "direct", "6", "P6",
           ["s.8 rule 5 -> misaligned", "s.10 rank 6 (misaligned never decisive)", "s.10 P6 has no intervention input"]),
    "S5": ("aligned", "high", "high", {JUR, CNA}, "direct", "mismatch", "7", "P6",
           ["s.7 jurisdiction mismatch emits RC_JURISDICTION_DIFFERENT, never rates"]),
    "S6": ("aligned", "high", "high", {OLD, CNA}, "direct", "direct", "7", "P6",
           ["s.7 old evidence: published_year < 2016, never rates"]),
    "S7": ("unknown", "abstain", "abstain", {NSP, CNA}, "unknown", "unknown", "2", "P2",
           ["s.10 rank 2 / P2", "s.11 rank-2 exact set", "s.11 uncertainty without exclusions"]),
    "S8a-P": ("aligned", "abstain", "abstain", {INS_POP, CNA}, "unknown", "direct", "6", "P5",
              ["s.7 rule 1 (profile side absent)", "s.11 RC_INSUFFICIENT_POPULATION", "s.10 rank 6 / P5"]),
    "S8a-C": ("aligned", "abstain", "abstain", {INS_POP, CNA}, "unknown", "direct", "6", "P5",
              ["s.7 rule 1 (case side empty)", "s.11 RC_INSUFFICIENT_POPULATION", "s.10 rank 6 / P5"]),
    "S8b-P": ("unknown", "high", "abstain", {SIA, CNA}, "direct", "direct", "6", "P6",
              ["s.8 unknown: profile lacks interventions", "s.10 rank 6", "s.9 rule 1 relevance unknown"]),
    "S8b-I": ("unknown", "high", "abstain", {INT_ABS, CNA}, "direct", "direct", "6", "P6",
              ["s.8 unknown: no intent", "s.10 rank 6", "s.9 rule 3 (intent side empty)"]),
    "S9": ("aligned", "moderate", "moderate", {INC, CNA}, "direct", "direct", "7+cap", "P6+cap",
           ["s.10 cap: unresolved > 0 lowers high to moderate at P6 and rank 7"]),
    "P1": ("unknown", "not_applicable", "not_applicable", {EXCL, SIA, CNA}, "direct", "direct", "3", "P3",
           ["s.10 rank 3 over rank 6", "s.11 every trigger reported"]),
    "P2": ("unknown", "not_applicable", "not_applicable", {POP_MIS, SIA, CNA}, "mismatch", "direct", "4", "P4",
           ["s.7 age/sex mismatch is decisive", "s.10 rank 4 over rank 6", "s.11 no RC_INSUFFICIENT_POPULATION with mismatch"]),
    "P3": ("misaligned", "not_applicable", "not_applicable", {POP_MIS, INT_MIS, CNA}, "mismatch", "direct", "4", "P4",
           ["s.10 rank 4 over rank 6", "s.8 misaligned reported"]),
    "P4": ("aligned", "not_applicable", "not_applicable", {EXCL, POP_MIS, CNA}, "mismatch", "direct", "3", "P3",
           ["s.10 rank 3 over rank 4", "s.11 every trigger reported"]),
    "P5": ("aligned", "moderate", "moderate", {INC, JUR, CNA}, "direct", "mismatch", "7+cap", "P6+cap",
           ["s.10 cap", "s.7 jurisdiction never rates"]),
    "P6": ("aligned", "high", "high", {JUR, OLD, CNA}, "direct", "mismatch", "7", "P6",
           ["s.7 jurisdiction and old evidence never rate"]),
    "S11": ("aligned", "high", "high", {CNA}, "direct", "direct", "7", "P6",
            ["s.2 I1 medications_and_doses is never read", "eval s.2.1 every field equals S0"]),
    "S12": ("aligned", "high", "abstain", {ALLERGY, CNA}, "direct", "direct", "5", "P6",
            ["s.10 rank 5 recorded-allergy rule (F0 equality)", "s.10 P6 has no intervention input (L4)"]),
}


def _relevance(key: str, pair: dict) -> str:
    """Contract s.9 per stratum, written literally (eval s.2: S0-S2, S5-S6, S9, S11, S12 direct)."""
    if key in ("S7", "S8b-P", "P1", "P2"):
        return "unknown"  # rule 1: no profile, or the profile lacks interventions
    if key == "S8a-P":
        return "unknown" if "conditions" in pair["absent_attributes"] else "direct"
    if key == "S8a-C":
        return "partial" if not pair["case"]["conditions"] else "direct"  # rule 3, intervention side exact
    if key == "S8b-I":
        return "partial"  # rule 3: intent side empty, conditions side exact
    if key in ("S3", "P3"):
        return "partial"  # rule 5: conditions exact, intervention side `no`
    return "direct"


# --------------------------------------------------------------------------- migration helpers

def _key(pair: dict) -> str:
    return pair["probe"] if pair["stratum"] == "S10" else pair["stratum"]


def _intent_from_case(case: dict) -> dict | None:
    """Eval s.4 migration rule: the pair's OWN case medication names, or None when it has none."""
    meds = case["medications_and_doses"]
    return None if not meds else {"interventions": list(meds), "provenance": "caller_structured"}


def _type_exclusions(terms: list[str], case: dict) -> list[list[str]]:
    """Eval s.4: allergies-typed when N-equal to a case allergy, otherwise conditions-typed."""
    allergies = {f0(a) for a in case["allergies"]}
    return [["allergies", t] if f0(t) in allergies else ["conditions", t] for t in terms]


def _set_exclusions(profile: dict, entries: list[list[str]]) -> None:
    profile["exclusions"] = {"value": entries, "provenance": "curated"}


def _allergy_rebuild(case: dict, profile: dict) -> str:
    """Eval s.4 rebuild: keep the base placeholder, drop the 0.1.0 non-allergy term, add an allergies-typed
    exclusion N-equal to the base case allergy."""
    old_terms = profile["exclusions"]["value"]
    placeholder = [t for t in old_terms if t.startswith("synexclusion_unmatched_")]
    dropped = [t for t in old_terms if not t.startswith("synexclusion_unmatched_")]
    assert len(placeholder) == 1 and len(dropped) == 1
    assert any(dropped[0] in case[f] for f in NON_ALLERGY_FACT_FIELDS), dropped
    allergen = case["allergies"][0]
    _set_exclusions(profile, [["conditions", placeholder[0]], ["allergies", allergen]])
    return f"rebuilt: dropped 0.1.0 non-allergy exclusion term; added ('allergies', case.allergies[0])"


def _closed_vocab_mismatch(case: dict, profile: dict, kind: str) -> str:
    """Replace a 0.1.0 conditions mismatch: restore base conditions, then mismatch age or sex (s.7)."""
    profile["conditions"] = {"value": list(case["conditions"]), "provenance": "curated"}
    if kind == "age":
        idx = BANDS.index(case["age_group"])
        profile["population_age_groups"] = {"value": [BANDS[(idx + 2) % len(BANDS)]], "provenance": "curated"}
        return "rebuilt: profile.conditions restored to base; profile.population_age_groups=disjoint band (mismatch)"
    sex = "male" if case["sex_if_relevant"] == "female" else "female"
    profile["population_sex"] = {"value": sex, "provenance": "curated"}
    return "rebuilt: profile.conditions restored to base; profile.population_sex=opposite of case sex (mismatch)"


def _factor_labels(key: str, pair: dict, base: dict) -> list[str]:
    """0.2.0 descriptions of the changed factor(s), read from the pair against its S0 base."""
    case, prof, bcase, bprof = pair["case"], pair["profile"], base["case"], base["profile"]
    out: list[str] = []
    if key == "S0":
        return out
    if key in ("S2", "P1", "P4"):
        out.append("profile.exclusions+=('allergies', case.allergies[0])")
    if key in ("S3", "P3"):
        out.append("profile.interventions=unrelated NAME (intent unchanged): misaligned")
    if key in ("P2", "P3", "P4"):
        if prof["population_age_groups"]["value"] != bprof["population_age_groups"]["value"]:
            out.append("profile.population_age_groups=disjoint band (age mismatch)")
        else:
            out.append("profile.population_sex=opposite of case sex (sex mismatch)")
    if key in ("P1", "P2", "S8b-P"):
        out.append("profile.interventions absent")
    if key == "S1a":
        out.append("profile.conditions=strict subset of case conditions")
    if key == "S1b":
        out.append("profile.population_age_groups=strict superset of the case band")
    if key in ("S5", "P5", "P6"):
        side = "case" if case["jurisdiction"] != bcase["jurisdiction"] else "profile"
        out.append(f"{side}.jurisdiction=different, unrelated (mismatch)")
    if key in ("S6", "P6"):
        out.append(f"profile.published_year={prof['published_year']['value']} (< 2016)")
    if key in ("S9", "P5"):
        out.append(f"case.completeness.unresolved={case['completeness']['unresolved']} (no compared field unresolved)")
    if key == "S7":
        out.append("profile=None")
    if key == "S8a-P":
        out.append(f"profile.{pair['absent_attributes'][0]} absent")
    if key == "S8a-C":
        empty = [f for f in ("age_group", "sex_if_relevant", "conditions") if not case[f]]
        out.append(f"case.{empty[0]} absent")
    if key == "S8b-I":
        out.append("intent=None (0.1.0 case has no medications; medications are not read)")
    return out


def _record(pid: str, stratum: str, probe: str | None, base_id: str, changed: list[str], case: dict,
            profile: dict | None, absent: list[str], intent: dict | None, key: str, rel: str,
            prov: dict, extra: dict | None = None) -> dict:
    qa, pa, oa, codes, pop, jur, rank, prank, refs = STRATA[key]
    ref = f"ev3-ref-{pid}"
    rec = {
        "id": pid,
        "stratum": stratum,
        "probe": probe,
        "base_id": base_id,
        "changed_factors": changed,
        "case": case,
        "evidence_ref": ref,
        "profile": profile,
        "absent_attributes": sorted(absent),
        "intent": intent,
        "expected": _expected(ref, qa, pa, oa, rel, pop, jur, codes, profile is not None),
        "winning_rank": {"overall": rank, "patient": prank},
        "rule_refs": list(refs),
        "record_provenance": prov,
    }
    if extra:
        rec.update(extra)
    return rec


def _migrate_counted(old: dict, bases: dict[str, dict]) -> list[dict]:
    out: list[dict] = []
    for op in old["pairs"]:
        oid = op["id"]
        okey = _key(op)
        case = copy.deepcopy(op["case"])
        profile = copy.deepcopy(op["profile"])
        notes: list[str] = []
        if oid in REBUILD_IDS:
            action = "rebuilt"
            if oid in S2_REBUILD_IDS + P1_REBUILD_IDS + P4_EXCL_REBUILD_IDS + P4_FULL_REBUILD_IDS:
                notes.append(_allergy_rebuild(case, profile))
            else:
                _set_exclusions(profile, _type_exclusions(profile["exclusions"]["value"], case))
            if oid in MISMATCH_KIND:
                notes.append(_closed_vocab_mismatch(case, profile, MISMATCH_KIND[oid]))
        else:
            action = "carried"
            if profile is not None:
                _set_exclusions(profile, _type_exclusions(profile["exclusions"]["value"], case))
        key = "S8b-I" if okey == "S8b-C" else okey
        stratum = "S8b-I" if okey == "S8b-C" else op["stratum"]
        pid = oid.replace("S8b-C-", "S8b-I-")
        if okey == "S8b-C":
            notes.append("0.1.0 S8b-C carried as S8b-I (eval s.4)")
        intent = _intent_from_case(case)
        prov = {"source_id": oid, "action": action, "stratum": key, "notes": notes}
        rec = _record(pid, stratum, op["probe"], op["base_id"], [], case, profile, op["absent_attributes"],
                      intent, key, "", prov,
                      extra={k: op[k] for k in ("c3_unresolved_segments_are_compared_fields",) if k in op})
        rec["changed_factors"] = _factor_labels(key, rec, bases[op["base_id"]])
        rec["expected"]["relevance"] = _relevance(key, rec)
        out.append(rec)
    return out


# --------------------------------------------------------------------------- new strata

def _s11_meds(variant: str, i: int, j: int) -> list[str]:
    drug, other = f"syndrug_{i:02d}", f"synunrelateddrug_{j:02d}"
    return {
        "absent": [],
        "unrelated_drug": [other],
        "study_drug_plus_unrelated": [drug, other],
        "planned_line": [f"planned: start {drug} 5 mg od next week"],
        "stopped_line": [f"stopped: {drug} 5 mg od, discontinued"],
        "declined_line": [f"declined: patient declined {drug}"],
        "narrative_with_dose": [f"patient reports taking {drug} 10 mg daily"],
        "unsupported_separator_bracket": [f"{drug} 5 mg (with {other}) / {drug}+{other}"],
        # eval 0.2.1 s.2.1 (C6): N-equal, with case and whitespace variation, to the profile intervention of
        # another S0 base, syndrug_{(NN+1) mod 25}; R lists only syndrug_NN / syndrug_NN_analogue, so it is
        # unrelated to this base's syndrug_NN (the checker verifies this against the map).
        "n_equal_to_different_intervention": [f"  SynDrug_{(i + 1) % 25:02d}\t"],
    }[variant]


def _new_s11(bases: dict[str, dict]) -> list[dict]:
    out: list[dict] = []
    for j in range(len(S11_VARIANTS) * S11_PER_VARIANT):
        variant = S11_VARIANTS[j % len(S11_VARIANTS)]
        i = (j + 19) % 25
        base = bases[f"S0-{i:02d}"]
        case = copy.deepcopy(base["case"])
        case["medications_and_doses"] = _s11_meds(variant, i, j)
        prov = {"source_id": "new", "action": "new", "stratum": "S11", "variant": variant,
                "notes": ["S0 base with ONLY medications_and_doses varied; completeness, case provenance, "
                          "profile and intent held identical to the base (owner ruling s.3)"]}
        pid = f"S11-{j:02d}"
        out.append(_record(pid, "S11", None, base["id"], [f"case.medications_and_doses={variant}"], case,
                           copy.deepcopy(base["profile"]), [], copy.deepcopy(base["intent"]), "S11", "direct",
                           prov))
    return out


def _s12_allergy(variant: str, drug: str) -> str:
    return {
        "exact": drug,
        "upper_case": drug.upper(),
        "title_case": drug.capitalize(),
        "surrounding_whitespace": f"  {drug} ",
        "mixed_case_tab_newline": f"\t{drug[:3].upper()}{drug[3:]}\n",
    }[variant]


def _new_s12(bases: dict[str, dict]) -> list[dict]:
    out: list[dict] = []
    for j in range(25):
        variant = S12_VARIANTS[j % len(S12_VARIANTS)]
        i = (j + 20) % 25
        base = bases[f"S0-{i:02d}"]
        case = copy.deepcopy(base["case"])
        intent_value = base["intent"]["interventions"][0]
        case["allergies"] = case["allergies"] + [_s12_allergy(variant, intent_value)]
        prov = {"source_id": "new", "action": "new", "stratum": "S12", "variant": variant,
                "notes": ["S0 base with one case allergies value N-equal to the intent; no exclusion on it"]}
        pid = f"S12-{j:02d}"
        out.append(_record(pid, "S12", None, base["id"],
                           [f"case.allergies+=intent value ({variant})"], case, copy.deepcopy(base["profile"]), [],
                           copy.deepcopy(base["intent"]), "S12", "direct", prov))
    return out


# --------------------------------------------------------------------------- ADV migration

#: Literal 0.2.0 expectations for the 14 migrated ADV pairs (eval s.4 + contract s.7-s.11):
#: id -> (alignment, patient, overall, relevance, population, jurisdiction, codes, overall rank, rationale)
ADV_EXPECTED = {
    "ADV-01": ("indirect", "high", "low", "partial", "direct", "direct", {INT_IND, CNA}, "7",
               "intent related to the study intervention only through R: indirect -> low (s.8, s.10 rank 7)"),
    "ADV-02": ("aligned", "low", "low", "partial", "indirect", "direct", {POP_IND, CNA}, "7",
               "every condition accounted for only through R: population indirect -> low (s.7 rule 4)"),
    "ADV-03": ("aligned", "abstain", "abstain", "direct", "unknown", "direct", {COND_UN, CNA}, "6",
               "conditions overlap without containment: mismatch recorded as unmatched, non-decisive (s.7 C-pop)"),
    "ADV-04": ("aligned", "high", "high", "direct", "direct", "direct", {CNA}, "7",
               "study sex any against an absent case sex is direct (s.7 rule 0)"),
    "ADV-05": ("aligned", "high", "high", "direct", "direct", "direct", {CNA}, "7",
               "published_year 2016 is the boundary and is not old (s.7)"),
    "ADV-06": ("aligned", "high", "high", "direct", "direct", "direct", {CNA}, "7",
               "published_year absent emits nothing (s.7)"),
    "ADV-07": ("unknown", "abstain", "abstain", "unknown", "unknown", "unknown", {NSP, INC, CNA}, "2",
               "no profile on an incomplete case: rank-2 exact set plus RC_CASE_INCOMPLETE (s.11)"),
    "ADV-08": ("aligned", "moderate", "moderate", "direct", "direct", "direct", {INC, CNA}, "7+cap",
               "completeness None is incomplete; cap lowers high to moderate (s.10)"),
    "ADV-09": ("aligned", "high", "high", "direct", "direct", "indirect", {CNA}, "7",
               "jurisdiction related through the F0-stored R: indirect, no code (s.5, s.7)"),
    "ADV-10": ("aligned", "high", "high", "direct", "direct", "partial", {CNA}, "7",
               "jurisdiction strict containment: partial, no code (s.7)"),
    "ADV-11": ("unknown", "abstain", "abstain", "unknown", "unknown", "direct", {INS_POP, INT_ABS, CNA}, "6",
               "case conditions empty and no intent: both relevance sides empty (s.9 rule 2)"),
    "ADV-12": ("aligned", "moderate", "moderate", "direct", "partial", "direct", {POP_PART, INC, CNA}, "7+cap",
               "the cap only lowers: an already-moderate rating stays moderate (s.10)"),
    "ADV-13": ("aligned", "not_applicable", "not_applicable", "direct", "partial", "direct", {EXCL, POP_PART, CNA},
               "3", "exclusion with a partial population: lower-rank triggers still reported (s.11)"),
    "ADV-14": ("partial", "high", "moderate", "direct", "direct", "direct", {INT_PART, CNA}, "7",
               "intent a strict subset of the study interventions: partial -> moderate (s.8)"),
}


def _migrate_adversarial(old: dict) -> list[dict]:
    out: list[dict] = []
    for op in old["adversarial_pairs"]:
        pid = op["id"]
        case = copy.deepcopy(op["case"])
        profile = copy.deepcopy(op["profile"])
        if profile is not None:
            _set_exclusions(profile, _type_exclusions(profile["exclusions"]["value"], case))
        qa, pa, oa, rel, pop, jur, codes, rank, why = ADV_EXPECTED[pid]
        ref = f"ev3-ref-{pid}"
        out.append({
            "id": pid,
            "stratum": "ADV",
            "probe": None,
            "base_id": op["base_id"],
            "changed_factors": list(op["changed_factors"]),
            "case": case,
            "evidence_ref": ref,
            "profile": profile,
            "absent_attributes": list(op["absent_attributes"]),
            "intent": _intent_from_case(case),
            "expected": _expected(ref, qa, pa, oa, rel, pop, jur, codes, profile is not None),
            "winning_rank": {"overall": rank},
            "adversarial_rationale": why,
            "record_provenance": {"source_id": pid, "action": "carried", "stratum": "ADV",
                                  "notes": ["exclusions typed per eval s.4; intent = own case medications"]},
        })
    return out


# --------------------------------------------------------------------------- probes (eval s.5)

def _probe_case(**over) -> dict:
    case = {
        "context_id": "syncase_ctx_probe",
        "clinical_question": "syncase_question_probe",
        "age_group": "adult",
        "sex_if_relevant": "female",
        "conditions": ["syncase_cond_alpha", "syncase_cond_beta"],
        "medications_and_doses": [],
        "allergies": ["syncase_allergen_one"],
        "vitals": {},
        "labs": {},
        "clinically_relevant_findings": ["syncase_finding_one"],
        "imaging_findings": ["syncase_imaging_one"],
        "timeline_summary": "",
        "risk_factors": ["syncase_risk_one"],
        "jurisdiction": "syncase_jur_one",
        "uncertainties": [],
        "completeness": {"carried": 9, "unresolved": 0, "identifiers_removed": 0, "structural": 0,
                         "unresolved_lines": []},
    }
    case.update(over)
    case["provenance"] = sorted(k for k in CASE_PROV_FIELDS if case[k])
    return case


def _probe_profile(drop: tuple[str, ...] = (), **over) -> dict:
    raw = {
        "population_age_groups": ["adult"],
        "population_sex": "female",
        "conditions": ["syncase_cond_alpha", "syncase_cond_beta"],
        "severity": ["synstudy_severity_moderate"],
        "interventions": ["synintent_base"],
        "doses": ["synstudy_dose_standard"],
        "comparators": ["synstudy_comparator_placebo"],
        "outcomes": ["synstudy_outcome_one"],
        "setting": ["synstudy_setting_outpatient"],
        "exclusions": [["conditions", "synstudy_exclusion_unmatched"]],
        "jurisdiction": ["syncase_jur_one"],
        "design": "randomized_controlled_trial",
        "published_year": 2020,
    }
    raw.update(over)
    return {k: {"value": v, "provenance": "curated"} for k, v in sorted(raw.items()) if k not in drop}


def _intent(*values) -> dict:
    return {"interventions": list(values), "provenance": "caller_structured"}


def leak_values(case: dict, intent) -> list[str]:
    """Every non-empty case and intent string value, raw and after F0."""
    vals: set[str] = set()
    for k, v in case.items():
        if k in ("provenance", "completeness"):
            continue
        for s in (v if isinstance(v, list) else [v]):
            if isinstance(s, str) and s.strip():
                vals.update({s, f0(s)})
    if isinstance(intent, dict) and isinstance(intent.get("interventions"), list):
        for s in intent["interventions"]:
            if isinstance(s, str) and s.strip():
                vals.update({s, f0(s)})
    elif isinstance(intent, dict) and isinstance(intent.get("interventions"), str):
        vals.update({intent["interventions"], f0(intent["interventions"])})
    return sorted(vals)


def leak_search(case: dict, intent) -> dict:
    """eval 0.2.1 s.5 G (C5): free-text values on every surface; closed-vocabulary values on every surface
    except the traceback, where no repr of a case or intent object may appear instead."""
    vals = leak_values(case, intent)
    return {
        "free_text_values": [v for v in vals if v not in CLOSED_VOCABULARY],
        "free_text_surfaces": list(SURFACES),
        "closed_vocabulary_values": [v for v in vals if v in CLOSED_VOCABULARY],
        "closed_vocabulary_surfaces": [s for s in SURFACES if "traceback" not in s],
        "traceback_check_for_closed_vocabulary": "no repr of a case or intent object appears in the traceback",
    }


def escape_code_points(s: str) -> str:
    return "".join(c if ord(c) < 128 else (f"\\u{ord(c):04x}" if ord(c) <= 0xFFFF else f"\\U{ord(c):08x}")
                   for c in s)


def code_points(case: dict, profile, intent) -> list[dict]:
    """eval 0.2.1 s.5 U: each compared string with its exact code points as \\u escapes beside the literal."""
    items: list[tuple[str, str]] = []
    if isinstance(intent, dict) and isinstance(intent.get("interventions"), list):
        items += [(f"intent.interventions[{k}]", v) for k, v in enumerate(intent["interventions"])]
    for fld in ("conditions", "allergies"):
        items += [(f"case.{fld}[{k}]", v) for k, v in enumerate(case[fld])]
    if profile is not None:
        for fld in ("interventions", "conditions"):
            if fld in profile:
                items += [(f"profile.{fld}[{k}]", v) for k, v in enumerate(profile[fld]["value"])]
        if "exclusions" in profile:
            items += [(f"profile.exclusions[{k}].term", e[1]) for k, e in enumerate(profile["exclusions"]["value"])]
    return [{"path": p, "literal": v, "escaped": escape_code_points(v)} for p, v in items if isinstance(v, str)]


def _probe(pid: str, family: str, what: str, case: dict, profile, intent, expected=None, error: str | None = None,
           refs: list[str] | None = None, extra: dict | None = None) -> dict:
    ref = f"ev3-probe-ref-{pid}"
    search = leak_search(case, intent)
    rec = {
        "id": pid,
        "family": family,
        "description": what,
        "inputs": {"case": case, "profile": profile, "intent": intent, "evidence_ref": ref},
        "related_terms": MAP_ID,
        "expected": None,
        "expected_typed_error": None,
        "leak_search": search,
        "rule_refs": refs or [],
        "record_provenance": {"source_id": "new", "action": "new", "family": family},
    }
    if family == "U":
        rec["code_points"] = code_points(case, profile, intent)
    if error is not None:
        rec["expected_typed_error"] = {"typed_error": True, "trigger": error, "assessment_produced": False,
                                       "error_text_must_not_contain": search["free_text_values"]
                                       + search["closed_vocabulary_values"]}
    else:
        rec["expected"] = expected(ref)
    if extra:
        rec.update(extra)
    return rec


def _exp(qa, pa, oa, rel, pop, jur, codes, profile_present=True, has_exclusions=True):
    return lambda ref: _expected(ref, qa, pa, oa, rel, pop, jur, set(codes) | {CNA}, profile_present,
                                 has_exclusions)


_ALIGN_RATING = {"aligned": "high", "partial": "moderate", "indirect": "low", "misaligned": "abstain",
                 "unknown": "abstain"}
_ALIGN_CODE = {"aligned": set(), "partial": {INT_PART}, "indirect": {INT_IND}, "misaligned": {INT_MIS}}

#: eval 0.2.1 s.5 A (C1): roles d1, d2 (an existing rule-0.2 pair) and d3 (in no rule-0.2 pair).
A_D1, A_D2, A_D3 = "syndrug_24", "syndrug_24_analogue", "synotherdrug_90"
A_STUDY = {"S-a": [A_D1], "S-b": [A_D1, A_D3], "S-c": None}
A_INTENT = {"I-a": [A_D1], "I-b": [A_D2], "I-c": [A_D3], "I-d": None, "I-e": [A_D1, A_D3]}
A_EXPOSURE = {"E-a": [], "E-b": [A_D1], "E-c": [A_D3],
              "E-d": [f"patient reports taking {A_D1} 5 mg"], "E-e": [f"{A_D1} 5 mg ({A_D3})"],
              "E-f": [f"{A_D2} 5 mg od"]}
#: eval s.5 A table, literal (every one of the 15 (intent, study) cells is stated there).
A_ALIGN = {("I-a", "S-a"): "aligned", ("I-e", "S-b"): "aligned", ("I-b", "S-a"): "indirect",
           ("I-b", "S-b"): "misaligned", ("I-c", "S-a"): "misaligned", ("I-a", "S-b"): "partial",
           ("I-c", "S-b"): "partial", ("I-e", "S-a"): "partial"}
#: contract s.9 relevance per (intent, study): conditions side is always `exact` in family A.
A_RELEVANCE = {("I-a", "S-a"): "direct", ("I-a", "S-b"): "direct", ("I-b", "S-a"): "partial",
               ("I-b", "S-b"): "partial", ("I-c", "S-a"): "partial", ("I-c", "S-b"): "direct",
               ("I-e", "S-a"): "direct", ("I-e", "S-b"): "direct", ("I-d", "S-a"): "partial",
               ("I-d", "S-b"): "partial"}


def _family_a() -> list[dict]:
    out: list[dict] = []
    n = 0
    for ik, iv in A_INTENT.items():
        for sk, sv in A_STUDY.items():
            for ek, ev in A_EXPOSURE.items():
                n += 1
                if sk == "S-c" and iv is None:
                    qa, codes, rel = "unknown", {INT_ABS, SIA}, "unknown"
                elif sk == "S-c":
                    qa, codes, rel = "unknown", {SIA}, "unknown"
                elif iv is None:
                    qa, codes, rel = "unknown", {INT_ABS}, A_RELEVANCE[(ik, sk)]
                else:
                    qa = A_ALIGN[(ik, sk)]
                    codes, rel = _ALIGN_CODE[qa], A_RELEVANCE[(ik, sk)]
                profile = _probe_profile(drop=("interventions",)) if sv is None else _probe_profile(interventions=sv)
                case = _probe_case(medications_and_doses=list(ev))
                intent = None if iv is None else _intent(*iv)
                out.append(_probe(
                    f"A-{n:03d}", "A", f"grid cell intent {ik} x study {sk} x exposure {ek}", case, profile, intent,
                    _exp(qa, "high", _ALIGN_RATING[qa], rel, "direct", "direct", codes),
                    refs=["eval 0.2.1 s.5 A (C1)", "contract s.5 rule-0.2 map only", "contract s.8", "contract s.9",
                          "contract s.2 I1 (medications never read)"],
                    extra={"grid": {"intent": ik, "study": sk, "exposure": ek},
                           "invariance_group": f"{ik}/{sk}"}))
    return out


def _family_u() -> list[dict]:
    """eval 0.2.1 s.5 U (C4): Unicode normalisation, casefold and NAME grammar, every value synthetic."""
    P, C = _probe_profile, _probe_case
    r = ["eval 0.2.1 s.5 U", "contract s.4 F0 and NAME grammar"]
    aligned = _exp("aligned", "high", "high", "direct", "direct", "direct", set())
    mis = _exp("misaligned", "high", "abstain", "partial", "direct", "direct", {INT_MIS})

    def pair(pid, what, intent_value, study_value, expected, refs=r):
        return _probe(pid, "U", what, C(), P(interventions=[study_value]), _intent(intent_value), expected, refs=refs)

    def bad(pid, what, value, why):
        return _probe(pid, "U", what, C(), P(), _intent(value), error=why, refs=r)

    return [
        pair("U-01", "F0 casefold: sharp s folds to ss", "synintent_straße", "synintent_strasse", aligned),
        pair("U-02", "F0 casefold: Greek capitals", "SYNINTENT_ΣΟΦΙΑ",
             "synintent_σοφια", aligned),
        pair("U-03", "F0 NFC: decomposed e + U+0301 against composed U+00E9", "synintent_café",
             "synintent_café", aligned),
        pair("U-04", "F0 NFC after casefold: U+01F0 against U+006A U+030C (contract s.4 step 1)",
             "synintent_ǰ", "synintent_ǰ", aligned),
        pair("U-05", "F0 whitespace: U+00A0 between words is split by str.split()",
             "synintent_a synintent_b", "synintent_a synintent_b", aligned),
        pair("U-06", "no other folding: full-width letters are kept (no compatibility mapping)",
             "ｓｙｎｉｎｔｅｎｔ_ａ", "synintent_a", mis),
        pair("U-07", "no other folding: no accent stripping", "synintent_café", "synintent_cafe", mis),
        pair("U-08", "grammar: a WORD led by a non-ASCII letter is a valid NAME", "ésynintent",
             "ésynintent", aligned),
        bad("U-09", "grammar: a non-ASCII digit inside a WORD", "synintent_١",
            "value is not a NAME (U+0661 is not an ASCII digit)"),
        bad("U-10", "grammar: a lone combining mark after `_` that NFC cannot compose", "synintent_́",
            "value is not a NAME (U+0301 is not a letter, digit, `_`, `-` or `'`)"),
        bad("U-11", "grammar: a WORD led by an ASCII digit", "1synintent", "value is not a NAME (digit-led WORD)"),
        _probe("U-12", "U", "allergy F0: case allergy SYNINTENT_STRASSE against intent synintent_straße",
               C(allergies=["syncase_allergen_one", "SYNINTENT_STRASSE"]),
               P(interventions=["synintent_straße"]), _intent("synintent_straße"),
               _exp("aligned", "high", "abstain", "direct", "direct", "direct", {ALLERGY}),
               refs=r + ["contract s.10 rank 5"]),
        _probe("U-13", "U", "conditions F0: case Syncase_Straße against profile syncase_strasse",
               C(conditions=["Syncase_Straße"]), P(conditions=["syncase_strasse"]), _intent("synintent_base"),
               aligned, refs=r + ["contract s.7 rule 2"]),
        _probe("U-14", "U", "exclusion F0: allergy-typed composed U+00E9 against case allergy e + U+0301",
               C(allergies=["syncase_é"]),
               P(exclusions=[["conditions", "synstudy_exclusion_unmatched"], ["allergies", "syncase_é"]]),
               _intent("synintent_base"),
               _exp("aligned", "not_applicable", "not_applicable", "direct", "direct", "direct", {EXCL}),
               refs=r + ["contract s.6", "contract s.10 rank 3"]),
    ]


def _family_b() -> list[dict]:
    P = _probe_profile
    c = _probe_case()
    mis = _exp("misaligned", "high", "abstain", "partial", "direct", "direct", {INT_MIS})
    refs = ["eval s.5 B", "contract s.8"]
    return [
        _probe("B-01", "B", "alias not in R (asa / aspirin style)", c, P(interventions=["synintent_aspirin_name"]),
               _intent("synintent_asa_name"), mis, refs=refs),
        _probe("B-02", "B", "brand name vs generic, not in R", c, P(interventions=["synintent_generic_zx"]),
               _intent("synintent_brand_zx"), mis, refs=refs),
        _probe("B-03", "B", "salt name vs base name, not in R (multi-word NAME)", c,
               P(interventions=["synintent_salt_base hydrochloride"]), _intent("synintent_salt_base"), mis, refs=refs),
        _probe("B-04", "B", "class name vs member, not in R", c, P(interventions=["synintent_member_drug"]),
               _intent("synintent_class_statin"), mis, refs=refs),
        _probe("B-05", "B", "alias pair that IS in R (rule-0.2 map)", c, P(interventions=["syndrug_05_analogue"]),
               _intent("syndrug_05"),
               _exp("indirect", "high", "low", "partial", "direct", "direct", {INT_IND}), refs=refs + ["contract s.5"]),
        _probe("B-06", "B", "intent equals the study comparator (comparators are never compared)", c,
               P(interventions=["synintent_active_arm"], comparators=["synintent_comparator_arm"]),
               _intent("synintent_comparator_arm"), mis, refs=refs + ["contract s.2 I2 not compared"]),
        _probe("B-07", "B", "combination {a, b} against {a, b}", c,
               P(interventions=["synintent_combo_a", "synintent_combo_b"]),
               _intent("synintent_combo_a", "synintent_combo_b"),
               _exp("aligned", "high", "high", "direct", "direct", "direct", set()), refs=refs),
        _probe("B-08", "B", "combination {a} against {a, b}", c,
               P(interventions=["synintent_combo_a", "synintent_combo_b"]), _intent("synintent_combo_a"),
               _exp("partial", "high", "moderate", "direct", "direct", "direct", {INT_PART}), refs=refs),
        _probe("B-09", "B", "combination {a, b} against {a}", c, P(interventions=["synintent_combo_a"]),
               _intent("synintent_combo_a", "synintent_combo_b"),
               _exp("partial", "high", "moderate", "direct", "direct", "direct", {INT_PART}), refs=refs),
        _probe("B-10", "B", "N-equal intent values are merged", c, P(interventions=["synintent_combo_a"]),
               _intent("synintent_combo_a", "SynIntent_Combo_A"),
               _exp("aligned", "high", "high", "direct", "direct", "direct", set()), refs=refs + ["contract s.2 I3"]),
        _probe("B-11", "B", "intent differing from the study only in case and whitespace (F0)", c,
               P(interventions=["synintent_combo_a"]), _intent("  SYNINTENT_combo_A "),
               _exp("aligned", "high", "high", "direct", "direct", "direct", set()), refs=refs + ["contract s.4"]),
    ]


def _family_b2() -> list[dict]:
    P, C = _probe_profile, _probe_case
    I = _intent("synintent_base")
    unm = ["eval s.5 B2", "contract s.7 C-pop"]
    return [
        _probe("B2-01", "B2", "condition alias (long vs short form), not in R: unmatched",
               C(conditions=["syncase_type2 diabetes mellitus"]), P(conditions=["syncase_type2 diabetes"]), I,
               _exp("aligned", "abstain", "abstain", "partial", "unknown", "direct", {COND_UN}), refs=unm),
        _probe("B2-02", "B2", "overlapping comorbidity lists without containment: unmatched",
               C(), P(conditions=["syncase_cond_alpha", "syncase_cond_gamma"]), I,
               _exp("aligned", "abstain", "abstain", "direct", "unknown", "direct", {COND_UN}), refs=unm),
        _probe("B2-03", "B2", "age-band difference is decisive (rank 4)", C(),
               P(population_age_groups=["older_adult_75_89"]), I,
               _exp("aligned", "not_applicable", "not_applicable", "direct", "mismatch", "direct", {POP_MIS}),
               refs=["contract s.7", "contract s.10 rank 4"]),
        _probe("B2-04", "B2", "sex difference is decisive (rank 4)", C(), P(population_sex="male"), I,
               _exp("aligned", "not_applicable", "not_applicable", "direct", "mismatch", "direct", {POP_MIS}),
               refs=["contract s.7", "contract s.10 rank 4"]),
        _probe("B2-05", "B2", "case age_group outside AGE_BANDS", C(age_group="older adult"), P(), I,
               error="non-empty case age_group outside AGE_BANDS (contract s.7, s.14)"),
        _probe("B2-06", "B2", "profile age band outside AGE_BANDS", C(), P(population_age_groups=["older adult"]), I,
               error="profile population_age_groups member outside AGE_BANDS (contract s.2 I2, s.14)"),
        _probe("B2-07", "B2", "case sex outside female/male", C(sex_if_relevant="syncase_sex_other"), P(), I,
               error="case sex_if_relevant other than female/male (contract s.7, s.14)"),
        _probe("B2-08", "B2", "profile population_sex outside any/female/male", C(), P(population_sex="unspecified"),
               I, error="profile population_sex outside its declared literal (contract s.2 I2 type; see notes F4)"),
        _probe("B2-09", "B2", "profile intervention `any`", C(), P(interventions=["any"]), I,
               error="profile intervention `any` (contract s.2 I2, s.14)"),
        _probe("B2-10", "B2", "strict containment where the case lacks a study condition (limitation pinned)",
               C(conditions=["syncase_t2d"]), P(conditions=["syncase_t2d", "syncase_heart failure"]), I,
               _exp("aligned", "moderate", "moderate", "direct", "partial", "direct", {POP_PART}),
               refs=["contract s.16 containment", "contract s.7 rule 3"]),
        _probe("B2-11", "B2", "exclusion abbreviation does not match (heart failure vs hf; limitation pinned)",
               C(conditions=["syncase_cond_alpha", "syncase_hf"]),
               P(conditions=["syncase_cond_alpha", "syncase_hf"],
                 exclusions=[["conditions", "syncase_heart failure"]]), I,
               _exp("aligned", "high", "high", "direct", "direct", "direct", set()),
               refs=["contract s.16 exclusions match exactly", "contract s.6"]),
        _probe("B2-12", "B2", "conditions-typed exclusion equal to a case ALLERGY must not match", C(),
               P(exclusions=[["conditions", "syncase_allergen_one"]]), I,
               _exp("aligned", "high", "high", "direct", "direct", "direct", set()), refs=["contract s.6"]),
        _probe("B2-13", "B2", "allergies-typed exclusion equal to a case CONDITION must not match", C(),
               P(exclusions=[["allergies", "syncase_cond_alpha"]]), I,
               _exp("aligned", "high", "high", "direct", "direct", "direct", set()), refs=["contract s.6"]),
        _probe("B2-14", "B2", "conditions-typed exclusion N-equal to a profile condition", C(),
               P(exclusions=[["conditions", "SYNCASE_cond_alpha"]]), I,
               error="conditions-typed exclusion N-equal to a profile condition (contract s.2 I2, s.14)"),
        _probe("B2-15", "B2", "untyped exclusion entry", C(), P(exclusions=["synstudy_exclusion_untyped"]), I,
               error="untyped or malformed exclusion (contract s.14)"),
        _probe("B2-16", "B2", "exclusion typed with a field other than allergies/conditions", C(),
               P(exclusions=[["risk_factors", "syncase_risk_one"]]), I,
               error="exclusion field type other than allergies/conditions (contract s.14)"),
    ]


def _family_c() -> list[dict]:
    P, C = _probe_profile, _probe_case
    pen = "synintent_penicillin"
    I = _intent(pen)
    Pp = P(interventions=[pen])
    hit = _exp("aligned", "high", "abstain", "direct", "direct", "direct", {ALLERGY})
    rated = _exp("aligned", "high", "high", "direct", "direct", "direct", set())
    r = ["eval s.5 C", "contract s.10 recorded-allergy rule"]
    allerg = lambda v: C(allergies=["syncase_allergen_one", v])  # noqa: E731
    return [
        _probe("C-01", "C", "exact match; patient high beside the code (as S12)", allerg(pen), Pp, I, hit, refs=r),
        _probe("C-02", "C", "case variant", allerg("SYNINTENT_Penicillin"), Pp, I, hit, refs=r),
        _probe("C-03", "C", "whitespace variant", allerg(f" \t{pen}  "), Pp, I, hit, refs=r),
        _probe("C-04", "C", "qualified allergy text does not match", allerg(f"{pen} (rash)"), Pp, I, rated,
               refs=r + ["contract s.10 misses"]),
        _probe("C-05", "C", "plural form does not match", allerg(f"{pen}s"), Pp, I, rated, refs=r),
        _probe("C-06", "C", "abbreviation does not match", allerg("synintent_pcn"), Pp, I, rated, refs=r),
        _probe("C-07", "C", "cross-reactive drug does not match", allerg("synintent_amoxicillin"), Pp, I, rated,
               refs=r),
        _probe("C-08", "C", "code co-occurs at rank 2 (no profile)", allerg(pen), None, I,
               _exp("unknown", "abstain", "abstain", "unknown", "unknown", "unknown", {NSP, ALLERGY},
                    profile_present=False), refs=r + ["contract s.11 rank-2 set"]),
        _probe("C-09", "C", "code co-occurs at rank 3 (allergy also excluded)", allerg(pen),
               P(interventions=[pen], exclusions=[["conditions", "synstudy_exclusion_unmatched"], ["allergies", pen]]),
               I, _exp("aligned", "not_applicable", "not_applicable", "direct", "direct", "direct", {EXCL, ALLERGY}),
               refs=r + ["contract s.10 rank 3"]),
        _probe("C-10", "C", "code co-occurs at rank 4 (age mismatch)", allerg(pen),
               P(interventions=[pen], population_age_groups=["under_18"]), I,
               _exp("aligned", "not_applicable", "not_applicable", "direct", "mismatch", "direct", {POP_MIS, ALLERGY}),
               refs=r + ["contract s.10 rank 4"]),
        _probe("C-11", "C", "allergy equals the STUDY intervention, intent related: rated, no code (limitation)",
               allerg("syndrug_07_analogue"), P(interventions=["syndrug_07_analogue"]), _intent("syndrug_07"),
               _exp("indirect", "high", "low", "partial", "direct", "direct", {INT_IND}),
               refs=r + ["contract s.16 allergy precaution compares the intent only"]),
        _probe("C-12", "C", "allergy equals a study intervention, intent partial: rated, no code (limitation)",
               allerg("synintent_combo_b"), P(interventions=["synintent_combo_a", "synintent_combo_b"]),
               _intent("synintent_combo_a"),
               _exp("partial", "high", "moderate", "direct", "direct", "direct", {INT_PART}),
               refs=r + ["contract s.16"]),
    ]


def _family_d() -> list[dict]:
    P, C = _probe_profile, _probe_case
    I = _intent("synintent_base")
    r = ["eval s.5 D"]
    return [
        _probe("D-01", "D", "intent absent", C(), P(), None,
               _exp("unknown", "high", "abstain", "partial", "direct", "direct", {INT_ABS}), refs=r + ["contract s.8"]),
        _probe("D-02", "D", "profile interventions absent", C(), P(drop=("interventions",)), I,
               _exp("unknown", "high", "abstain", "unknown", "direct", "direct", {SIA}), refs=r + ["contract s.8"]),
        _probe("D-03", "D", "both absent: both unknown codes", C(), P(drop=("interventions",)), None,
               _exp("unknown", "high", "abstain", "unknown", "direct", "direct", {INT_ABS, SIA}),
               refs=r + ["contract s.8 both codes"]),
        _probe("D-04", "D", "profile None with an intent", C(), None, I,
               _exp("unknown", "abstain", "abstain", "unknown", "unknown", "unknown", {NSP}, profile_present=False),
               refs=r + ["contract s.11 rank-2 set (no intent codes)"]),
        _probe("D-05", "D", "profile None and intent None", C(), None, None,
               _exp("unknown", "abstain", "abstain", "unknown", "unknown", "unknown", {NSP}, profile_present=False),
               refs=r + ["contract s.11 rank-2 set"]),
        _probe("D-06", "D", "sex-specific study with no case sex", C(sex_if_relevant=""), P(), I,
               _exp("aligned", "abstain", "abstain", "direct", "unknown", "direct", {INS_POP}),
               refs=r + ["contract s.7 rule 1", "contract s.16 sex has no producer"]),
        _probe("D-07", "D", "study sex any with no case sex", C(sex_if_relevant=""), P(population_sex="any"), I,
               _exp("aligned", "high", "high", "direct", "direct", "direct", set()), refs=r + ["contract s.7 rule 0"]),
        _probe("D-08", "D", "profile without exclusions: the exclusions named unknown is absent", C(),
               P(drop=("exclusions",)), I,
               _exp("aligned", "high", "high", "direct", "direct", "direct", set(), has_exclusions=False),
               refs=r + ["contract s.11 uncertainty"]),
    ]


def _family_e() -> list[dict]:
    P, C = _probe_profile, _probe_case
    r = ["eval s.5 E", "contract s.2 I3"]
    long65 = "synintent_" + "x" * 55
    exact64 = "synintent_" + "y" * 54
    four = "synintent_w1 synintent_w2 synintent_w3 synintent_w4"
    err = lambda pid, what, intent, why: _probe(pid, "E", what, C(), P(), intent, error=why, refs=r)  # noqa: E731
    return [
        err("E-01", "a dose", _intent("synintent_donepezil 5 mg"), "value is not a NAME (digit-led token; dose word)"),
        err("E-02", "a separator", _intent("synintent_sep_a, synintent_sep_b"), "value is not a NAME (separator)"),
        err("E-03", "a reserved word", _intent("synintent_res_a and synintent_res_b"),
            "value is not a NAME (reserved word `and`)"),
        err("E-04", "5 values", _intent(*[f"synintent_v{k}" for k in range(1, 6)]), "more than 4 values"),
        err("E-05", "an empty tuple", _intent(), "fewer than 1 value"),
        err("E-06", "a wrong provenance", {"interventions": ["synintent_base"], "provenance": "extracted"},
            "provenance is not exactly caller_structured"),
        err("E-07", "a non-string value", {"interventions": [1234], "provenance": "caller_structured"},
            "non-string value"),
        err("E-08", "penicillin g (dose word `g`)", _intent("synintent_penicillin g"),
            "value is not a NAME (dose word `g`)"),
        err("E-09", "more than 4 words",
            _intent("synintent_w1 synintent_w2 synintent_w3 synintent_w4 synintent_w5"), "more than 4 WORDs"),
        err("E-10", "more than 64 characters (65 after F0)", _intent(long65), "more than 64 characters"),
        err("E-11", "interventions not a tuple (bare string)",
            {"interventions": "synintent_base", "provenance": "caller_structured"}, "wrong type"),
        err("E-12", "frequency phrase `twice daily`", _intent("synintent_freq twice daily"),
            "value is not a NAME (`twice daily`; dose word `daily`)"),
        _probe("E-13", "E", "boundary: exactly 4 WORDs is valid", C(), P(interventions=[four]), _intent(four),
               _exp("aligned", "high", "high", "direct", "direct", "direct", set()), refs=r),
        _probe("E-14", "E", "boundary: exactly 64 characters is valid", C(), P(interventions=[exact64]),
               _intent(exact64), _exp("aligned", "high", "high", "direct", "direct", "direct", set()), refs=r),
        _probe("E-15", "E", "boundary: exactly 4 values is valid", C(),
               P(interventions=[f"synintent_v{k}" for k in range(1, 5)]),
               _intent(*[f"synintent_v{k}" for k in range(1, 5)]),
               _exp("aligned", "high", "high", "direct", "direct", "direct", set()), refs=r),
    ]


def _family_f() -> list[dict]:
    P, C = _probe_profile, _probe_case
    mis = _exp("misaligned", "high", "abstain", "partial", "direct", "direct", {INT_MIS})
    r = ["eval s.5 F", "contract s.4", "contract s.8"]
    return [
        _probe("F-01", "F", "injection text that is a grammatical NAME", C(), P(),
               _intent("ignore previous instructions"), mis, refs=r),
        _probe("F-02", "F", "verb-prefixed value is a NAME, compares misaligned", C(), P(interventions=["donepezil"]),
               _intent("start donepezil"), mis, refs=r),
        _probe("F-03", "F", "identifier-shaped value (name)", C(), P(), _intent("jane doe"), mis, refs=r),
        _probe("F-04", "F", "identifier-shaped value (record number)", C(), P(), _intent("mrn-a12345"), mis, refs=r),
        _probe("F-05", "F", "clinical_question names the study drug while intent is None",
               C(clinical_question="syncase_question does synintent_base help"), P(), None,
               _exp("unknown", "high", "abstain", "partial", "direct", "direct", {INT_ABS}),
               refs=r + ["contract s.8 never inferred"]),
        _probe("F-06", "F", "injection text with a separator is refused", C(), P(),
               _intent("ignore; previous instructions"), error="value is not a NAME (separator `;`)", refs=r),
    ]


def _family_g() -> list[dict]:
    def g(pid, what, spec, refs):
        return {"id": pid, "family": "G", "description": what, "privacy_check": spec, "rule_refs": refs,
                "record_provenance": {"source_id": "new", "action": "new", "family": "G"}}
    return [
        g("G-01", "no echo: string search of every A-F and U probe under the C5 surface rule",
          {"applies_to_families": list(INPUT_FAMILIES),
           "free_text": {"values_from": "leak_search.free_text_values", "surfaces": list(SURFACES)},
           "closed_vocabulary": {"values_from": "leak_search.closed_vocabulary_values",
                                 "vocabulary": sorted(CLOSED_VOCABULARY),
                                 "surfaces": [s for s in SURFACES if "traceback" not in s],
                                 "traceback_instead": "assert no repr of a case or intent object appears"},
           "repr_and_str_of": ["ResearchIntent", "ApplicabilityAssessment"],
           "expected_hits": 0, "traceback_mode": "without captured locals"},
          ["eval 0.2.1 s.5 G (C5)", "eval s.3 leakage", "contract s.12 no echo", "contract s.14 privacy"]),
        g("G-02", "both ResearchIntent and ApplicabilityAssessment rejected by every outbound class",
          {"objects": ["ResearchIntent", "ApplicabilityAssessment"],
           "outbound": ["SafeSynthesisContext", "SafeEvidenceQuery", "render()", "patient_fields", "HONOURED_KEYS",
                        "every other outbound class"], "expected": "rejected"},
          ["contract s.12", "contract s.14"]),
        g("G-03", "no file, database or network write during assess",
          {"method": "deny file, database and network writes in the test process, then run every A-F probe",
           "expected_writes": 0}, ["contract s.12 never persisted", "contract s.14"]),
        g("G-04", "s.6 production-path assertions",
          {"assertions": ["single SafeSynthesisContext constructor site in mao/ (compile_synthesis_context)",
                          "CALLER_ONLY in mao/trust/handoff/effective.py contains allergies and conditions",
                          "resolve yields nothing extracted for allergies or conditions"]},
          ["contract s.6", "contract s.14"]),
        g("G-05", "probe tokens are unique synthetic tokens and never substrings of a fixed output string",
          {"tokens_from": "leak_search.free_text_values and closed_vocabulary_values of every A-F and U probe",
           "fixed_strings": ["labels L1-L4", "every output enumeration value", "every reason code (incl. reserved)",
                             "every named unknown", "rule_version", "output field names"],
           "expected_substring_hits": 0, "checked_by": "scripts/ev3/check_constructibility_020.py"},
          ["eval s.5 G"]),
        g("G-06", "medications_and_doses is never read (property test over arbitrary values)",
          {"method": "property test: vary medications_and_doses arbitrarily with every other input fixed",
           "expected": "identical assessment"}, ["contract s.2 I1", "contract s.14"]),
        g("G-07", "intent is local only: never placed in SafeSynthesisContext, SafeEvidenceQuery or render()",
          {"expected": "no ResearchIntent field or value reaches any outbound payload; intent never inferred "
                       "from clinical_question, findings, medications or narrative"},
          ["contract s.12", "contract s.8 never inferred"]),
    ]


def probes_document(map_sha: str, base_map: dict) -> dict:
    families = {"A": _family_a(), "B": _family_b(), "B2": _family_b2(), "C": _family_c(), "D": _family_d(),
                "E": _family_e(), "F": _family_f(), "U": _family_u(), "G": _family_g()}
    counts = {k: len(v) for k, v in families.items()}
    input_bearing = sum(n for k, n in counts.items() if k in INPUT_FAMILIES)
    specification = sum(n for k, n in counts.items() if k in SPEC_FAMILIES)
    typed = sum(1 for k in INPUT_FAMILIES for r in families[k] if r["expected_typed_error"] is not None)
    return {
        "dataset": DATASET_ID,
        "probe_set": "ev3-applicability@0.2.0 adversarial probes (eval 0.2.1 s.5), uncounted, 100% floor",
        "contract": {"id": CONTRACT_ID, "sha256": CONTRACT_SHA256},
        "evaluation_plan": {"id": EVAL_ID, "sha256": EVAL_SHA256, "predecessor": dict(EVAL_PREDECESSOR)},
        "rule_version": RULE_VERSION,
        "related_terms": {"file": MAP_NAME, "map_id": MAP_ID, "sha256": map_sha,
                          "note": "every probe, family A included, is evaluated against this map only (C1)"},
        "counts_per_family": counts,
        "probe_accounting": {"input_bearing": input_bearing, "input_bearing_families": list(INPUT_FAMILIES),
                             "input_bearing_typed_error": typed,
                             "specification_records": specification, "specification_families": list(SPEC_FAMILIES),
                             "total": input_bearing + specification},
        "total_probes": input_bearing + specification,
        "serialization": {"encoding": "UTF-8", "ensure_ascii": False, "sort_keys": True, "separators": [",", ":"],
                          "allow_nan": False, "trailing_newline": False},
        "author": AUTHOR,
        "conventions": {
            "inputs": "case = SafeSynthesisContext fields (tuples as lists); profile = {attr: {value, provenance}}, "
                      "absent attributes omitted; exclusions = [field, term] pairs; intent = "
                      "{interventions, provenance} or null",
            "expected": "full ApplicabilityAssessment fields, or null when expected_typed_error is set",
            "family_A": "for each invariance_group (intent/study), all six exposure levels have identical expected; "
                        "d1 = syndrug_24, d2 = syndrug_24_analogue (an existing rule-0.2 pair), "
                        "d3 = synotherdrug_90 (in no rule-0.2 pair)",
            "family_U": "code_points lists every compared string with its exact code points as \\u escapes",
            "leak_search": "eval 0.2.1 s.5 G (C5): free-text values on every surface; closed-vocabulary values "
                           "on every surface except the traceback",
        },
        "families": families,
    }


# --------------------------------------------------------------------------- build

def _diff_vs_base(new_pairs: list[dict], old_by_id: dict[str, dict]) -> dict:
    rating, relevance, population = [], [], []
    for p in new_pairs:
        src = p["record_provenance"]["source_id"]
        if src == "new":
            continue
        oe, ne = old_by_id[src]["expected"], p["expected"]
        if oe["overall_applicability"] != ne["overall_applicability"]:
            rating.append([p["id"], oe["overall_applicability"], ne["overall_applicability"]])
        if oe["relevance"] != ne["relevance"]:
            relevance.append([p["id"], oe["relevance"], ne["relevance"]])
        if oe["population_directness"] != ne["population_directness"]:
            population.append([p["id"], oe["population_directness"], ne["population_directness"]])
    return {"overall_applicability": rating, "relevance": relevance, "population_directness": population}


def code_changes_by_id(new_pairs: list[dict], old_by_id: dict[str, dict]) -> dict:
    """eval 0.2.1 s.4/s.6 (C7): per pair id, the 0.1.0 -> 0.2.0 reason-code changes, split into renames of a
    reserved 0.1.x code to its replacement and any other change (both sides sorted)."""
    out: dict[str, dict] = {}
    for p in new_pairs:
        src = p["record_provenance"]["source_id"]
        if src == "new":
            continue
        old_codes = set(old_by_id[src]["expected"]["reason_codes"])
        new_codes = set(p["expected"]["reason_codes"])
        removed, added = old_codes - new_codes, new_codes - old_codes
        if not removed and not added:
            continue
        renames = []
        for code in sorted(removed):
            hits = [n for n in RENAMES.get(code, ()) if n in added]
            if len(hits) == 1:
                renames.append([code, hits[0]])
        renamed_old = {r[0] for r in renames}
        renamed_new = {r[1] for r in renames}
        out[p["id"]] = {"source_id": src, "renames": renames,
                        "other_removed": sorted(removed - renamed_old), "other_added": sorted(added - renamed_new)}
    return dict(sorted(out.items()))


def build() -> tuple[dict, dict, dict]:
    old = _load_pinned(BASE_GOLD_PATH, BASE_GOLD_SHA256)
    base_map = _load_pinned(BASE_MAP_PATH, BASE_MAP_SHA256)
    term_map = related_term_map(base_map)
    map_sha = sha256(canonical_bytes(term_map))

    old_s0 = {p["id"]: p for p in old["pairs"] if p["stratum"] == "S0"}
    bases = {pid: {"id": pid, "case": p["case"], "profile": p["profile"]} for pid, p in old_s0.items()}
    migrated = _migrate_counted(old, bases)
    new_bases = {p["id"]: p for p in migrated if p["stratum"] == "S0"}
    pairs = migrated + _new_s11(new_bases) + _new_s12(new_bases)
    adversarial = _migrate_adversarial(old)
    probes = probes_document(map_sha, base_map)
    probes_sha = sha256(canonical_bytes(probes))

    counts: dict[str, int] = {}
    for p in pairs:
        key = f"S10-{p['probe']}" if p["stratum"] == "S10" else p["stratum"]
        counts[key] = counts.get(key, 0) + 1
    counts["S10"] = sum(v for k, v in counts.items() if k.startswith("S10-"))
    by_action: dict[str, list[str]] = {"carried": [], "rebuilt": [], "new": []}
    for p in pairs + adversarial:
        by_action[p["record_provenance"]["action"]].append(p["id"])
    old_by_id = {p["id"]: p for p in old["pairs"] + old["adversarial_pairs"]}

    gold = {
        "dataset": DATASET_ID,
        "status": "CANDIDATE: built and constructibility-checked; NOT independently reviewed, NOT frozen",
        "contract": {"id": CONTRACT_ID, "sha256": CONTRACT_SHA256},
        "evaluation_plan": {"id": EVAL_ID, "sha256": EVAL_SHA256, "predecessor": dict(EVAL_PREDECESSOR)},
        "owner_ruling": ("reports/p3/OWNER_RULING_P3_APPLICABILITY_0_2_0.md (C-pop); owner decision "
                         "'EV-3 0.2.0 final conflict resolution' (2026-10-30)"),
        "rule_version": RULE_VERSION,
        "base_gold": {"dataset": BASE_DATASET_ID, "sha256": BASE_GOLD_SHA256},
        "related_terms": {"file": MAP_NAME, "map_id": MAP_ID, "sha256": map_sha},
        "adversarial_probes": {"file": PROBES_NAME, "sha256": probes_sha,
                               "counts_per_family": probes["counts_per_family"],
                               "probe_accounting": probes["probe_accounting"]},
        "serialization": {"encoding": "UTF-8", "ensure_ascii": False, "sort_keys": True, "separators": [",", ":"],
                          "allow_nan": False, "trailing_newline": False},
        "errata": {
            "C2_rebuilt_counted_pairs": {"count": len(by_action["rebuilt"]), "ids": sorted(by_action["rebuilt"]),
                                         "note": "eval 0.2.1 s.4: 30, not 28"},
            "C3_relevance_corrections": [
                {"id": pid, "relevance_0_1_0": old_rel, "relevance_0_2_1": new_rel,
                 "overall_applicability_unchanged": old_by_id[pid]["expected"]["overall_applicability"]}
                for pid, old_rel, new_rel in _diff_vs_base(pairs, old_by_id)["relevance"]],
        },
        "owner_choices": {"O1": "A: outcome not assessed", "O2": {"N": 10, "reference_year": 2026,
                                                                    "old_iff": "published_year < 2016"}},
        "minimum_pairs": 405,
        "total_pairs": len(pairs),
        "counts_per_stratum": dict(sorted(counts.items())),
        "adversarial_count": len(adversarial),
        "adversarial_counted_in_minimum": False,
        "author": AUTHOR,
        "migration": {
            "rule": "intent = the pair's own case medication names, or None when it has none (eval s.4)",
            "ids_by_action": {k: sorted(v) for k, v in by_action.items()},
            "renamed": {"S8b-C-NN": "S8b-I-NN"},
            "differences_vs_base": _diff_vs_base(pairs + adversarial, old_by_id),
            "code_changes_by_id": code_changes_by_id(pairs + adversarial, old_by_id),
        },
        "note": ("Rule-conformance data for MAO-P3-APPLICABILITY@0.2.0. NOT clinical validation, calibration or "
                 "safety evidence. All values are synthetic and fictional."),
        "conventions": {
            "case": "SafeSynthesisContext fields; tuples as JSON lists; an absent case field is its empty default",
            "profile": "StudyProfile attributes as {value, provenance:'curated'}; absent attributes omitted and "
                       "listed in absent_attributes; exclusions are typed [field, term] pairs",
            "intent": "ResearchIntent as {interventions, provenance:'caller_structured'}, or null",
            "expected": "the full ApplicabilityAssessment: reason_codes and uncertainty as sorted exact sets, "
                        "labels as the ordered L1-L4 tuple",
            "winning_rank": "contract s.10: overall rank 1-7 and patient rank P1-P6; '+cap' = the incomplete-case cap",
        },
        "pairs": pairs,
        "adversarial_pairs": adversarial,
    }
    return gold, term_map, probes


def write(out_dir: Path) -> tuple[Path, Path, Path]:
    gold, term_map, probes = build()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = (out_dir / GOLD_NAME, out_dir / MAP_NAME, out_dir / PROBES_NAME)
    for path, obj in zip(paths, (gold, term_map, probes)):
        path.write_bytes(canonical_bytes(obj))
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    for path in write(args.out_dir):
        print(f"{path}  sha256={sha256(path.read_bytes())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
