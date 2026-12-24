"""ev3-applicability@0.2.0 is reproducible, constructible, and leaves the frozen 0.1.0 gold untouched."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.ev3 import build_gold_020 as B
from scripts.ev3 import check_constructibility_020 as C

NAMES = (B.GOLD_NAME, B.MAP_NAME, B.PROBES_NAME)


def _committed() -> list[bytes]:
    return [(B.DEFAULT_OUT_DIR / n).read_bytes() for n in NAMES]


def test_the_frozen_0_1_0_gold_and_map_are_unchanged() -> None:
    assert hashlib.sha256(B.BASE_GOLD_PATH.read_bytes()).hexdigest() == B.BASE_GOLD_SHA256
    assert hashlib.sha256(B.BASE_MAP_PATH.read_bytes()).hexdigest() == B.BASE_MAP_SHA256


def test_a_fresh_build_is_byte_identical_to_the_committed_files(tmp_path: Path) -> None:
    built = B.write(tmp_path)
    assert [p.read_bytes() for p in built] == _committed()


def test_two_builds_are_byte_identical(tmp_path: Path) -> None:
    first = B.write(tmp_path / "a")
    second = B.write(tmp_path / "b")
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]


def test_the_committed_files_pass_the_constructibility_check() -> None:
    assert C.check_dir(B.DEFAULT_OUT_DIR) == []
    assert C.main([]) == 0


def test_the_committed_files_are_canonical_json() -> None:
    for raw in _committed():
        assert B.canonical_bytes(json.loads(raw.decode("utf-8"))) == raw


def test_counts_meet_the_ratified_minimums() -> None:
    gold = json.loads(_committed()[0])
    counts = gold["counts_per_stratum"]
    assert gold["total_pairs"] >= 405 and counts["S10"] >= 30
    assert all(counts[f"S10-P{n}"] >= 5 for n in range(1, 7))
    assert counts["S11"] >= 25 and counts["S12"] >= 25
    probes = json.loads(_committed()[2])
    assert probes["counts_per_family"]["A"] == 90
    assert set(probes["counts_per_family"]) == {"A", "B", "B2", "C", "D", "E", "F", "U", "G"}
    assert probes["counts_per_family"]["U"] == 14
    acc = probes["probe_accounting"]
    assert acc["input_bearing"] + acc["specification_records"] == acc["total"] == probes["total_probes"]


def test_rating_differences_against_0_1_0_are_s3_and_adv_03_only() -> None:
    gold = json.loads(_committed()[0])
    diffs = gold["migration"]["differences_vs_base"]["overall_applicability"]
    assert sorted(d[0] for d in diffs) == sorted([f"S3-{j:02d}" for j in range(25)] + ["ADV-03"])
    assert all(d[1:] == ["not_applicable", "abstain"] for d in diffs)


# ---------------------------------------------------------------- the checker bites

def _docs(tmp_path: Path) -> tuple[Path, dict, dict, dict]:
    B.write(tmp_path)
    load = lambda n: json.loads((tmp_path / n).read_text(encoding="utf-8"))  # noqa: E731
    return tmp_path, load(B.GOLD_NAME), load(B.MAP_NAME), load(B.PROBES_NAME)


def _pair(gold: dict, pid: str) -> dict:
    return next(p for p in gold["pairs"] if p["id"] == pid)


@pytest.mark.parametrize("mutate, needle", [
    (lambda g: _pair(g, "S0-00")["expected"]["reason_codes"].append("RC_INTERVENTION_MISMATCH"), "reserved code"),
    (lambda g: _pair(g, "S3-00")["expected"].update(overall_applicability="not_applicable"), "eval s.2 row S3"),
    (lambda g: _pair(g, "S0-01")["expected"].update(intervention_directness="direct"), "expected keys wrong"),
    (lambda g: _pair(g, "S1a-00")["profile"].update(severity={"value": [], "provenance": "curated"}),
     "not a non-empty list"),
    (lambda g: _pair(g, "S2-01")["profile"]["exclusions"]["value"].__setitem__(1, ["allergies", "synrisk_04"]),
     "exactly one allergies-typed exclusion"),
    (lambda g: _pair(g, "S2-00")["profile"]["exclusions"]["value"].__setitem__(1, "synallergen_03"),
     "untyped or malformed exclusion"),
    (lambda g: _pair(g, "S11-00")["case"]["completeness"].update(carried=99), "completeness not held constant"),
    (lambda g: _pair(g, "S11-01")["case"].update(timeline_summary="x"), "outside medications_and_doses"),
    (lambda g: _pair(g, "S0-02").update(intent={"interventions": ["syndrug_02 5 mg"],
                                               "provenance": "caller_structured"}), "not a NAME"),
    (lambda g: _pair(g, "S0-03")["case"].update(age_group="older adult"), "age_group outside AGE_BANDS"),
    (lambda g: _pair(g, "S10-P2-02")["profile"]["conditions"].update(value=["synmismatchcondition_02_a"]),
     "must be age or sex"),
    (lambda g: _pair(g, "S0-04")["expected"].update(labels=["x"]), "labels"),
    (lambda g: _pair(g, "S7-00")["expected"].update(uncertainty=sorted(C.UNCERTAINTY)), "uncertainty"),
])
def test_the_checker_rejects_gold_mutations(tmp_path: Path, mutate, needle: str) -> None:
    out, gold, term_map, probes = _docs(tmp_path)
    mutate(gold)
    errors = C.check_pairs(gold, term_map)
    assert any(needle in e for e in errors), errors[:5]


def _probe_rec(probes: dict, pid: str) -> dict:
    return next(r for fam in probes["families"].values() for r in fam if r["id"] == pid)


def test_the_checker_rejects_probe_mutations(tmp_path: Path) -> None:
    out, gold, term_map, probes = _docs(tmp_path)
    sha = hashlib.sha256(B.canonical_bytes(term_map)).hexdigest()
    a = probes["families"]["A"]
    a[0]["expected"]["overall_applicability"] = "low"
    e = probes["families"]["E"][0]
    e["inputs"]["intent"] = {"interventions": ["synintent_ok"], "provenance": "caller_structured"}
    e["leak_search"] = B.leak_search(e["inputs"]["case"], e["inputs"]["intent"])
    e["expected_typed_error"]["error_text_must_not_contain"] = sorted(
        e["leak_search"]["free_text_values"] + e["leak_search"]["closed_vocabulary_values"])
    b = probes["families"]["B"][0]
    b["leak_search"]["free_text_values"].append("high")
    errors = C.check_probes(probes, term_map, sha)
    assert any("identical outputs" in x for x in errors)
    assert any("declared typed error but the inputs validate" in x for x in errors)
    assert any("substring of a fixed output string" in x for x in errors)
    assert any("not exactly every case and intent value" in x for x in errors)


@pytest.mark.parametrize("mutate, needle", [
    # C1: the probe-only overlay is gone and family A uses the rule-0.2 pair only
    (lambda p: p.update(related_terms_overlay={"added_pairs": [["synintent_d1", "synintent_d2"]]}),
     "overlay map must be removed"),
    (lambda p: _probe_rec(p, "A-001")["inputs"]["profile"]["interventions"].update(value=["synintent_d1"]),
     "exactly d1/d2/d3"),
    (lambda p: _probe_rec(p, "A-001").update(related_terms="related-terms@rule-0.2+probe-family-A"),
     "rule-0.2 only"),
    # C4: family U record shape and code-point escapes
    (lambda p: _probe_rec(p, "U-04").pop("code_points"), "without code_points"),
    (lambda p: _probe_rec(p, "U-04")["code_points"][0].update(escaped="synintent_\\u006a\\u030c"),
     "does not round-trip"),
    (lambda p: _probe_rec(p, "U-03")["code_points"].pop(0), "does not cover every compared string"),
    (lambda p: p["families"]["U"].pop(), "family U ids differ"),
    (lambda p: _probe_rec(p, "U-06")["expected"].update(question_alignment="aligned"), "U table requires"),
    # C5: closed-vocabulary values exempt from the traceback surface only
    (lambda p: _probe_rec(p, "B-01")["leak_search"]["closed_vocabulary_surfaces"].pop(0), "traceback surface only"),
    (lambda p: _probe_rec(p, "B-01")["leak_search"]["free_text_surfaces"].pop(), "on every surface"),
    (lambda p: _probe_rec(p, "B-02")["leak_search"]["free_text_values"].append("female"), "split wrong"),
    # C7: accounting
    (lambda p: p["probe_accounting"].update(input_bearing=158), "probe accounting"),
    (lambda p: p["evaluation_plan"].update(sha256="d5c489e7"), "MAO-P3-EVAL@0.2.1"),
])
def test_the_checker_rejects_0_2_1_probe_mutations(tmp_path: Path, mutate, needle: str) -> None:
    out, gold, term_map, probes = _docs(tmp_path)
    sha = hashlib.sha256(B.canonical_bytes(term_map)).hexdigest()
    assert C.check_probes(probes, term_map, sha) == []
    mutate(probes)
    errors = C.check_probes(probes, term_map, sha)
    assert any(needle in e for e in errors), errors[:5]


def _s11_c6(gold: dict) -> dict:
    return next(p for p in gold["pairs"] if p["record_provenance"].get("variant") == "n_equal_to_different_intervention")


@pytest.mark.parametrize("value, needle", [
    ("syndrug_03", "both case and whitespace"),                 # no case or whitespace variation
    ("  SynOtherDrug_02\t", "not N-equal to the profile intervention"),  # the 0.2.0 reading
    ("  SynDrug_02_Analogue\t", "not N-equal to the profile intervention"),
])
def test_the_checker_enforces_the_c6_s11_variant(tmp_path: Path, value: str, needle: str) -> None:
    out, gold, term_map, probes = _docs(tmp_path)
    pair = _s11_c6(gold)
    pair["case"]["medications_and_doses"] = [value]
    errors = C.check_pairs(gold, term_map)
    assert any(needle in e for e in errors), errors[:5]


@pytest.mark.parametrize("mutate, needle", [
    (lambda g: g["errata"]["C2_rebuilt_counted_pairs"].update(count=28), "errata C2"),
    (lambda g: g["errata"]["C3_relevance_corrections"].pop(), "errata C3"),
    (lambda g: g["migration"]["code_changes_by_id"].pop("S3-00"), "code_changes_by_id ids differ"),
    (lambda g: g["migration"]["code_changes_by_id"]["S3-00"].update(
        renames=[["RC_INTERVENTION_MISMATCH", "RC_INTENT_PARTIAL"]]), "code_changes_by_id"),
    (lambda g: g["evaluation_plan"].pop("predecessor"), "MAO-P3-EVAL@0.2.1"),
    (lambda g: g["serialization"].update(ensure_ascii=True), "ensure_ascii"),
])
def test_the_checker_rejects_0_2_1_metadata_mutations(tmp_path: Path, mutate, needle: str) -> None:
    out, gold, term_map, probes = _docs(tmp_path)
    probes_sha = hashlib.sha256((out / B.PROBES_NAME).read_bytes()).hexdigest()
    map_sha = hashlib.sha256((out / B.MAP_NAME).read_bytes()).hexdigest()
    assert C.check_metadata(gold, map_sha, probes_sha) == []
    mutate(gold)
    errors = C.check_metadata(gold, map_sha, probes_sha)
    assert any(needle in e for e in errors), errors[:5]


def test_non_ascii_content_is_written_unescaped() -> None:
    raw = (B.DEFAULT_OUT_DIR / B.PROBES_NAME).read_bytes()
    assert "synintent_straße".encode("utf-8") in raw and not raw.endswith(b"\n")


def test_the_name_grammar_follows_contract_s4() -> None:
    assert C.is_name("start donepezil") and C.is_name("mrn-a12345") and C.is_name("  SynIntent_A ")
    for bad in ("donepezil 5 mg", "penicillin g", "a, b", "a and b", "12345", "x twice daily", "", "a/b"):
        assert not C.is_name(bad), bad
