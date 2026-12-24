"""EV-3 gold is constructible (D2), deterministic and equal to a fresh build (MAO-P3-APPLICABILITY@0.1.4)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from scripts.ev3 import build_gold as B
from scripts.ev3 import check_constructibility as C


def _committed() -> tuple[bytes, bytes]:
    return ((B.DEFAULT_OUT_DIR / B.GOLD_NAME).read_bytes(), (B.DEFAULT_OUT_DIR / B.MAP_NAME).read_bytes())


def test_the_committed_gold_passes_the_constructibility_check() -> None:
    assert C.main([]) == 0


def test_two_builds_are_byte_identical(tmp_path: Path) -> None:
    first = B.write(tmp_path / "a")
    second = B.write(tmp_path / "b")
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]


def test_the_committed_gold_equals_a_fresh_build(tmp_path: Path) -> None:
    gold_path, map_path = B.write(tmp_path)
    assert (gold_path.read_bytes(), map_path.read_bytes()) == _committed()


def test_the_committed_files_are_canonical_json() -> None:
    for raw in _committed():
        assert B.canonical_bytes(json.loads(raw.decode("utf-8"))) == raw


def test_the_checker_rejects_shape_violations() -> None:
    gold, term_map = B.build()
    assert C.check(gold, term_map) == []

    broken = copy.deepcopy(gold)
    s0 = next(p for p in broken["pairs"] if p["stratum"] == "S0")
    s0["profile"] = None
    s0["expected"]["reason_codes"].append("RC_OUTCOME_MISMATCH")
    s0["expected"]["reason_codes"].sort()
    errors = C.check(broken, term_map)
    assert any("profile None outside S7" in e for e in errors)
    assert any("outcome codes" in e for e in errors)

    broken = copy.deepcopy(gold)
    s1 = next(p for p in broken["pairs"] if p["stratum"] == "S1a")
    s1["profile"]["severity"] = {"value": [], "provenance": "curated"}  # an absent attribute encoded as empty
    s1["profile"]["doses"]["provenance"] = "extracted:x@1"
    errors = C.check(broken, term_map)
    assert any("severity present but not a non-empty list" in e for e in errors)
    assert any("doses provenance" in e for e in errors)

    broken = copy.deepcopy(gold)
    broken["pairs"] = [p for p in broken["pairs"] if p["stratum"] != "S9"][:]
    s3 = next(p for p in broken["pairs"] if p["stratum"] == "S3")
    s3["profile"]["interventions"]["value"] = [s3["case"]["medications_and_doses"][0] + "_analogue"]
    errors = C.check(broken, term_map)
    assert any("count S9=0" in e for e in errors)
    assert any("related under the map" in e for e in errors)


def test_counts_meet_the_ratified_minimum() -> None:
    gold = json.loads(_committed()[0])
    counts = gold["counts_per_stratum"]
    assert gold["total_pairs"] >= 355 and counts["S10"] >= 30
    assert all(counts[f"S10-P{n}"] >= 5 for n in range(1, 7))
    assert gold["adversarial_counted_in_minimum"] is False
    assert all(p["stratum"] == "ADV" for p in gold["adversarial_pairs"])
