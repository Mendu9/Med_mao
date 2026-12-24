"""L9A: every required arena registered with datasets, incumbents and history; datasets pinned and
re-derived; the Phase-1 gate registered by reference, unchanged and green."""
from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from mao.evallab import experiment
from mao.evallab.arenas import datasets as ds
from mao.evallab.arenas import regression, spec
from mao.evallab.arenas.build import build_arenas
from mao.evallab.canonical import (
    REPO_ROOT,
    SourcePin,
    SourceTamperedError,
    digest_of,
    normalised_bytes,
    read_pinned,
)
from mao.evallab.datasets import DatasetError, DatasetRecord, DatasetRegistry
from mao.evallab.history import resolve_pointer
from mao.evallab.runs import read_run
from mao.evallab.store import load_store

LAB = REPO_ROOT / "reports" / "w9" / "lab"


@pytest.fixture(scope="module")
def arenas() -> dict:
    return json.loads((LAB / "arenas.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def stored() -> list[DatasetRecord]:
    return ds.stored_registry(LAB).all()


# --------------------------------------------------------------------------- arenas present


def test_every_required_arena_is_registered(arenas: dict) -> None:
    names = {a["name"] for a in arenas["arenas"].values()}
    assert set(spec.REQUIRED_ARENA_NAMES) <= names
    assert arenas["required_arena_names"] == list(spec.REQUIRED_ARENA_NAMES)
    for slug, a in arenas["arenas"].items():
        assert {"incumbent", "datasets", "benchmarks", "experiments", "decisions", "comparisons", "history"} <= set(a)
        assert a["incumbent"]["values"] or a["incumbent"]["note"], slug
        if slug != "router":  # fed by W8 at the Join: no dataset in W9 by design
            assert a["datasets"] or a["corpora"], f"{slug} has no dataset"
    assert arenas["arenas"]["router"]["incumbent"]["note"].startswith("fed by W8 at the Group-D Join")


def test_arenas_json_rebuilds_byte_identically_from_the_store(tmp_path: Path) -> None:
    shutil.copytree(LAB.parent, tmp_path / "w9")
    lab = tmp_path / "w9" / "lab"
    build_arenas(lab)
    for name in ("arenas.json", "benchmarks.json"):
        assert normalised_bytes(lab / name) == normalised_bytes(LAB / name), name  # autocrlf-safe


def test_every_imported_record_is_placed_in_exactly_one_arena(arenas: dict) -> None:
    store = load_store()
    assert arenas["unassigned"] == {"decisions": [], "comparisons": []}
    assert arenas["invalid"] == {} == store.invalid
    placed = [rid for a in arenas["arenas"].values() for rid in a["decisions"]]
    assert sorted(placed) == sorted(store.decisions) and len(placed) == len(set(placed))
    n_cmp = sum(len(json.loads(p.read_text("utf-8"))) for p in (LAB / "imported").rglob("comparisons/*.json"))
    assert sum(len(a["comparisons"]) for a in arenas["arenas"].values()) == n_cmp
    for slug, a in arenas["arenas"].items():
        # an experiment-id arena another wave wrote is placed by the declared alias (Group-D Join), nothing else
        prefixes = (f"exp:{slug}/", *(f"exp:{alias}/" for alias, target in arenas["arena_aliases"].items()
                                      if target == slug))
        assert all(e["experiment_id"].startswith(prefixes) for e in a["experiments"])


def test_an_unknown_record_is_reported_not_guessed() -> None:
    unknown = {"kind": "evidence", "source": {"path": "reports/w6/DECISIONS.md"},
               "table": {"heading": "Misc", "header": ["x", "y"]}, "cells": {"x": "zzz", "y": "qqq"}}
    assert spec.decision_arena(unknown) is None
    assert spec.comparison_arena({"source": {"path": "reports/elsewhere/x.json"}, "candidate": "A"}) is None


def test_label_column_not_sorted_key_decides() -> None:
    row = {"kind": "residual", "source": {"path": "reports/w7/DECISIONS.md"},
           "table": {"heading": "Residuals", "header": ["id", "what", "destination"]},
           "cells": {"destination": "P2-14", "id": "W7-R2", "what": "legacy chunk text"}}
    assert spec.decision_arena(row) == "reranking"  # by the id label, not the alphabetically first cell


def test_incumbents_resolve_from_the_pinned_package_manifest(arenas: dict) -> None:
    for slug, a in arenas["arenas"].items():
        src = a["incumbent"]["source"]
        if src is None:
            continue
        doc = json.loads(read_pinned(SourcePin.from_dict(src)).decode("utf-8"))
        for pointer, value in a["incumbent"]["values"].items():
            assert resolve_pointer(doc, pointer) == value, (slug, pointer)
    src = next(a["incumbent"]["source"] for a in arenas["arenas"].values() if a["incumbent"]["source"])
    with pytest.raises(SourceTamperedError):
        read_pinned(SourcePin.from_dict({**src, "sha256": "0" * 64}))


# --------------------------------------------------------------------------- datasets


def test_stored_datasets_re_derive_from_their_sources(stored: list[DatasetRecord]) -> None:
    rebuilt, pending = ds.build_records()
    # a superseded corpus re-derives as its owner-authorised successor; its 1.0.0 record is checked against the
    # original baseline's blobs instead (test_phase1_corpus_1_0_0_is_preserved_byte_identically_at_the_original_baseline)
    current = [regression.current_record(r.dataset_id, LAB) if r.dataset_id in regression.SUCCESSORS else r
               for r in stored]
    assert sorted((r.dataset_id, r.sha256) for r in rebuilt) == sorted((r.dataset_id, r.sha256) for r in current)
    for record in current:
        for pin in record.sources:
            read_pinned(pin)  # SourceTamperedError if any source changed since registration
    frozen = (REPO_ROOT / ds.W9_EVALSET).is_file()
    assert [p["dataset_id"] for p in pending] == ([] if frozen else ["w9-evalset"])
    assert any(r.dataset_id == "w9-evalset" for r in stored) is frozen


def test_frozen_w9_set_is_registered_with_its_committed_digest(stored: list[DatasetRecord]) -> None:
    from scripts.w9_evalset import load_frozen

    record = next(r for r in stored if r.dataset_id == "w9-evalset")
    frozen = load_frozen()
    assert record.sha256 == frozen["evalset_sha256"]
    assert sum(record.splits.values()) == len(frozen["questions"])
    assert set(record.splits) == {"tuning", "held_out"}


def test_w7s1_identity_is_the_one_the_imported_matrix_cites(stored: list[DatasetRecord]) -> None:
    w7s1 = next(r for r in stored if r.dataset_id == "w7s1-evalset")
    matrix = json.loads((REPO_ROOT / "reports/w7/promotion/retrieval_decision_matrix.json").read_text("utf-8"))
    cited = {(row.get("dataset") or {}).get("evalset_sha256") for row in matrix["rows"]} - {None}
    assert cited == {w7s1.sha256}
    assert sum(w7s1.splits.values()) == 68


def test_a_tampered_self_digest_is_refused() -> None:
    doc = json.loads((REPO_ROOT / "reports/w7s1/evalset/evalset.json").read_text("utf-8"))
    assert ds._self_digest(doc, "w7s1") == doc["evalset_sha256"]
    doc["questions"][0]["question"] += " "
    with pytest.raises(DatasetError):
        ds._self_digest(doc, "w7s1")


def test_a_changed_dataset_is_a_new_version_never_an_edit(stored: list[DatasetRecord]) -> None:
    registry = DatasetRegistry(stored)
    changed = dataclasses.replace(stored[0], sha256="f" * 64)
    with pytest.raises(DatasetError, match="new version"):
        registry.register(changed)


def test_benchmark_v1_fingerprint_is_re_derived(tmp_path: Path) -> None:
    from mao.eval.benchmark_contract import from_json_obj

    doc = json.loads((REPO_ROOT / "mao/data/benchmark_v1.json").read_text("utf-8"))
    assert ds.benchmark_v1(REPO_ROOT).sha256 == doc["fingerprint"]
    doc["queries"] = doc["queries"][1:]
    with pytest.raises(ValueError):
        from_json_obj(doc)


def _w9_root(tmp_path: Path, doc: dict | None) -> Path:
    if doc is not None:
        target = tmp_path / ds.W9_EVALSET
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(doc), encoding="utf-8")
    return tmp_path


def test_w9_set_is_pending_until_frozen_and_its_digest_is_checked(tmp_path: Path) -> None:
    assert ds.w9_evalset(_w9_root(tmp_path / "a", None))["status"] == "PENDING"
    body = {"frozen": False, "questions": [{"question_id": "q1", "split": "tuning", "category": "C-AB"}]}
    assert ds.w9_evalset(_w9_root(tmp_path / "b", body))["status"] == "PENDING"
    frozen = {**body, "frozen": True}
    frozen["evalset_sha256"] = digest_of(frozen)
    record = ds.w9_evalset(_w9_root(tmp_path / "c", frozen))
    assert isinstance(record, DatasetRecord) and record.sha256 == frozen["evalset_sha256"]
    assert record.categories == {"C-AB": {"tuning": 1}}
    with pytest.raises(DatasetError):
        ds.w9_evalset(_w9_root(tmp_path / "d", {**frozen, "evalset_sha256": "0" * 64}))


def test_pins_digest_moves_with_one_byte(tmp_path: Path) -> None:
    f = tmp_path / "corpus.py"
    f.write_text("CASES = ('a',)\n", encoding="utf-8")
    before = ds.pins_digest(ds._pins(["corpus.py"], tmp_path))
    f.write_text("CASES = ('b',)\n", encoding="utf-8")
    assert ds.pins_digest(ds._pins(["corpus.py"], tmp_path)) != before


# --------------------------------------------------------------------------- the Phase-1 gate


@pytest.mark.parametrize("dataset_id", [d for d, _, _ in ds.PHASE1_CORPORA])
def test_phase1_corpus_is_registered_by_reference_and_unchanged(dataset_id: str,
                                                                stored: list[DatasetRecord]) -> None:
    record = next(r for r in stored if r.dataset_id == dataset_id)
    suite = ds.PHASE1_SUITES[dataset_id]
    assert record.kind == "adversarial" and record.digest_rule == ds.PINS_RULE
    assert any(p.path.startswith(f"{suite}/") for p in record.sources)
    assert record.sha256 == ds.pins_digest(record.sources)
    # an owner-authorised successor version moves the baseline; the stored 1.0.0 record stays the one at e653825
    current = regression.current_record(dataset_id, LAB)
    assert regression.suite_unchanged([p.path for p in current.sources], baseline=regression.baseline_for(dataset_id)),         f"{suite} differs from its registered baseline"


@pytest.mark.parametrize("dataset_id", [d for d, _, _ in ds.PHASE1_CORPORA])
def test_phase1_corpus_1_0_0_is_preserved_byte_identically_at_the_original_baseline(dataset_id: str,
                                                                                     stored: list[DatasetRecord]) -> None:
    record = next(r for r in stored if r.dataset_id == dataset_id)
    assert record.version == "1.0.0"
    assert regression.suite_unchanged([p.path for p in record.sources], baseline=regression.BASELINE_SHA) or         dataset_id in regression.SUCCESSORS
    for pin in record.sources:
        blob = subprocess.run(["git", "rev-parse", f"{regression.BASELINE_SHA}:{pin.path}"], cwd=REPO_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
        assert blob == pin.git_blob, f"{pin.path} at {regression.BASELINE_SHA[:7]} no longer matches 1.0.0"


def _privacy_1_1_0() -> DatasetRecord:
    return DatasetRecord.from_dict(json.loads(
        (REPO_ROOT / "reports/p3/datasets/phase1-privacy-corpus@1.1.0.json").read_text(encoding="utf-8")))


def test_phase1_privacy_corpus_1_1_0_is_the_narrow_adv20_5_successor(stored: list[DatasetRecord]) -> None:
    """Owner ruling (Phase-3 entry) s.5: 1.1.0 changes exactly the two files of 1.0.0 that pinned the ADV20-5 inert
    behaviour (the strict-xfail pin, and the seam test that pinned `vitals` as non-overridable), and nothing else.
    Superseded by 1.2.0; its record is kept and still checked, against its own revision at 4704754."""
    old = next(r for r in stored if r.dataset_id == "phase1-privacy-corpus")
    new = _privacy_1_1_0()
    assert (new.dataset_id, new.version, new.kind, new.digest_rule) == ("phase1-privacy-corpus", "1.1.0", old.kind,
                                                                       old.digest_rule)
    assert new.sha256 == ds.pins_digest(new.sources) != old.sha256
    for pin in new.sources:
        blob = subprocess.run(["git", "rev-parse", f"47047545567b22f002adeaabda0e1b76bb4e245d:{pin.path}"],
                              cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        assert blob == pin.git_blob, f"{pin.path} at 4704754 no longer matches 1.1.0"
    before, after = {p.path: p for p in old.sources}, {p.path: p for p in new.sources}
    assert set(before) == set(after)
    assert [path for path in sorted(after) if after[path] != before[path]] == [
        "tests/trust/test_resupply_advice_is_honoured.py", "tests/trust/test_the_account_measures_the_shipped_projection.py"]


def _privacy_1_2_0() -> DatasetRecord:
    return DatasetRecord.from_dict(json.loads(
        (REPO_ROOT / "reports/p3/datasets/phase1-privacy-corpus@1.2.0.json").read_text(encoding="utf-8")))


def test_phase1_privacy_corpus_1_2_0_is_the_narrow_privacy_stop_successor() -> None:
    """Owner rulings 2026-12-20: 1.2.0 changes exactly the six files of 1.1.0 that the privacy-stop fix needs (the
    two G-12 tests, the non-vacuity control, and five files' invented addresses), and nothing else. Superseded by
    1.3.0; its record is kept and still checked, against its own revision at 1db8ad7."""
    old = _privacy_1_1_0()
    new = _privacy_1_2_0()
    assert (new.dataset_id, new.version, new.kind, new.digest_rule) == ("phase1-privacy-corpus", "1.2.0", old.kind,
                                                                       old.digest_rule)
    assert new.sha256 == ds.pins_digest(new.sources) != old.sha256
    for pin in new.sources:
        blob = subprocess.run(["git", "rev-parse", f"1db8ad7c916457fb754d580b131a8b03c54d3200:{pin.path}"],
                              cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        assert blob == pin.git_blob, f"{pin.path} at 1db8ad7 no longer matches 1.2.0"
    before, after = {p.path: p for p in old.sources}, {p.path: p for p in new.sources}
    assert set(before) == set(after)
    assert [path for path in sorted(after) if after[path] != before[path]] == [
        "tests/core/pdf_layout_generator.py", "tests/trust/holdout.py", "tests/trust/test_canonical_identifier_forms.py",
        "tests/trust/test_handoff_coverage_is_measured.py", "tests/trust/test_predecessor_reproductions.py",
        "tests/trust/test_structured_identifiers_still_redact.py"]


def test_phase1_privacy_corpus_1_3_0_is_the_uploads_off_successor() -> None:
    """Owner ruling 2026-12-20 (PDF uploads off for release 1): 1.3.0 changes exactly test_refusal_integrity.py and
    adds pypdf_glued_cells.py, the strict xfails of the pypdf 7.3.0 clinical_interleaved cases, and nothing else."""
    old = _privacy_1_2_0()
    new = regression.current_record("phase1-privacy-corpus", LAB)
    assert (new.dataset_id, new.version, new.kind, new.digest_rule) == ("phase1-privacy-corpus", "1.3.0", old.kind,
                                                                       old.digest_rule)
    assert new.sha256 == ds.pins_digest(new.sources) != old.sha256
    assert new.sources == tuple(ds._pins([p.path for p in new.sources], REPO_ROOT)), "1.3.0 no longer matches the tree"
    before, after = {p.path: p for p in old.sources}, {p.path: p for p in new.sources}
    assert sorted(set(after) - set(before)) == ["tests/trust/pypdf_glued_cells.py"] and set(before) <= set(after)
    assert [path for path in sorted(before) if after[path] != before[path]] == ["tests/trust/test_refusal_integrity.py"]


@pytest.mark.parametrize("dataset_id, changed", [
    ("phase1-safety-corpus", ["tests/safety/test_verification_failure_posture.py",
                              "tests/safety/test_verification_node.py"]),
    ("phase1-injection-corpus", ["tests/guardrails/test_output_guardrails.py"]),
])
def test_phase1_safety_and_injection_1_1_0_are_the_narrow_p04_successors(dataset_id: str, changed: list[str],
                                                                         stored: list[DatasetRecord]) -> None:
    """Owner instruction 2026-12-11: 1.1.0 changes only what the P04C and P04D decisions require; nothing is added."""
    old = next(r for r in stored if r.dataset_id == dataset_id)
    new = regression.current_record(dataset_id, LAB)
    assert (new.dataset_id, new.version, new.kind, new.digest_rule) == (dataset_id, "1.1.0", old.kind, old.digest_rule)
    assert new.sha256 == ds.pins_digest(new.sources) != old.sha256
    assert new.sources == tuple(ds._pins([p.path for p in new.sources], REPO_ROOT)), "1.1.0 no longer matches the tree"
    before, after = {p.path: p for p in old.sources}, {p.path: p for p in new.sources}
    assert set(before) == set(after)
    assert [path for path in sorted(after) if after[path] != before[path]] == changed


@pytest.mark.parametrize("dataset_id", [d for d, _, _ in ds.PHASE1_CORPORA])
def test_phase1_regression_is_a_green_exp1_record(dataset_id: str, stored: list[DatasetRecord]) -> None:
    path = LAB / "regression" / f"{dataset_id}.experiment.json"
    exp = json.loads(path.read_text(encoding="utf-8"))
    record = next(r for r in stored if r.dataset_id == dataset_id)
    assert experiment.problems(exp) == []
    assert exp["origin"] == "native" and exp["dataset"] == record.identity("all")
    assert exp["decision"] == "RETAIN_INCUMBENT" and exp["suite_unchanged_vs_baseline"] is True
    counts = exp["counts"]
    assert counts["tests"] > 0 and counts["failures"] == 0 and counts["errors"] == 0
    assert exp["candidates"] == [regression.gate_identity(dataset_id, record.sha256)]
    run_id = exp["run_refs"][0].split(":", 1)[1]
    (run_file,) = (LAB.parent / "runs").glob(f"*{dataset_id}__{run_id}.jsonl")
    header, events = read_run(run_file)
    assert header["code"] == {"git_sha": exp["code_sha"], "dirty": False}
    verdict = next(e for e in events if e["type"] == "verification.completed")["attrs"]
    assert verdict["n_tests"] == counts["tests"] and verdict["passed"] is True
    assert events[-1]["attrs"]["timing_valid"] is False  # wall time outside the Join window is not evidence


def test_the_regression_rule_never_retains_a_red_or_weakened_gate() -> None:
    green = {"tests": 10, "failures": 0, "errors": 0, "skipped": 0, "passed": 10}
    assert regression.decide(green, unchanged=True) == "RETAIN_INCUMBENT"
    assert regression.decide(green, unchanged=False) == "HOLD"
    assert regression.decide({**green, "failures": 1}, unchanged=True) == "HOLD"
    assert regression.decide({**green, "errors": 1}, unchanged=True) == "HOLD"
    assert regression.decide({**green, "tests": 0, "passed": 0}, unchanged=True) == "HOLD"


def test_junit_counts(tmp_path: Path) -> None:
    xml = tmp_path / "j.xml"
    xml.write_text('<testsuites><testsuite tests="5" failures="1" errors="1" skipped="1"/></testsuites>',
                   encoding="utf-8")
    assert regression.junit_counts(xml) == {"tests": 5, "failures": 1, "errors": 1, "skipped": 1, "passed": 2}
