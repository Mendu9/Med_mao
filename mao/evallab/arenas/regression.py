"""Phase-1 regression runs: each registered Phase-1 corpus, run through its own unchanged CI suite (R3).

One run = ``pytest <suite>`` in a subprocess at a clean tracked tree, read back from its JUnit XML,
written as one RE-1 run file (identifiers and counts only) and one native EXP-1 record in the Privacy or
Safety arena. The selection rule is fixed here, before any run: the gate is RETAINED only if every
collected test passed (no failure, no error, at least one test) AND the suite's files are byte-identical
to the baseline ``e653825`` (``git diff --quiet``). Anything else is HOLD - a red or weakened Phase-1 gate
is never recorded as retained. Wall time is recorded with ``timing_valid: false``: it is not latency
evidence (S1, Join window only).

An owner-authorised successor version of a corpus (``SUCCESSORS``) moves that corpus's baseline to the commit that
carries the revision and is registered outside the frozen W9 lab; the 1.0.0 records stay the registration of record
for ``e653825``, and nothing else about the rule changes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from mao.evallab.arenas.datasets import PHASE1_CORPORA, PHASE1_SUITES, stored_registry
from mao.evallab.canonical import REPO_ROOT, write_canonical
from mao.evallab.datasets import DatasetRecord
from mao.evallab.experiment import EXPERIMENT_SCHEMA, validate
from mao.evallab.identity import ComponentIdentity, format_identity
from mao.evallab.metrics import rate
from mao.evallab.runner import git_head
from mao.evallab.runs import RunWriter, environment, new_run_id

BASELINE_SHA = "e653825035e5190fff950d3f82e276ac207753d5"
CONTRACT_REF = "MAO-P2-W9D3@1.0.0"

#: Owner-authorised successor corpus versions, append-only: dataset_id -> (version, baseline commit carrying the
#: revision, registration record). phase1-privacy-corpus@1.1.0: ADV20-5, owner ruling "Phase-3 Entry Ratification,
#: Safe Publication and Cloud Pilot" s.5. phase1-safety-corpus@1.1.0 and phase1-injection-corpus@1.1.0: owner
#: instruction of 2026-12-11 (the P04C and P04D decisions contradict three files of 1.0.0).
#: phase1-privacy-corpus@1.2.0 supersedes 1.1.0 (its record is kept at reports/p3/datasets/, its revision at
#: 4704754): owner rulings 2026-12-20 on the privacy stop, six files revised at 1db8ad7.
#: phase1-privacy-corpus@1.3.0 supersedes 1.2.0 (its record is kept, its revision at 1db8ad7): owner ruling
#: 2026-12-20 (PDF uploads off for release 1), the pypdf 7.3.0 clinical_interleaved cases strict xfail at 4ab71d7.
#: phase1-privacy-corpus@1.4.0 supersedes 1.3.0 (its record is kept, its revision at 4ab71d7): senior reviewer's rulings
#: 2026-12-24/25 (A27), the corrected page generator, 3 of 1,417 expected failures left, the unread pages apart, at 935400b.
SUCCESSORS: dict[str, tuple[str, str, str]] = {
    "phase1-privacy-corpus": ("1.4.0", "935400bcc944b907ec349e0e6d51e12c17a5135c",
                              "reports/p3/datasets/phase1-privacy-corpus@1.4.0.json"),
    "phase1-safety-corpus": ("1.1.0", "f11d4d537d4b98d4e8522084a2e59425f40e2613",
                             "reports/p3/datasets/phase1-safety-corpus@1.1.0.json"),
    "phase1-injection-corpus": ("1.1.0", "f11d4d537d4b98d4e8522084a2e59425f40e2613",
                                "reports/p3/datasets/phase1-injection-corpus@1.1.0.json"),
}


class RegressionError(RuntimeError):
    """A regression run cannot be recorded as evidence (dirty tree, unregistered corpus, unreadable result)."""


def junit_counts(xml_path: Path) -> dict[str, int]:
    root = ET.parse(xml_path).getroot()  # our own pytest output
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    total = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    total["passed"] = total["tests"] - total["failures"] - total["errors"] - total["skipped"]
    return total


def suite_unchanged(paths: list[str], root: Path = REPO_ROOT, baseline: str = BASELINE_SHA) -> bool:
    """True iff the suite's files are byte-identical to the baseline (tracked diff empty, nothing untracked)."""
    diff = subprocess.run(["git", "diff", "--quiet", baseline, "--", *paths], cwd=root, check=False)
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--", *paths], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
    return diff.returncode == 0 and not untracked


def baseline_for(dataset_id: str) -> str:
    """The commit a corpus's gate files must be byte-identical to: its successor's revision, else ``e653825``."""
    successor = SUCCESSORS.get(dataset_id)
    return successor[1] if successor else BASELINE_SHA


def current_record(dataset_id: str, lab: Path, root: Path = REPO_ROOT) -> DatasetRecord:
    """The registered version the gate runs against: the successor record if there is one, else the stored 1.0.0."""
    successor = SUCCESSORS.get(dataset_id)
    if successor is not None:
        record = DatasetRecord.from_dict(json.loads((root / successor[2]).read_text(encoding="utf-8")))
        if (record.dataset_id, record.version) != (dataset_id, successor[0]):
            raise RegressionError(f"{successor[2]} does not register {dataset_id}@{successor[0]}")
        return record
    stored = next((r for r in stored_registry(lab).all() if r.dataset_id == dataset_id), None)
    if stored is None:
        raise RegressionError(f"{dataset_id} is not registered; run `w9_lab.py datasets` first")
    return stored


def gate_identity(dataset_id: str, sha256: str) -> str:
    return format_identity(ComponentIdentity("policy", f"{dataset_id}-gate", "1.0.0", sha256[:12]))


def decide(counts: dict[str, int], unchanged: bool) -> str:
    green = counts["tests"] > 0 and counts["failures"] == 0 and counts["errors"] == 0
    return "RETAIN_INCUMBENT" if green and unchanged else "HOLD"


def run_one(dataset_id: str, lab: Path, root: Path = REPO_ROOT, *, timeout_s: int = 3600) -> dict[str, Any]:
    arena = next(a for d, a, _ in PHASE1_CORPORA if d == dataset_id)
    suite = PHASE1_SUITES[dataset_id]
    record = current_record(dataset_id, lab, root)
    baseline = baseline_for(dataset_id)
    sha, dirty = git_head(root)
    if dirty:
        raise RegressionError("tracked tree is dirty: a regression record must name the code it ran")
    paths = [s.path for s in record.sources]
    unchanged = suite_unchanged(paths, root, baseline)
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "junit.xml"
        started = time.perf_counter()
        proc = subprocess.run([sys.executable, "-m", "pytest", suite, "-p", "no:cacheprovider", "-q",
                               f"--junitxml={xml}"], cwd=root, capture_output=True, text=True, timeout=timeout_s,
                              check=False)
        wall_ms = 1000.0 * (time.perf_counter() - started)
        if not xml.is_file():
            raise RegressionError(f"pytest {suite} wrote no JUnit XML (exit {proc.returncode})")
        counts = junit_counts(xml)
    experiment_id = f"exp:{arena}/phase1-regression.{dataset_id}@1"
    env = environment()
    run_id = new_run_id()
    writer = RunWriter(lab.parent / "runs" / f"{arena}_phase1-regression.{dataset_id}__{run_id}.jsonl",
                       kind="evaluation", workflow="phase1_regression", git_sha=sha, dirty=dirty, run_id=run_id,
                       identities={"dataset": record.identity("all")}, environment_block=env,
                       contract_ref=CONTRACT_REF, experiment_id=experiment_id)
    decision = decide(counts, unchanged)
    writer.event("verification.completed", {
        "verifier_id": "pytest", "level": "L2", "passed": decision == "RETAIN_INCUMBENT", "suite": suite,
        "n_tests": counts["tests"], "n_passed": counts["passed"], "n_failed": counts["failures"],
        "n_errors": counts["errors"], "n_skipped": counts["skipped"], "suite_unchanged_vs_baseline": unchanged,
        "pytest_exit_code": proc.returncode})
    run_ref = writer.complete("SUCCEEDED" if decision == "RETAIN_INCUMBENT" else "FAILED", wall_ms)
    gate = gate_identity(dataset_id, record.sha256)
    exp = {
        "schema": EXPERIMENT_SCHEMA, "origin": "native", "experiment_id": experiment_id, "arena": arena,
        "question": f"Is the Phase-1 gate {suite} green on its registered corpus, and unchanged since the baseline?",
        "dataset": record.identity("all"), "candidates": [gate],
        "manifests": {"corpus": record.identity()}, "code_sha": sha, "environment": env,
        "metrics": {gate: {"all": {"phase1.pass_rate": rate(counts["passed"], counts["tests"] - counts["skipped"])}}},
        "counts": counts, "suite": suite, "suite_unchanged_vs_baseline": unchanged, "baseline_sha": baseline,
        "latency_resources_cost": {"status": "NOT_MEASURED",
                                   "reason": "latency/resource numbers only from the Join serial window (S1)"},
        "decision": decision,
        "rationale": ("rule fixed before the run (mao/evallab/arenas/regression.py): RETAIN only if every collected "
                      f"test passed and {suite} is byte-identical to {baseline[:7]}; observed "
                      f"{counts['passed']}/{counts['tests']} passed, {counts['failures']} failed, "
                      f"{counts['errors']} errors, {counts['skipped']} skipped; unchanged={unchanged}"),
        "limitations": ["synthetic Phase-1 fixtures only; real-record behaviour is outside this phase "
                        "(pessimism-delta register)",
                        "pass rate is over this suite's own tests, not over independent corpus items"],
        "residual_destination": "re-run at the wave head (L2) and at the Group-D Join (L4)",
        "run_refs": [run_ref], "selection_rule_declared_at": sha,
    }
    validate(exp)
    write_canonical(lab / "regression" / f"{dataset_id}.experiment.json", exp)
    return {"experiment_id": experiment_id, "decision": decision, "counts": counts, "unchanged": unchanged,
            "run_ref": run_ref}


def run_all(lab: Path, root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Serially: one suite at a time (one heavy process locally)."""
    return [run_one(dataset_id, lab, root) for dataset_id, _, _ in PHASE1_CORPORA]


__all__ = ["BASELINE_SHA", "SUCCESSORS", "RegressionError", "baseline_for", "current_record", "decide",
           "gate_identity", "junit_counts", "run_all", "run_one", "suite_unchanged"]
