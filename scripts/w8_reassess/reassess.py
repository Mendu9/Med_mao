"""Versioned, read-only reassessment v2 of the W8 reproduction (owner ruling E-2).

It recomputes every verdict with the assessment code of the authorized runner (``scripts.w8_repro.assess``), changing
exactly one thing: freshness check (i) is decided from row provenance (``provenance.provenance_problems``) instead of
byte equality with historical rows. Nothing is written into the reproduction namespace, the ledger, the anchors or the
original assessment record, which the output links by its committed blob digest. Every END of a cell is also checked
to be attributable to the authorized inference runner (its loaded-module record shows the reproduction modules at that
commit and no module problem).

    python -m scripts.w8_reassess.reassess --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from unittest import mock

from scripts.w8_reassess.provenance import provenance_problems
from scripts.w8_repro import assess as A
from scripts.w8_repro import freshness as F
from scripts.w8_repro import ledger as L
from scripts.w8_repro.runner import ANCHORS, REPO, Paths, default_paths, run_stop

SCHEMA = "mao.groupd.w8_repro_reassessment/2.0.0"
AUTHORIZED_RUNNER = "48f8d0db8f3852480aa88147d102cb3fa522db4f"
ORIGINAL = "reports/groupd/w8_reproduction/ASSESSMENT_v1_at_entry_1248.json"
ORIGINAL_COMMIT = "026e2c09f86159a5fb99222c3f277926bf01e6a4"  # F-6: pinned, never "latest"
RULING = "owner ruling E-2: freshness check (i) decided by row provenance, not byte equality"


def committed_blob_sha256(rel: str, commit: str) -> dict[str, str]:
    blob = subprocess.run(["git", "cat-file", "blob", f"{commit}:{rel}"], cwd=REPO, capture_output=True,
                          check=True).stdout
    return {"path": rel, "commit": commit, "blob_sha256": hashlib.sha256(blob).hexdigest()}


def attribution_problems(entries: list[dict[str, Any]], unit: str, runner: str = AUTHORIZED_RUNNER) -> list[str]:
    """The cell's work ENDs must show the reproduction modules loaded at the authorized runner commit."""
    problems: list[str] = []
    for e in entries:
        if e["kind"] != "END" or e.get("unit") != unit or e.get("outcome") == "refused_before_work":
            continue
        modules = e.get("modules") or {}
        repro = {k: v for k, v in modules.items() if k.startswith("scripts/w8_repro/")}
        if not repro:
            problems.append(f"attempt {e.get('attempt')}: END records no reproduction module")
        if any(v.get("pinned_at") != runner or v.get("blob") != v.get("expected_blob") for v in repro.values()):
            problems.append(f"attempt {e.get('attempt')}: a reproduction module was not the authorized runner's")
        if e.get("module_problems"):
            problems.append(f"attempt {e.get('attempt')}: module problems recorded")
    return problems


def _corrected_check(entries: list[dict[str, Any]], unit: str, raw: Path,
                     extra: list[str]) -> Callable[..., F.Freshness]:
    original = F.check_cell

    def check_cell(**kwargs: Any) -> F.Freshness:
        kwargs["historical_raw"] = None  # only the byte-equality proxy for (i) is disabled
        result = original(**kwargs)
        result.problems = provenance_problems(entries, unit, raw) + extra + result.problems
        return result

    return check_cell


def reassess(paths: Paths, anchors_file: Path = ANCHORS) -> dict[str, Any]:
    pending, verified = A.matrix()
    ledger = L.Ledger(paths.ledger)
    recorded = [json.loads(x) for x in anchors_file.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if anchors_file.exists() else []
    integrity = A.ledger_integrity(ledger, recorded)
    verdicts: dict[str, Mapping[str, Any]] = {}
    stopped = None
    attribution: dict[str, list[str]] = {}
    if integrity:
        for cell in pending:
            verdicts[cell.name] = {"cell": cell.name, "verdict": A.NOT_MEASURABLE, "measures": None,
                                   "reasons": [f"ledger integrity: {p}" for p in integrity]}
    else:
        entries = ledger.entries()
        stopped = run_stop(ledger)
        ids = A.all_response_ids(paths, pending)
        for cell in pending:
            attribution[cell.name] = attribution_problems(entries, cell.name)
            check = _corrected_check(entries, cell.name, paths.raw(cell.unit), attribution[cell.name])
            with mock.patch.object(A, "check_cell", check):
                verdicts[cell.name] = A.assess_cell(paths, ledger, cell, stopped=stopped, all_ids=ids)
    report = A.coverage(verdicts, [c.name for c in pending], [c.name for c in verified], stopped_by=stopped)
    return {"schema": SCHEMA, "version": 2, "supersedes_for_check_i": committed_blob_sha256(ORIGINAL, ORIGINAL_COMMIT),
            "scope_note": ("provenance relies on the hash-chained ledger and its anchors as verified by ledger_integrity; the anchors' commit history and ancestry are verified separately by the independent assessment (F-4)"),
            "basis": RULING, "inference_runner": AUTHORIZED_RUNNER, "attribution_problems": attribution,
            **report, "ledger": {"entries": len(ledger.entries()) if not integrity else None,
                                 "integrity_problems": integrity, "anchors": recorded},
            "run_stop": stopped, "preflight": A.preflight_report(ledger) if not integrity else None,
            "accounting": A.accounting(paths),
            "counts": dict(Counter(str(v["verdict"]) for v in report["cells"].values()))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    text = json.dumps(reassess(default_paths()), indent=1, sort_keys=True) + "\n"
    Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
