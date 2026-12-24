"""W10 / O1X: import the tracked W4-W7S1 run records into RE-1.

``index``   (default) imports every catalogued record in memory and writes ``reports/w10/imported_runs.json``:
            per run its source, label, run id, kind, workflow, event count, terminal state and the sha256
            of its canonical RE-1 lines - the evidence that the history imports, and that it imports the
            same way each time. No run file is written.
``write``   additionally writes each run as ``<out>/<run_id>.jsonl`` (default ``MAO_RUN_DIR``) for the Run
            Explorer. A run file that already exists is left as it is (run files are append-only).

Reads tracked files only; no network, no model, no vector store.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from mao.observability import explorer  # noqa: E402
from mao.observability.importers import NOT_IMPORTED, ImportedRun, import_all  # noqa: E402
from mao.observability.writer import render_lines, write_run  # noqa: E402

INDEX_PATH = _REPO_ROOT / "reports" / "w10" / "imported_runs.json"
INDEX_SCHEMA = "mao.reports.w10.imported_runs/1.0.0"


def run_digest(imported: ImportedRun) -> str:
    run = imported.run
    lines = render_lines(run.header, [e.as_dict() for e in run.events])
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


def build_index(runs: list[ImportedRun]) -> dict[str, Any]:
    return {
        "schema": INDEX_SCHEMA,
        "what": "tracked W4-W7S1 run records projected into RE-1 (mao.observability.importers); history unchanged",
        "runs": [{
            "source_id": item.source_id, "wave": item.wave, "label": item.label, "run_id": item.run.run_id,
            "kind": item.run.header.kind, "workflow": item.run.header.workflow,
            "n_events": len(item.run.events), "terminal_state": explorer.terminal_state(item.run)["state"],
            "sha256": run_digest(item),
        } for item in runs],
        "not_imported": dict(NOT_IMPORTED),
    }


def write_runs(runs: list[ImportedRun], out: Path) -> tuple[int, int]:
    written = skipped = 0
    for item in runs:
        try:
            write_run(out, item.run)
            written += 1
        except FileExistsError:
            skipped += 1
    return written, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", choices=["index", "write"], default="index")
    parser.add_argument("--out", type=Path, default=None, help="run directory for 'write' (default MAO_RUN_DIR)")
    args = parser.parse_args(argv)
    runs = import_all(_REPO_ROOT)
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(build_index(runs), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(runs)} runs imported; index -> {INDEX_PATH.relative_to(_REPO_ROOT)}")
    if args.command == "write":
        from mao.observability.sink import run_directory

        out = args.out or run_directory()
        written, skipped = write_runs(runs, out)
        print(f"{written} run files written, {skipped} already present, under {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
