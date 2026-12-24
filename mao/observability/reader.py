"""The RE-1 reader: load a run file and validate every line. A run that does not validate is refused."""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from mao.observability.run_event import Run, RunEventError, is_run_id
from mao.observability.validate import validate_run


def _reject_constant(token: str) -> float:
    raise RunEventError(f"{token} is not canonical JSON")


def parse_lines(text: str) -> Run:
    lines = []
    for number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            lines.append(json.loads(raw, parse_constant=_reject_constant))
        except json.JSONDecodeError as exc:
            raise RunEventError(f"line {number} is not JSON: {exc.msg}") from None
    return validate_run(lines)


def read_run(path: str | Path) -> Run:
    """Load and validate one run file. The file name must be its run id."""
    location = Path(path)
    run = parse_lines(location.read_text(encoding="utf-8"))
    if location.stem != run.run_id:
        raise RunEventError(f"{location.name} holds run {run.run_id}; a run file is named by its run id")
    return run


def iter_run_files(directory: str | Path) -> Iterator[Path]:
    """Run files in *directory*, sorted, by name shape only (``run_*.jsonl``)."""
    root = Path(directory)
    if not root.is_dir():
        return
    for path in sorted(root.glob("run_*.jsonl")):
        if is_run_id(path.stem):
            yield path


def load_runs(directory: str | Path) -> tuple[list[Run], list[tuple[str, str]]]:
    """Every valid run in *directory*, plus ``(file name, reason)`` for each file that was refused."""
    runs: list[Run] = []
    refused: list[tuple[str, str]] = []
    for path in iter_run_files(directory):
        try:
            runs.append(read_run(path))
        except (RunEventError, OSError, UnicodeDecodeError) as exc:
            refused.append((path.name, str(exc)[:200]))
    return runs, refused


def find_run(directory: str | Path, run_id: str) -> Run | None:
    """The run named *run_id* in *directory*, or ``None``. A malformed id is refused before any path is built."""
    if not is_run_id(run_id):
        raise RunEventError("not a run id")
    path = Path(directory) / f"{run_id}.jsonl"
    if not path.is_file():
        return None
    return read_run(path)


__all__ = ["find_run", "iter_run_files", "load_runs", "parse_lines", "read_run"]
