"""Append-only Evaluation Lab import of the fresh runs (protocol 1.2.8: Coverage report; read-only boundary).

New record files only, and only under ``reports/w9/lab/imported/w8_reproduction/``; an existing Lab file (such as
a shared index) is never changed - an import that would need that is refused and escalated. The Lab store finds
``imported/**/*.json`` by recursive glob, so no shared index file has to be edited.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
LAB_IMPORT_DIR = REPO / "reports" / "w9" / "lab" / "imported" / "w8_reproduction"


class LabImportRefused(RuntimeError):
    """The import would change an existing file or write outside the designated path (escalate)."""


def write_record(name: str, record: Mapping[str, Any], *, base: Path = LAB_IMPORT_DIR) -> Path:
    if "/" in name or "\\" in name or name.startswith(".") or not name.endswith(".json"):
        raise LabImportRefused(f"not a plain record file name: {name!r}")
    path = (base / name).resolve()
    if path.parent != base.resolve():
        raise LabImportRefused("outside the designated import path")
    if path.exists():
        raise LabImportRefused(f"{name} exists: an existing Lab file is never changed")
    base.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:   # exclusive create
        handle.write(json.dumps(dict(record), indent=1, sort_keys=True) + "\n")
    return path


def experiment_link(cell: str, w8_exp1_record: str, verdict: str, run_refs: list[str]) -> dict[str, Any]:
    """A new append-only record linked to the W8 EXP-1 record it reproduces (the W8 record is never edited)."""
    return {"schema": "mao.w8.reproduction_lab_record/1.0.0", "cell": cell, "reproduces": w8_exp1_record,
            "verdict": verdict, "run_refs": run_refs, "protocol": "reports/groupd/W8_REPRODUCTION_PROTOCOL.md@1.2.8"}


__all__ = ["LAB_IMPORT_DIR", "LabImportRefused", "experiment_link", "write_record"]
