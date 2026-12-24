"""Re-verification of stored imported records against their pinned sources.

Every stored record is re-checked: its source still hashes to the pin (else
:class:`~mao.evallab.canonical.SourceTamperedError`), and every value it carries by pointer
re-derives from the source. This is the "values re-derive from sources" control of L9I.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mao.evallab.canonical import REPO_ROOT, SourcePin, read_pinned
from mao.evallab.history import resolve_pointer


class ReDerivationError(ValueError):
    """A stored value does not equal the value at its pointer in the pinned source."""


def _doc(pin: SourcePin, root: Path, cache: dict[str, Any]) -> Any:
    if pin.path not in cache:
        raw = read_pinned(pin, root).decode("utf-8")
        cache[pin.path] = ([json.loads(x) for x in raw.splitlines() if x.strip()] if pin.path.endswith(".jsonl")
                           else json.loads(raw) if pin.path.endswith(".json") else raw)
    return cache[pin.path]


def reverify_history(history: Mapping[str, Any], root: Path = REPO_ROOT) -> int:
    cache: dict[str, Any] = {}
    n = 0
    for points in history["arenas"].values():
        for p in points:
            doc = _doc(SourcePin.from_dict(p["source"]), root, cache)
            if resolve_pointer(doc, p["pointer"]) != p["value"]:
                raise ReDerivationError(f"{p['arena']}/{p['stage']}/{p['metric']}: value differs at {p['pointer']}")
            n += 1
    return n


def reverify_experiment(record: Mapping[str, Any], root: Path = REPO_ROOT) -> None:
    cache: dict[str, Any] = {}
    pin = SourcePin.from_dict(record["sources"][0])
    doc = _doc(pin, root, cache)
    source_row = resolve_pointer(doc, record["source_pointer"])
    if record.get("metrics_pointer"):
        cand = next(iter(record["metrics"]))
        if resolve_pointer(doc, record["metrics_pointer"]) != record["metrics"][cand]["held_out"]:
            raise ReDerivationError(f"{record['experiment_id']}: metrics differ from {record['metrics_pointer']}")
    for field, key in (("decision_verbatim", "decision"), ("rationale", "rationale")):
        if key in source_row and source_row[key] != record[field]:
            raise ReDerivationError(f"{record['experiment_id']}: {field} is not verbatim")


def reverify_decision(record: Mapping[str, Any], root: Path = REPO_ROOT) -> None:
    pin = SourcePin.from_dict(record["source"])
    text = read_pinned(pin, root).decode("utf-8")
    if "cells" in record:
        line = text.splitlines()[int(record["line"]) - 1]
        for cell in record["cells"].values():
            if cell.replace("|", "") not in line.replace("\\|", "").replace("|", ""):
                raise ReDerivationError(f"{record['record_id']}: a cell is not on source line {record['line']}")
    elif "pointer" in record:
        if resolve_pointer(json.loads(text), record["pointer"]) != record["text"]:
            raise ReDerivationError(f"{record['record_id']}: text differs at {record['pointer']}")


def reverify_comparison(record: Mapping[str, Any], root: Path = REPO_ROOT) -> None:
    doc = json.loads(read_pinned(SourcePin.from_dict(record["source"]), root).decode("utf-8"))
    node = resolve_pointer(doc, record["pointer"])
    deltas = node["deltas"] if isinstance(node, Mapping) and "deltas" in node else node
    if deltas != record["deltas"]:
        raise ReDerivationError(f"comparison at {record['pointer']} differs from its source")


__all__ = ["ReDerivationError", "reverify_comparison", "reverify_decision", "reverify_experiment",
           "reverify_history"]
