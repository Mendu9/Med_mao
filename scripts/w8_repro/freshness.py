"""Freshness of a cell's outputs (protocol 1.2.8: Freshness, the count rule, floor items).

Every non-floor item must be backed by a ``model.called`` event with ``resumed: false`` and ``provider_ok: true``
in a run file of the cell's own reproduction, linked by position to the raw row that call appended. A
``resumed: true`` event is accepted only after such a fresh success for the same item in an earlier run file.
Across the cell's attempts, raw rows == ``resumed: false`` events. Hosted items need a captured, non-null response
id unique within the reproduction; a local process must verify the weights before its first fresh call.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Freshness:
    problems: list[str] = field(default_factory=list)
    fresh_items: set[str] = field(default_factory=set)

    @property
    def ok(self) -> bool:
        return not self.problems


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_cell(*, run_files: Sequence[Path], raw_file: Path, item_ids: Sequence[str], floor_ids: Iterable[str],
               hosted: bool, response_ids: Mapping[str, str | None] | None = None,
               all_response_ids: Sequence[str] = (), weights_verified_runs: Iterable[str] = (),
               historical_raw: Path | None = None) -> Freshness:
    """``run_files`` in attempt order; ``response_ids`` item -> id of the response that became its raw text."""
    result = Freshness()
    floors = set(floor_ids)
    raw_rows = _read_jsonl(raw_file) if raw_file.exists() else []
    if historical_raw is not None and historical_raw.exists():
        historical = {line for line in historical_raw.read_text(encoding="utf-8").splitlines() if line.strip()}
        copied = [r for r in raw_file.read_text(encoding="utf-8").splitlines() if r in historical] \
            if raw_file.exists() else []
        if copied:
            result.problems.append(f"{len(copied)} reproduction raw row(s) are copies of historical rows")
    verified = set(weights_verified_runs)
    fresh_ok: set[str] = set()
    fresh_events = 0
    cursor = 0
    for run_file in run_files:
        events = _read_jsonl(run_file)
        header, events = events[0], events[1:]
        run_id = str(header.get("run_id"))
        for event in events:
            if event.get("type") != "model.called":
                continue
            attrs = event.get("attrs", {})
            item = str(attrs.get("item_id"))
            if attrs.get("resumed") is False:
                fresh_events += 1
                if cursor >= len(raw_rows) or raw_rows[cursor].get("item_id") != item:
                    result.problems.append(f"{item}: fresh event not linked to its appended raw row")
                cursor += 1
                if not hosted and run_id not in verified:
                    result.problems.append(f"{item}: local process {run_id} did not verify weights first")
                if attrs.get("provider_ok") is True:
                    fresh_ok.add(item)
            elif attrs.get("resumed") is True and item not in fresh_ok:
                result.problems.append(f"{item}: resumed event without an earlier fresh successful call")
    if fresh_events != len(raw_rows):
        result.problems.append(f"raw rows ({len(raw_rows)}) != resumed:false events ({fresh_events})")
    for item in item_ids:
        if item in floors:
            continue
        if item not in fresh_ok:
            result.problems.append(f"{item}: no fresh successful model call")
        elif hosted:
            rid = (response_ids or {}).get(item)
            if not rid:
                result.problems.append(f"{item}: no captured response id")
    if hosted:
        seen: set[str] = set()
        for rid in all_response_ids:
            if rid in seen:
                result.problems.append(f"response id repeated within the reproduction: {rid[:12]}")
            seen.add(rid)
    result.fresh_items = fresh_ok
    return result


__all__ = ["Freshness", "check_cell"]
