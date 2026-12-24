"""Corrected freshness check (i) (owner ruling E-2): provenance, not byte equality. Synthetic ledgers and files only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.w8_reassess.provenance import provenance_problems
from scripts.w8_reassess.reassess import _corrected_check, attribution_problems
from scripts.w8_repro import freshness as F
from scripts.w8_repro import ledger as L

UNIT = "cell:ROUTE:SLM_LOCAL_MINICPM:tuning"
RUNNER = "48f8d0db8f3852480aa88147d102cb3fa522db4f"


def _row(item: str) -> str:
    return json.dumps({"item_id": item, "raw": f"the answer for {item}", "record": {"provider_ok": True}}) + "\n"


class Cell:
    """Drives a synthetic attempt the way the runner records one: START, one CHECKPOINT per item, END."""

    def __init__(self, tmp: Path) -> None:
        self.ledger = L.Ledger(tmp / "ATTEMPTS.jsonl")
        self.raw = tmp / "raw.jsonl"
        self.attempt = 0

    def state(self) -> dict[str, Any]:
        return L.file_state(self.raw).to_json()

    def start(self) -> None:
        self.attempt += 1
        self.ledger.append("START", {"unit": UNIT, "attempt": self.attempt, "files": {"raw": self.state()}})

    def item(self, item: str, *, write: bool = True, floor: bool = False) -> None:
        if write and not floor:
            with self.raw.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(_row(item))
        self.ledger.append("CHECKPOINT", {"unit": UNIT, "index": 1, "item_id": item, "files": {"raw": self.state()}})

    def end(self, outcome: str = "completed") -> None:
        self.ledger.append("END", {"unit": UNIT, "attempt": self.attempt, "outcome": outcome, "failures": [],
                                   "files": {"raw": self.state()}})

    def problems(self) -> list[str]:
        return provenance_problems(self.ledger.entries(), UNIT, self.raw)


@pytest.fixture()
def cell(tmp_path: Path) -> Cell:
    return Cell(tmp_path)


def test_fresh_rows_identical_to_history_are_fresh(cell: Cell, tmp_path: Path) -> None:
    """The case E-2 is about: a fresh, checkpointed generation byte-identical to the historical rows passes."""
    historical = tmp_path / "historical.jsonl"
    historical.write_text(_row("A") + _row("B"), encoding="utf-8", newline="\n")
    cell.start()
    cell.item("A")
    cell.item("F", floor=True)                      # a floor item adds no row
    cell.item("B")
    cell.end()
    assert cell.raw.read_bytes() == historical.read_bytes()
    assert cell.problems() == []


def test_rows_seeded_before_execution_violate_freshness(cell: Cell) -> None:
    """The case (i) exists for: historical rows copied in before the first attempt starts."""
    cell.raw.write_text(_row("A") + _row("B"), encoding="utf-8", newline="\n")
    cell.start()
    cell.end()
    assert any("pre-populated before fresh execution" in p for p in cell.problems())


def test_a_row_appended_outside_any_checkpoint_is_unattributed(cell: Cell) -> None:
    cell.start()
    cell.item("A")
    with cell.raw.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(_row("B"))                         # copied in during the attempt, never checkpointed
    cell.end()
    assert any("appended outside any checkpoint" in p for p in cell.problems())


def test_a_row_inserted_between_attempts_is_detected(cell: Cell) -> None:
    cell.start()
    cell.item("A")
    cell.end("completed_with_failures")
    with cell.raw.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(_row("B"))
    cell.start()
    cell.end()
    assert any("START raw state differs from the preceding END" in p for p in cell.problems())


def test_a_row_for_another_item_or_two_rows_at_one_checkpoint_are_detected(cell: Cell) -> None:
    cell.start()
    with cell.raw.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(_row("Z"))
    cell.item("A", write=False)                     # the row written is not the checkpointed item's
    with cell.raw.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(_row("B") + _row("C"))
    cell.item("B", write=False)                     # two rows at one checkpoint
    cell.end()
    problems = cell.problems()
    assert any("is not the row of the item checkpointed then" in p for p in problems)
    assert any("grew by 2 row(s)" in p for p in problems)


def test_rows_edited_after_their_checkpoint_or_after_end_are_detected(cell: Cell) -> None:
    cell.start()
    cell.item("A")
    cell.item("B")
    cell.end()
    data = cell.raw.read_text(encoding="utf-8").replace("the answer for A", "the answer for X")
    cell.raw.write_text(data, encoding="utf-8", newline="\n")
    problems = cell.problems()
    assert any("differs from its checkpoint digest" in p for p in problems)
    assert any("differs from the state its last END recorded" in p for p in problems)


def test_a_reconciled_interruption_may_keep_its_in_progress_row(cell: Cell) -> None:
    cell.start()
    cell.item("A")
    with cell.raw.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(_row("B"))                         # written, process died before the checkpoint
    cell.ledger.append("RECONCILE", {"unit": UNIT, "in_progress": {"raw": 1}})
    cell.end("interrupted")
    assert cell.problems() == []
    cell2 = Cell(cell.raw.parent / "other")
    cell2.start()
    with cell2.raw.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(_row("B"))
    cell2.end("interrupted")                        # no RECONCILE: not attributable
    assert cell2.problems()


def test_checks_ii_to_vi_are_preserved(cell: Cell, tmp_path: Path) -> None:
    """Only the byte-equality proxy is disabled: a fresh-looking file without fresh events still fails (ii)/(iv)."""
    cell.start()
    cell.item("A")
    cell.end()
    run = tmp_path / "run.jsonl"
    run.write_text(json.dumps({"schema": "x", "run_id": "r1"}) + "\n" + json.dumps(
        {"type": "model.called", "attrs": {"item_id": "A", "resumed": True, "provider_ok": True}}) + "\n",
        encoding="utf-8")
    check = _corrected_check(cell.ledger.entries(), UNIT, cell.raw, [])
    result = check(run_files=[run], raw_file=cell.raw, item_ids=["A"], floor_ids=[], hosted=False,
                   weights_verified_runs=["r1"], historical_raw=cell.raw)
    assert any("resumed event without an earlier fresh successful call" in p for p in result.problems)
    assert any("raw rows (1) != resumed:false events (0)" in p for p in result.problems)
    assert not any("copies of historical rows" in p for p in result.problems)
    fresh = tmp_path / "fresh.jsonl"
    fresh.write_text(json.dumps({"schema": "x", "run_id": "r2"}) + "\n" + json.dumps(
        {"type": "model.called", "attrs": {"item_id": "A", "resumed": False, "provider_ok": True}}) + "\n",
        encoding="utf-8")
    unverified = check(run_files=[fresh], raw_file=cell.raw, item_ids=["A"], floor_ids=[], hosted=False,
                       weights_verified_runs=[], historical_raw=cell.raw)
    assert any("did not verify weights first" in p for p in unverified.problems)          # (vi)
    ok = check(run_files=[fresh], raw_file=cell.raw, item_ids=["A"], floor_ids=[], hosted=False,
               weights_verified_runs=["r2"], historical_raw=cell.raw)
    assert ok.ok and isinstance(ok, F.Freshness)


def test_reassessment_is_attributed_to_the_authorized_runner() -> None:
    good = {"scripts/w8_repro/runner.py": {"pinned_at": RUNNER, "blob": "b1", "expected_blob": "b1"}}
    end = {"kind": "END", "unit": UNIT, "attempt": 1, "outcome": "completed", "modules": good, "module_problems": []}
    assert attribution_problems([end], UNIT) == []
    other = {"scripts/w8_repro/runner.py": {"pinned_at": "0" * 40, "blob": "b1", "expected_blob": "b1"}}
    assert attribution_problems([{**end, "modules": other}], UNIT)
    assert attribution_problems([{**end, "modules": {}}], UNIT)
    assert attribution_problems([{**end, "module_problems": ["x"]}], UNIT)
