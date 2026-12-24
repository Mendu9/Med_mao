"""Lab import is add-only (protocol 1.2.8 test (f)); REWRITE units run in order with the W-6 baseline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.w8_repro import ledger as L
from scripts.w8_repro.execute import _require_order
from scripts.w8_repro.lab_import import LAB_IMPORT_DIR, LabImportRefused, experiment_link, write_record
from scripts.w8_repro.runner import Paths, Refused, Unit


def test_the_designated_path_is_under_the_lab_imports() -> None:
    assert LAB_IMPORT_DIR.as_posix().endswith("reports/w9/lab/imported/w8_reproduction")


def test_new_files_only_and_never_an_existing_one(tmp_path: Path) -> None:
    rec = experiment_link("cell:ROUTE:LLM:held_out", "exp:w8-route@1.0.0", "REPRODUCED", ["run:x"])
    path = write_record("route_llm.json", rec, base=tmp_path)
    before = path.read_bytes()
    with pytest.raises(LabImportRefused):
        write_record("route_llm.json", {"changed": True}, base=tmp_path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("name", ["../index.json", "sub/x.json", ".hidden.json", "x.txt"])
def test_writes_outside_the_designated_path_are_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(LabImportRefused):
        write_record(name, {}, base=tmp_path)


def test_rewrite_units_run_in_order(tmp_path: Path) -> None:
    paths = Paths(tmp_path / "w8" / "reproduction")
    led = L.Ledger(paths.ledger)
    with pytest.raises(Refused):
        _require_order(led, Unit("preflight", "REWRITE", "LLM", "held_out"), paths)
    led.append("END", {"unit": "guard:open:LLM", "outcome": "refused_before_work", "failures": []})
    with pytest.raises(Refused):                              # a pre-work refusal is not a verified guard (N-1)
        _require_order(led, Unit("preflight", "REWRITE", "LLM", "held_out"), paths)
    led.append("END", {"unit": "guard:open:LLM", "outcome": "completed", "failures": []})
    _require_order(led, Unit("preflight", "REWRITE", "LLM", "held_out"), paths)
    with pytest.raises(Refused):
        _require_order(led, Unit("scoring", "REWRITE", "LLM", "held_out"), paths)
    led.append("END", {"unit": "preflight:LLM", "outcome": "completed", "failures": [],
                       "preflight": {"comparable": True}})
    cell = Unit("cell", "REWRITE", "LLM", "held_out")
    raw = paths.raw(cell)
    raw.parent.mkdir(parents=True)
    raw.write_text('{"item_id": "q1"}\n', encoding="utf-8")
    body = json.dumps({"items": [{"item_id": f"q{i}"} for i in range(26)]}).encode("utf-8")
    digest = L.FileState(L.sha256_bytes(body), body.count(b"\n")).to_json()   # what END recorded (P-2)
    led.append("END", {"unit": cell.name, "cell_not_measurable": False, "outcome": "completed", "attempt": 1,
                       "failures": [], "files": {"raw": L.file_state(raw).to_json(), "result": digest}})
    with pytest.raises(Refused):                              # no result file with all 26 questions yet
        _require_order(led, Unit("scoring", "REWRITE", "LLM", "held_out"), paths)
    result = paths.result(cell, 1)
    result.parent.mkdir(parents=True)
    result.write_bytes(body)
    _require_order(led, Unit("scoring", "REWRITE", "LLM", "held_out"), paths)
    raw.write_text('{"item_id": "q1"}\n{"item_id": "q2"}\n', encoding="utf-8")
    with pytest.raises(L.LedgerBroken):                       # W-6: raw changed after the model pass
        _require_order(led, Unit("scoring", "REWRITE", "LLM", "held_out"), paths)


def test_the_result_file_is_chosen_by_the_numeric_attempt_of_the_completed_pass(tmp_path: Path) -> None:
    """N-1: with results for attempts 3 and 10, a lexicographic sort picks attempt 3; the END's attempt decides."""
    from scripts.w8_repro.execute import _fresh_records

    paths = Paths(tmp_path / "w8" / "reproduction")
    led = L.Ledger(paths.ledger)
    cell = Unit("cell", "REWRITE", "LLM", "held_out")
    for attempt, tag in ((3, "old"), (10, "new")):
        path = paths.result(cell, attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"items": [{"item_id": tag}]}), encoding="utf-8")
    led.append("END", {"unit": cell.name, "outcome": "completed", "attempt": 10, "failures": [],
                       "files": {"result": L.file_state(paths.result(cell, 10)).to_json()}})
    assert _fresh_records(paths, cell, led) == [{"item_id": "new"}]
    led.append("END", {"unit": cell.name, "outcome": "refused_before_work", "attempt": 11, "failures": []})
    assert _fresh_records(paths, cell, led) == [{"item_id": "new"}]   # a refusal is not a pass
    led.append("END", {"unit": cell.name, "outcome": "completed_with_failures", "attempt": 12,
                       "failures": [{"kind": "rate_limit"}]})
    with pytest.raises(Refused):                                       # only a CLEAN completion has a result
        _fresh_records(paths, cell, led)
