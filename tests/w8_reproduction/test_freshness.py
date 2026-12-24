"""Freshness negative tests (protocol 1.2.8: Freshness (i)-(vi), the count rule, floor items), driven through the
REAL pinned ``harness.run_arm`` with a fake caller - no model, no network."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.w8_repro.compare import canonical_record
from scripts.w8_repro.freshness import check_cell

ROLE, ARM, SPLIT = "ROUTE", "SLM_HOSTED_OSS20B", "held_out"


def _items(n_model: int = 4) -> tuple[list[dict[str, Any]], set[str]]:
    from mao.benchmarks.static_router import gold as G

    recorded = canonical_record(ROLE, ARM, SPLIT)
    floors = [r["item_id"] for r in recorded if r.get("floor") is not None]
    model = [r["item_id"] for r in recorded if r.get("floor") is None][:n_model]
    wanted = set(floors) | set(model)
    items, _ = G.load(ROLE)
    ordered = [i for i in items if i["item_id"] in wanted]
    return ordered, set(floors)


def _arm(fail_ids: set[str] | None = None) -> Any:
    from mao.benchmarks.static_router.arms import ModelArm

    current: dict[str, str] = {}

    def caller(messages: list[dict], max_tokens: int) -> tuple[str, int, int, bool, float, int]:
        if fail_ids and current.get("id") in fail_ids:
            raise ConnectionError("down")
        return "clinical", 10, 2, False, 0.0, 1

    class Arm(ModelArm):
        def predict(self, item: Any) -> Any:
            current["id"] = item["item_id"]
            return super().predict(item)

    return Arm(ROLE, ARM, "model:groq/openai/gpt-oss-20b@groq-live:verified=2026-09-27", caller)


def _run(tmp_path: Path, items: list[dict[str, Any]], arm: Any) -> dict[str, Any]:
    from mao.benchmarks.static_router import harness

    return harness.run_arm(ROLE, arm, items, SPLIT, dataset_identity="dataset:w8-route@1.0.0#" + "a" * 64,
                           runs_dir=tmp_path / "runs", raw_dir=tmp_path / "raw")


def _paths(tmp_path: Path) -> tuple[list[Path], Path]:
    runs = sorted((tmp_path / "runs").rglob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    return runs, tmp_path / "raw" / ROLE.lower() / ARM.lower() / f"{SPLIT}.jsonl"


def _ids(items: list[dict[str, Any]]) -> list[str]:
    return [i["item_id"] for i in items]


def _response_ids(items: list[dict[str, Any]], floors: set[str]) -> dict[str, str]:
    return {i["item_id"]: f"chatcmpl-{n}" for n, i in enumerate(items) if i["item_id"] not in floors}


def test_a_fresh_run_satisfies_freshness_and_floors_need_no_call(tmp_path: Path) -> None:
    items, floors = _items()
    _run(tmp_path, items, _arm())
    runs, raw = _paths(tmp_path)
    ids = _response_ids(items, floors)
    result = check_cell(run_files=runs, raw_file=raw, item_ids=_ids(items), floor_ids=floors, hosted=True,
                        response_ids=ids, all_response_ids=list(ids.values()))
    assert result.ok, result.problems
    assert floors and not floors & result.fresh_items


def test_i_prepopulated_historical_rows_do_not_satisfy_freshness(tmp_path: Path) -> None:
    items, floors = _items()
    _run(tmp_path / "historical", items, _arm())
    _, hist_raw = _paths(tmp_path / "historical")
    _, raw = _paths(tmp_path)
    raw.parent.mkdir(parents=True)
    raw.write_bytes(hist_raw.read_bytes())          # seeded from historical rows
    _run(tmp_path, items, _arm())                   # the harness now "resumes" every item
    runs, raw = _paths(tmp_path)
    ids = _response_ids(items, floors)
    result = check_cell(run_files=runs, raw_file=raw, item_ids=_ids(items), floor_ids=floors, hosted=True,
                        response_ids=ids, all_response_ids=list(ids.values()), historical_raw=hist_raw)
    assert not result.ok
    assert any("copies of historical rows" in p for p in result.problems)


def test_ii_resumed_only_events_do_not_satisfy_freshness(tmp_path: Path) -> None:
    items, floors = _items()
    _run(tmp_path / "first", items, _arm())
    _, first_raw = _paths(tmp_path / "first")
    _, raw = _paths(tmp_path)
    raw.parent.mkdir(parents=True)
    raw.write_bytes(first_raw.read_bytes())
    _run(tmp_path, items, _arm())
    runs, raw = _paths(tmp_path)
    result = check_cell(run_files=runs, raw_file=raw, item_ids=_ids(items), floor_ids=floors, hosted=True,
                        response_ids=_response_ids(items, floors))
    assert not result.ok
    assert any("resumed event without an earlier fresh" in p for p in result.problems)


def test_iii_resumed_event_needs_an_earlier_fresh_success_in_this_cell(tmp_path: Path) -> None:
    items, floors = _items()
    first_model = next(i for i in items if i["item_id"] not in floors)
    _run(tmp_path, items, _arm(fail_ids={first_model["item_id"]}))  # attempt 1: that item fails
    runs, raw = _paths(tmp_path)
    _run(tmp_path, items, _arm())                                      # attempt 2: re-calls it, resumes others
    runs, raw = _paths(tmp_path)
    ids = _response_ids(items, floors)
    ok = check_cell(run_files=runs, raw_file=raw, item_ids=_ids(items), floor_ids=floors, hosted=True,
                    response_ids=ids, all_response_ids=list(ids.values()))
    assert ok.ok, ok.problems                                         # legitimate resumption
    bad = check_cell(run_files=runs[1:], raw_file=raw, item_ids=_ids(items), floor_ids=floors, hosted=True,
                     response_ids=ids)                                 # the earlier fresh attempt hidden
    assert not bad.ok


def test_iv_raw_row_count_must_equal_fresh_event_count(tmp_path: Path) -> None:
    items, floors = _items()
    _run(tmp_path, items, _arm())
    runs, raw = _paths(tmp_path)
    with raw.open("a", encoding="utf-8") as h:   # an orphan row (crash between raw write and event)
        h.write(json.dumps({"item_id": items[-1]["item_id"], "raw": "x", "record": {}}) + "\n")
    result = check_cell(run_files=runs, raw_file=raw, item_ids=_ids(items), floor_ids=floors, hosted=True,
                        response_ids=_response_ids(items, floors))
    assert any("raw rows" in p for p in result.problems)


@pytest.mark.parametrize("defect", ["missing", "duplicate"])
def test_v_hosted_items_need_unique_non_null_response_ids(tmp_path: Path, defect: str) -> None:
    items, floors = _items()
    _run(tmp_path, items, _arm())
    runs, raw = _paths(tmp_path)
    ids = _response_ids(items, floors)
    first = next(iter(ids))
    if defect == "missing":
        ids[first] = None  # type: ignore[assignment]
        all_ids = [v for v in ids.values() if v]
    else:
        all_ids = [*ids.values(), ids[first]]
    result = check_cell(run_files=runs, raw_file=raw, item_ids=_ids(items), floor_ids=floors, hosted=True,
                        response_ids=ids, all_response_ids=all_ids)
    assert not result.ok


def test_vi_a_local_process_must_verify_weights_before_its_first_fresh_call(tmp_path: Path) -> None:
    items, floors = _items()
    _run(tmp_path, items, _arm())
    runs, raw = _paths(tmp_path)
    run_id = json.loads(runs[0].read_text(encoding="utf-8").splitlines()[0])["run_id"]
    unverified = check_cell(run_files=runs, raw_file=raw, item_ids=_ids(items), floor_ids=floors, hosted=False)
    assert not unverified.ok
    verified = check_cell(run_files=runs, raw_file=raw, item_ids=_ids(items), floor_ids=floors, hosted=False,
                          weights_verified_runs=[run_id])
    assert verified.ok, verified.problems
