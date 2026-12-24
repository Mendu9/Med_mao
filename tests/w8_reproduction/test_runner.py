"""Runner orchestration with the REAL pinned harness and fakes for the model and Git (protocol 1.2.8: Execution
order, Attempt ledger and anchors, Recovery budget, serial rule, authorization gate; test (h))."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from scripts.w8_repro import ledger as L
from scripts.w8_repro import runner as R
from scripts.w8_repro.failures import FailureKind

UNIT = R.Unit("cell", "ROUTE", "SLM_HOSTED_OSS20B", "held_out")


class FakeCommitter:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self, paths: Sequence[Path], message: str) -> str:
        self.n += 1
        return f"{self.n:040x}"


def _items() -> list[dict[str, Any]]:
    return R.cell_items(UNIT)[:5]


def _arm(fail: set[str] | None = None) -> Any:
    from mao.benchmarks.static_router.arms import ModelArm
    from mao.benchmarks.static_router.harness import ArmAborted  # noqa: F401 - imported for clarity

    ctx: dict[str, str] = {}

    def caller(messages: list[dict], max_tokens: int) -> tuple[str, int, int, bool, float, int]:
        if fail and ctx.get("id") in fail:
            raise ConnectionError("down")
        return "clinical", 10, 2, False, 0.0, 1

    class Arm(ModelArm):
        def predict(self, item: Any) -> Any:
            ctx["id"] = item["item_id"]
            return super().predict(item)

    return Arm("ROUTE", "SLM_HOSTED_OSS20B", "model:groq/openai/gpt-oss-20b@groq-live:verified=2026-09-27", caller)


@pytest.fixture()
def env(tmp_path: Path) -> Any:
    paths = R.Paths(tmp_path / "w8" / "reproduction")
    anchors = L.Anchors(tmp_path / "tracked" / "ledger_anchors.jsonl", FakeCommitter())
    return paths, anchors


def _run(paths: R.Paths, anchors: L.Anchors, start: L.Anchor, prev: L.Anchor | None, first: bool,
         arm: Any, failures: list[FailureKind] | None = None) -> dict[str, Any]:
    from mao.benchmarks.static_router import harness

    return R.run_model_pass(UNIT, paths=paths, anchors=anchors, arm=arm, items=_items(),
                            dataset_identity="dataset:w8-route@1.0.0#" + "a" * 64,
                            supplied=L.SuppliedAnchors(start, prev), first_attempt_of_run=first,
                            harness_run=harness.run_arm, call_failures=lambda: list(failures or []))


def test_unit_names_and_charging() -> None:
    assert R.Unit.parse("cell:ROUTE:LLM:held_out").name == "cell:ROUTE:LLM:held_out"
    assert R.Unit.parse("preflight:LLM").charged_cell == "cell:REWRITE:LLM:held_out"
    assert R.Unit.parse("guard:close:LLM").charged_cell == "cell:REWRITE:LLM:held_out"


def test_begin_then_run_writes_start_checkpoints_and_end_with_anchors(env: Any) -> None:
    paths, anchors = env
    start = R.begin(UNIT, paths, anchors)
    result = _run(paths, anchors, start, None, True, _arm())
    kinds = [e["kind"] for e in L.Ledger(paths.ledger).entries()]
    assert kinds[0] == "START" and kinds[-1] == "END" and kinds.count("CHECKPOINT") == 5
    first_cp = next(e for e in L.Ledger(paths.ledger).entries() if e["kind"] == "CHECKPOINT")
    assert first_cp["supplied_anchors"]["start"] == start.commit           # W-5 recorded
    assert len(result["items"]) == 5
    L.verify_anchor_chain(L.Ledger(paths.ledger), anchors.recorded())
    end = L.Ledger(paths.ledger).entries()[-1]
    assert end["outcome"] == "completed" and not end["consumes_resumption"]


def test_run_refuses_without_the_reported_start_anchor(env: Any) -> None:
    paths, anchors = env
    start = R.begin(UNIT, paths, anchors)
    forged = L.Anchor(start.commit, "0" * 64, start.entries, "START")
    with pytest.raises(L.LedgerBroken):
        _run(paths, anchors, forged, None, True, _arm())
    assert not paths.raw(UNIT).exists()                                 # nothing model-bearing happened


def test_a_first_attempt_must_start_from_an_empty_raw_file(env: Any) -> None:
    paths, anchors = env
    paths.raw(UNIT).parent.mkdir(parents=True)
    paths.raw(UNIT).write_text('{"item_id": "x"}\n', encoding="utf-8")
    with pytest.raises(R.Refused):
        R.begin(UNIT, paths, anchors)


def test_infrastructure_failures_consume_one_resumption_and_the_budget_is_two(env: Any) -> None:
    paths, anchors = env
    prev: L.Anchor | None = None
    first = True
    for _ in range(3):
        start = R.begin(UNIT, paths, anchors)
        _run(paths, anchors, start, prev, first, _arm(), failures=[FailureKind.RATE_LIMIT])
        prev, first = anchors.anchor(L.Ledger(paths.ledger)), False
    assert R.resumptions_used(L.Ledger(paths.ledger), UNIT) == 3
    with pytest.raises(R.Refused):
        R.begin(UNIT, paths, anchors)                                    # exhausted: no fourth attempt


def test_a_level1_failure_makes_the_cell_not_measurable_without_a_resumption(env: Any) -> None:
    paths, anchors = env
    start = R.begin(UNIT, paths, anchors)
    _run(paths, anchors, start, None, True, _arm(), failures=[FailureKind.RATE_LIMIT,
                                                               FailureKind.INVALID_REQUEST])
    end = L.Ledger(paths.ledger).entries()[-1]
    assert end["cell_not_measurable"] and not end["consumes_resumption"]


def test_an_interrupted_attempt_must_be_reconciled_before_another_begins(env: Any) -> None:
    paths, anchors = env
    R.begin(UNIT, paths, anchors)                                        # START, then the process "dies"
    with pytest.raises(R.Refused):
        R.begin(UNIT, paths, anchors)
    R.reconcile_unit(UNIT, paths, anchors, detected_time=10**10)
    entries = L.Ledger(paths.ledger).entries()
    assert [e["kind"] for e in entries[-2:]] == ["RECONCILE", "END"]
    assert entries[-1]["outcome"] == "interrupted" and entries[-1]["consumes_resumption"]
    R.begin(UNIT, paths, anchors)                                        # now allowed


def test_the_serial_lock_admits_one_model_bearing_process(tmp_path: Path) -> None:
    lock = tmp_path / "MODEL_BEARING.lock"
    with R.serial_lock(lock), pytest.raises(R.Refused), R.serial_lock(lock):
        pass
    assert not lock.exists()


def test_model_bearing_work_needs_the_tracked_execution_authorization(tmp_path: Path) -> None:
    with pytest.raises(R.Refused):
        R.require_execution_authorization(tmp_path / "missing.md", commit="a" * 40)


def test_the_cli_refuses_model_bearing_commands_without_authorization(tmp_path: Path, monkeypatch) -> None:
    """Hermetic (E-3): the authorization path AND the reproduction namespace are temporary, so this test can never
    reach the real ledger, whatever the repository's authorization state."""
    real = R.require_execution_authorization

    def refuse(*_a: object, **_k: object) -> None:
        real(tmp_path / "missing.md", commit="a" * 40)

    monkeypatch.setattr(R, "require_execution_authorization", refuse)
    monkeypatch.setattr(R, "default_paths", lambda: R.Paths(tmp_path / "w8" / "reproduction"))
    monkeypatch.setattr(R, "ANCHORS", tmp_path / "anchors.jsonl")                 # F-8: never the tracked file
    with pytest.raises(R.Refused):
        R.main(["begin", "--unit", "cell:ROUTE:LLM:held_out"])
    assert not (tmp_path / "w8" / "reproduction" / "ATTEMPTS.jsonl").exists()


def test_the_heartbeat_thread_is_joined_before_the_block_ends(tmp_path: Path) -> None:
    path = tmp_path / "hb.jsonl"
    with R.heartbeat(path, interval=0.01):
        pass
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines and all("t" in json.loads(x) for x in lines)
    size = path.stat().st_size
    import time

    time.sleep(0.05)
    assert path.stat().st_size == size                                   # nothing written after the join


def test_boundary_is_clean_in_this_repository() -> None:
    assert R.boundary_problems() == []


def _end(paths: R.Paths, **fields: Any) -> None:
    L.Ledger(paths.ledger).append("END", fields)


def test_begin_refuses_after_a_whole_run_stop(env: Any) -> None:
    paths, anchors = env
    _end(paths, unit="cell:EXTRACT:LLM:held_out", stops_run=True,
         failures=[{"kind": "ceiling", "stops_run": True}], charged_cell="cell:EXTRACT:LLM:held_out")
    with pytest.raises(R.Refused, match="run has stopped"):
        R.begin(UNIT, paths, anchors)


def test_begin_refuses_a_cell_that_is_already_not_measurable(env: Any) -> None:
    paths, anchors = env
    _end(paths, unit=UNIT.name, charged_cell=UNIT.charged_cell, cell_not_measurable=True, stops_run=False)
    with pytest.raises(R.Refused, match="NOT_MEASURABLE"):
        R.begin(UNIT, paths, anchors)


def test_a_later_rewrite_unit_starts_after_another_unit_extended_the_shared_rankings(env: Any) -> None:
    paths, anchors = env
    first = R.Unit.parse("preflight:LLM")
    R.begin(first, paths, anchors)
    paths.rankings.parent.mkdir(parents=True, exist_ok=True)
    paths.rankings.write_text('{"key": "k1", "docs": []}\n', encoding="utf-8")
    R.end(L.Ledger(paths.ledger), anchors, first, outcome_label="completed", failures=[],
          files=paths.unit_files(first), totals={})
    second = R.Unit.parse("preflight:SLM_HOSTED_QWEN")
    R.begin(second, paths, anchors)                                   # by prefix: not a discrepancy
    with paths.rankings.open("a", encoding="utf-8") as h:
        h.write('{"key": "k2", "docs": []}\n')
    start = R.open_attempt(L.Ledger(paths.ledger), second)
    L.verify_start_baseline(start["files"], {"rankings": paths.rankings}, R.SHARED_FILES)


def test_the_previous_end_anchor_must_be_the_latest_end_before_the_start(env: Any) -> None:
    paths, anchors = env
    start1 = R.begin(UNIT, paths, anchors)
    _run(paths, anchors, start1, None, True, _arm(), failures=[FailureKind.RATE_LIMIT])
    end1 = anchors.anchor(L.Ledger(paths.ledger))
    start2 = R.begin(UNIT, paths, anchors)
    with pytest.raises(L.LedgerBroken):
        _run(paths, anchors, start2, start1, False, _arm())          # a START is not the preceding END
    _run(paths, anchors, start2, end1, False, _arm())


def test_a_post_pass_failure_is_recorded_in_end(env: Any) -> None:
    from mao.benchmarks.static_router import harness

    paths, anchors = env
    start = R.begin(UNIT, paths, anchors)
    R.run_model_pass(UNIT, paths=paths, anchors=anchors, arm=_arm(), items=_items(),
                     dataset_identity="dataset:w8-route@1.0.0#" + "a" * 64, supplied=L.SuppliedAnchors(start, None),
                     first_attempt_of_run=True, harness_run=harness.run_arm,
                     post_failures=lambda: [FailureKind.PIN_MISMATCH])
    end = L.Ledger(paths.ledger).entries()[-1]
    assert end["cell_not_measurable"] and end["failures"][0]["kind"] == "pin_mismatch"


def test_a_checkpointed_unit_crashing_mid_pass_reconciles_and_resumes(env: Any) -> None:
    paths, anchors = env
    unit = R.Unit.parse("scoring:LLM")
    R.begin(unit, paths, anchors)
    led = L.Ledger(paths.ledger)
    led.append("CHECKPOINT", {"unit": unit.name, "index": 0, "weights_verified": True})   # no files: tolerated
    paths.rankings.parent.mkdir(parents=True, exist_ok=True)
    paths.rankings.write_text('{"key": "k1", "docs": ["D1"]}\n', encoding="utf-8")
    led.append("CHECKPOINT", {"unit": unit.name, "qid": "q1", "metrics": {"hop_recall_at_10": 1.0},
                              "files": {k: L.file_state(p).to_json() for k, p in paths.unit_files(unit).items()}})
    with paths.rankings.open("a", encoding="utf-8") as h:
        h.write('{"key": "k2", "docs": ["D2"]}\n')                  # the in-progress question
    R.reconcile_unit(unit, paths, anchors, detected_time=10**10)
    assert L.Ledger(paths.ledger).entries()[-1]["outcome"] == "interrupted"
    R.begin(unit, paths, anchors)                                     # resumable


# Owner ruling on the tuning (2026-12-18), point 3: eb603ba (p3/launch) took a Windows user path out of
# reports/w5/dense/dense_benchmark.json and re-pinned the five Lab records that pin that file's digest. Those five
# re-pins are accepted at exactly their eb603ba blobs; any other change under the accepted evidence, or any later
# change to the five, is still a boundary problem.
EB603BA_REPINS = {
    "reports/w9/lab/arenas.json": "7cb7c6e98e992e3565f6148b4010b1fd3cb23d3d",
    "reports/w9/lab/history.json": "4e5f01a7c68deefa68cc371b8e8748a4f8676944",
    "reports/w9/lab/import_manifest.json": "d64760e374b81836b15199281b4b02432d3c605c",
    "reports/w9/lab/imported/run_reports.json": "ee9be3c1e4d5ee50f3948e1bb7446290fdbd05af",
    "reports/w9/lab/imported/w5/comparisons/reports__w5__dense__dense_benchmark.json.json":
        "443c69383d3fe2813acbcb68b42c33f753c1854d",
}


def test_only_the_five_eb603ba_repins_are_accepted_and_at_their_eb603ba_blobs() -> None:
    assert dict(R.ACCEPTED_REPINS) == EB603BA_REPINS
    for path, blob in EB603BA_REPINS.items():
        assert R._git("rev-parse", f"eb603ba:{path}") == blob


def test_a_repinned_record_changed_again_is_a_boundary_problem() -> None:
    path = next(iter(EB603BA_REPINS))
    assert R.accepted_rewrite(path, EB603BA_REPINS[path])
    assert not R.accepted_rewrite(path, "0" * 40)
    assert not R.accepted_rewrite("reports/w9/lab/other.json", EB603BA_REPINS[path])


def _boundary_with(monkeypatch, tmp_path: Path, path: str, blob: str | None) -> list[str]:
    """`boundary_problems` on a stand-in repository whose only change since the pin is *path* (review LOW-2)."""
    if blob is not None:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("x", encoding="utf-8")

    def git(*args: str) -> str:
        if args[0] in ("diff", "ls-tree"):
            return path
        if args[0] == "hash-object":
            return blob or ""
        return ""

    monkeypatch.setattr(R, "REPO", tmp_path)
    monkeypatch.setattr(R, "_git", git)
    return R.boundary_problems()


def test_the_boundary_accepts_a_repinned_record_only_at_its_blob(monkeypatch, tmp_path: Path) -> None:
    path, blob = next(iter(EB603BA_REPINS.items()))
    assert _boundary_with(monkeypatch, tmp_path, path, blob) == []
    assert _boundary_with(monkeypatch, tmp_path, path, "f" * 40) == [f"accepted evidence changed: {path}"]


def test_the_boundary_refuses_a_deleted_repinned_record(monkeypatch, tmp_path: Path) -> None:
    path = next(iter(EB603BA_REPINS))
    assert _boundary_with(monkeypatch, tmp_path, path, None) == [f"accepted evidence changed: {path}"]
