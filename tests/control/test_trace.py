"""Trace, checkpoint and replay ride the §5.4 run record and the stage observer."""
from __future__ import annotations

import copy
import dataclasses
import json
import time
from pathlib import Path

import pytest

from mao.control.errors import ControlContractError
from mao.control.lifecycle import FailureClass, LifecycleState
from mao.control.task import (
    DoneVerdict,
    SuccessCriterion,
    TaskContract,
    VerificationLevel,
    VerificationResult,
    VerifierKind,
)
from mao.control.trace import (
    NOTE_PREFIX,
    ExecutionSummary,
    StageObservation,
    checkpoint_problems,
    observe_stages,
    remaining_units,
    replay_key,
)
from mao.eval.run_record import QuerySubset, build_run_record
from mao.rag.retrieval import pipeline
from tests.eval.test_run_record import _benchmark, _provenance, _reports

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = REPO_ROOT / "reports" / "baseline.json"
CHECKPOINT = REPO_ROOT / "reports" / "baseline.checkpoint.jsonl"


def _check(cid: str, level: VerificationLevel, passed: bool = True) -> VerificationResult:
    return VerificationResult(cid, level, passed, VerifierKind.DETERMINISTIC, "pytest", f"logs/{cid}.log")


#: The task the default summary executed: two criteria, one at L0 and one at L4.
TASK = TaskContract(
    task_id="M7",
    purpose="trace",
    success_criteria=(
        SuccessCriterion("unit", "unit tests pass", VerificationLevel.L0),
        SuccessCriterion("gate", "full gate passes", VerificationLevel.L4),
    ),
    contract_ref="MAO-P2-W3.5@1.0.0",
)


def _summary(**overrides: object) -> ExecutionSummary:
    fields = {
        "task_id": "M7",
        "contract_ref": "MAO-P2-W3.5@1.0.0",
        "terminal_state": LifecycleState.SUCCEEDED,
        "failures": (FailureClass.F12_NON_DETERMINISTIC, FailureClass.F1_IMPLEMENTATION),
        "verification": (
            _check("unit", VerificationLevel.L0, passed=False),
            _check("unit", VerificationLevel.L0),
            _check("gate", VerificationLevel.L4),
        ),
        "git_sha": "0" * 40,
        "task": TASK,
        "executor_id": "claude",
    }
    fields.update(overrides)
    return ExecutionSummary(**fields)  # type: ignore[arg-type]


@pytest.fixture()
def baseline() -> tuple[dict, list[dict]]:
    record = json.loads(BASELINE.read_text(encoding="utf-8"))
    lines = [json.loads(line) for line in CHECKPOINT.read_text(encoding="utf-8").splitlines() if line.strip()]
    return record, lines


# --- stage observation on the existing seam -------------------------------------------


@pytest.fixture()
def clean_observer():
    previous = pipeline.set_stage_observer(None)
    yield
    pipeline.set_stage_observer(previous)


def test_observations_are_content_free(clean_observer) -> None:
    names = {f.name for f in dataclasses.fields(StageObservation)}
    assert names == {"task_id", "stage", "n_items", "elapsed_ms"}
    seen: list[StageObservation] = []
    with observe_stages("M7", seen.append):
        pipeline._observe("fusion", [{"text": "PHI-looking text", "doc_id": "PMC1"}], time.perf_counter())
    assert [(o.task_id, o.stage, o.n_items) for o in seen] == [("M7", "fusion", 1)]
    assert "PHI-looking" not in repr(seen)


def test_the_existing_observer_still_sees_everything_and_is_restored(clean_observer) -> None:
    benchmark_seen: list[tuple[str, int]] = []

    def benchmark_observer(stage, chunks, elapsed) -> None:
        benchmark_seen.append((stage, len(chunks)))

    pipeline.set_stage_observer(benchmark_observer)
    control_seen: list[StageObservation] = []
    with observe_stages("M7", control_seen.append):
        pipeline._observe("fusion", [1, 2, 3], time.perf_counter())
        pipeline._observe("rerank", [1], time.perf_counter())
    assert benchmark_seen == [("fusion", 3), ("rerank", 1)]
    assert [(o.stage, o.n_items) for o in control_seen] == [("fusion", 3), ("rerank", 1)]
    assert pipeline.set_stage_observer(None) is benchmark_observer


def test_a_failing_sink_fails_the_run_and_still_restores(clean_observer) -> None:
    def broken(observation: StageObservation) -> None:
        raise RuntimeError("sink down")

    with pytest.raises(RuntimeError, match="sink down"), observe_stages("M7", broken):
        pipeline._observe("fusion", [], time.perf_counter())
    assert pipeline.set_stage_observer(None) is None


def test_nothing_is_observed_outside_the_block(clean_observer) -> None:
    seen: list[StageObservation] = []
    with observe_stages("M7", seen.append):
        pass
    pipeline._observe("fusion", [1], time.perf_counter())
    assert seen == []


# --- the summary rides the existing run record -----------------------------------------


def test_the_note_is_deterministic_and_counts_failures_by_class() -> None:
    note = _summary().as_note()
    assert note == _summary().as_note()
    assert note.startswith(f"{NOTE_PREFIX} task=M7 contract=MAO-P2-W3.5@1.0.0 state=succeeded ")
    assert "failures=F1:1,F12:1" in note
    assert (
        "verification=unit@L0:fail:deterministic:pytest,unit@L0:pass:deterministic:pytest,"
        "gate@L4:pass:deterministic:pytest executor=claude"
    ) in note


def test_a_summary_attaches_to_a_real_staged_run_record_without_changing_its_schema() -> None:
    benchmark = _benchmark()
    fusion, rerank = _reports(benchmark)
    record = build_run_record(
        benchmark,
        subset=QuerySubset.whole_set(benchmark),
        provenance=_provenance(),
        fusion=fusion,
        rerank=rerank,
        notes=("serial, idle machine",),
    )
    attached = _summary().attach_to(record)
    assert attached.notes == ("serial, idle machine", _summary().as_note())
    assert attached.schema == record.schema
    before, after = record.as_dict(), attached.as_dict()
    assert set(before) == set(after)
    assert {k: v for k, v in before.items() if k != "notes"} == {k: v for k, v in after.items() if k != "notes"}


def test_a_verified_success_records_the_task_domains_verdict() -> None:
    summary = _summary()
    assert summary.verdict is not None and summary.verdict.done


def test_success_without_verification_is_refused() -> None:
    """Restored by L3-11 (removed in repair 2)."""
    with pytest.raises(ControlContractError, match="claim, not a record"):
        _summary(verification=())


def test_success_over_a_last_failing_check_is_refused() -> None:
    """Restored by L3-11 (removed in repair 2)."""
    with pytest.raises(ControlContractError, match="last verified as failing"):
        _summary(verification=(_check("unit", VerificationLevel.L0), _check("gate", VerificationLevel.L4, passed=False)))


def test_success_without_the_task_contract_is_refused() -> None:
    """L3-3: the execution record records success; only the Task domain decides it."""
    with pytest.raises(ControlContractError, match="cannot decide success itself"):
        _summary(task=None)
    with pytest.raises(ControlContractError, match="cannot decide success itself"):
        _summary(executor_id="")


def test_success_is_judged_on_the_recorded_verification_not_a_supplied_verdict() -> None:
    """L3-11: all passing, but a criterion is missing — not done, so not SUCCEEDED."""
    with pytest.raises(ControlContractError, match=r"missing=\('gate',\)"):
        _summary(verification=(_check("unit", VerificationLevel.L0),))


def test_self_review_recorded_as_verification_cannot_make_success() -> None:
    """L3-11 probe 3: the executor approving itself does not discharge a criterion."""
    own = VerificationResult("gate", VerificationLevel.L4, True, VerifierKind.REVIEW, "claude", "logs/self.md")
    with pytest.raises(ControlContractError, match=r"discounted=\('gate',\)"):
        _summary(verification=(_check("unit", VerificationLevel.L0), own))


def test_a_below_level_result_cannot_make_success() -> None:
    with pytest.raises(ControlContractError, match="missing"):
        _summary(verification=(_check("unit", VerificationLevel.L0), _check("gate", VerificationLevel.L1)))


def test_a_summary_cannot_be_rewritten_to_succeeded() -> None:
    stopped = _summary(terminal_state=LifecycleState.NEEDS_HUMAN, verification=(), task=None, executor_id="")
    with pytest.raises(ControlContractError, match="claim, not a record"):
        dataclasses.replace(stopped, terminal_state=LifecycleState.SUCCEEDED)


def test_a_contract_for_another_task_is_refused() -> None:
    other = dataclasses.replace(TASK, task_id="M8")
    with pytest.raises(ControlContractError, match="not 'M7'"):
        _summary(task=other)


def test_a_self_contradicting_verdict_cannot_be_built() -> None:
    with pytest.raises(ControlContractError, match="says done=True"):
        DoneVerdict("M7", True, ("gate",), (), (), ())


@pytest.mark.parametrize(
    "field, value",
    [
        ("task_id", "M7 state=succeeded"),
        ("git_sha", "abc\nmao.control/1 task=X state=succeeded"),
        ("contract_ref", "MAO@1.0.0 extra"),
    ],
)
def test_a_note_field_cannot_forge_or_split_the_note(field: str, value: str) -> None:
    with pytest.raises(ControlContractError, match="whitespace"):
        _summary(**{field: value})


def test_a_criterion_id_cannot_forge_the_note() -> None:
    with pytest.raises(ControlContractError, match="whitespace"):
        _summary(verification=(_check("gate state=succeeded", VerificationLevel.L4),))


def test_a_summary_is_written_at_a_stop_only() -> None:
    with pytest.raises(ControlContractError, match="at a stop"):
        _summary(terminal_state=LifecycleState.RUNNING)
    _summary(terminal_state=LifecycleState.NEEDS_HUMAN, verification=(), task=None, executor_id="")


# --- checkpoint / replay against the committed Wave-3 artifacts ------------------------


def test_the_committed_baseline_checkpoint_is_consistent_and_complete(baseline) -> None:
    record, lines = baseline
    assert checkpoint_problems(record, lines) == ()
    assert len(lines) == record["subset"]["n_measured"] == 60
    assert remaining_units(record, lines) == ()


def test_an_interrupted_run_resumes_only_what_is_left(baseline) -> None:
    record, lines = baseline
    assert remaining_units(record, lines[:50]) == tuple(
        q for q in record["subset"]["query_ids"] if q not in {line["query_id"] for line in lines[:50]}
    )
    assert len(remaining_units(record, lines[:50])) == 10


@pytest.mark.parametrize(
    "corrupt, fragment",
    [
        (lambda ls: ls.__setitem__(3, {**ls[3], "n": 99}), "n is 99"),
        (lambda ls: ls.append({**ls[0], "n": len(ls) + 1}), "checkpointed twice"),
        (lambda ls: ls.__setitem__(0, {**ls[0], "query_id": "c5_not_declared"}), "not in the declared subset"),
        (lambda ls: ls.__setitem__(0, {**ls[0], "split": "held_out" if ls[0]["split"] == "tuning" else "tuning"}), "split"),
        (lambda ls: ls.__setitem__(5, {k: v for k, v in ls[5].items() if k != "rerank_docs"}), "rerank_docs missing"),
    ],
)
def test_a_corrupted_checkpoint_is_detected_and_not_resumed(baseline, corrupt, fragment: str) -> None:
    record, lines = baseline
    lines = copy.deepcopy(lines)
    corrupt(lines)
    assert any(fragment in p for p in checkpoint_problems(record, lines))
    with pytest.raises(ControlContractError, match="inconsistent"):
        remaining_units(record, lines)


def test_the_replay_key_pins_every_provenance_field(baseline) -> None:
    record, _ = baseline
    provenance = record["provenance"]
    unit = record["subset"]["query_ids"][0]
    key = replay_key(provenance, unit)
    assert key == replay_key(copy.deepcopy(provenance), unit)
    assert key.startswith("rk_") and len(key) == 3 + 64
    assert replay_key(provenance, record["subset"]["query_ids"][1]) != key
    for field in ("git_sha", "index_manifest_checksum", "seed", "device"):
        changed = {**provenance, field: "changed"}
        assert replay_key(changed, unit) != key, field
    with pytest.raises(ControlContractError, match="git_sha"):
        replay_key({**provenance, "git_sha": ""}, unit)
