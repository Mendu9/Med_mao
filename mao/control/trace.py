"""Execution trace, checkpoint and replay — carried by the §5.4 infrastructure, not beside it.

Wave 3.5 adds no ledger. Everything here either rides an existing seam or reads
an existing artifact:

* :func:`observe_stages` installs through
  :func:`mao.rag.retrieval.pipeline.set_stage_observer`, **chains** to whatever
  observer was already installed (the benchmark runner's, when there is one)
  and restores it on exit. It emits :class:`StageObservation` values that hold a
  stage name, a count and a duration — never a chunk, a document id or text.
  Like the pipeline's own ``_observe``, it does not catch: a failing observer
  fails the run.
* :class:`ExecutionSummary` is what a task's execution amounted to: its terminal
  state, its classified failures in order, and its verification results. It
  renders to one deterministic line and is attached to a
  :class:`~mao.eval.run_record.StagedRunRecord` through that record's existing
  ``notes`` field (:meth:`ExecutionSummary.attach_to`), so the record's schema,
  its validation and ``reports/baseline.json`` are all unchanged.
* The checkpoint/replay contract is the one the benchmark runner already
  writes: one fsync'd JSONL line per measured unit, beside a run record whose
  provenance pins what ran. :func:`checkpoint_problems` says whether a
  checkpoint is consistent with its record, :func:`remaining_units` is the
  "resume C, not A+B+C" set, and :func:`replay_key` names a unit's exact
  replay identity from the record's provenance.
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from mao.control.errors import ControlContractError, require_text, require_token
from mao.control.lifecycle import TERMINAL, FailureClass, LifecycleState
from mao.control.task import DoneVerdict, TaskContract, VerificationResult, definition_of_done

if TYPE_CHECKING:
    from mao.eval.run_record import StagedRunRecord

#: Prefix and version of the note an :class:`ExecutionSummary` renders to.
#: /2 (W4, L3R-2): the note names the executor, and each verification entry its
#: verifier kind and id, so the self-review discount can be re-checked from the
#: run record alone.
NOTE_PREFIX = "mao.control/2"

#: The observer seam is process-global and serial by rule S1 (L3-4). One thread
#: at a time may observe; the same thread may nest (LIFO), which chains.
_OBSERVING = threading.RLock()


@dataclass(frozen=True)
class StageObservation:
    """One pipeline stage, observed. Content-free by construction."""

    task_id: str
    stage: str
    n_items: int
    elapsed_ms: float


class _StageObservationScope:
    """The context manager :func:`observe_stages` returns. See there."""

    def __init__(self, task_id: str, sink: Callable[[StageObservation], None]) -> None:
        self._task_id = require_text(task_id, "task_id")
        self._sink = sink
        self._previous: Any = None
        self._active = False

    def _chained(self, stage: str, chunks: Sequence[Any], elapsed: float) -> None:
        if self._previous is not None:
            self._previous(stage, chunks, elapsed)
        self._sink(
            StageObservation(task_id=self._task_id, stage=stage, n_items=len(chunks), elapsed_ms=elapsed * 1000.0)
        )

    def __enter__(self) -> None:
        from mao.rag.retrieval import pipeline

        if not _OBSERVING.acquire(blocking=False):
            raise ControlContractError(
                "observe_stages is serial-only: another thread is already observing the "
                "process-global stage seam (rule S1); refusing to attribute its retrievals "
                f"to {self._task_id!r}"
            )
        try:
            self._previous = pipeline.set_stage_observer(self._chained)
        except BaseException:
            _OBSERVING.release()
            raise
        self._active = True

    def __exit__(self, *exc: object) -> None:
        from mao.rag.retrieval import pipeline

        if not self._active:
            return
        current = pipeline.set_stage_observer(self._chained)
        if current != self._chained:
            pipeline.set_stage_observer(current)  # leave the live inner observer installed
            raise ControlContractError(
                f"observe_stages({self._task_id!r}) exited out of order: an inner observation "
                "is still installed. Exit the innermost observation first."
            )
        pipeline.set_stage_observer(self._previous)
        self._active = False
        _OBSERVING.release()


def observe_stages(task_id: str, sink: Callable[[StageObservation], None]) -> _StageObservationScope:
    """Observe ``retrieve()``'s stages for *task_id* through the existing observer seam.

    Serial-only, like the seam it rides (L3-4). The seam is one process-global
    slot that ``pipeline.py`` documents as benchmark-only and serial under S1, so
    this refuses rather than interleaves:

    * a second thread entering while one observes raises — otherwise every
      ``retrieve()`` in the process would be attributed to the first task;
    * an exit that is not the innermost one raises and leaves the slot alone —
      otherwise it would restore a stale observer over a live one. The exit can
      be retried once the inner observation has closed.

    LIFO nesting on one thread still chains, as before. Like the pipeline's own
    ``_observe``, it does not catch: a failing sink fails the run.
    """
    return _StageObservationScope(task_id, sink)


@dataclass(frozen=True)
class ExecutionSummary:
    """What one task's execution amounted to. Written once, at the end; never updated."""

    task_id: str
    contract_ref: str  # "<contract id>@<version>"
    terminal_state: LifecycleState
    failures: tuple[FailureClass, ...]
    verification: tuple[VerificationResult, ...]
    git_sha: str
    #: The contract this execution was judged against, and who executed it.
    #: Required for SUCCEEDED: the Task domain's done check is re-run over exactly
    #: the ``verification`` recorded here, so the record cannot say "succeeded"
    #: about results it does not carry (see :func:`mao.control.task.definition_of_done`).
    task: TaskContract | None = None
    executor_id: str = ""

    def __post_init__(self) -> None:
        for name in ("task_id", "contract_ref", "git_sha"):
            _require_token(getattr(self, name), name)
        if "@" not in self.contract_ref:
            raise ControlContractError("contract_ref must be '<contract id>@<version>'")
        if self.executor_id != "":
            require_token(self.executor_id, "executor_id")
        object.__setattr__(self, "failures", tuple(self.failures))
        object.__setattr__(self, "verification", tuple(self.verification))
        for result in self.verification:
            _require_token(result.criterion_id, "criterion_id")
        if self.terminal_state not in TERMINAL and self.terminal_state is not LifecycleState.NEEDS_HUMAN:
            raise ControlContractError(
                f"a summary is written at a stop, not at {self.terminal_state.value}"
            )
        if self.task is not None:
            if not isinstance(self.task, TaskContract):
                raise ControlContractError(
                    f"task must be a TaskContract read from the authorization contract, got "
                    f"{type(self.task).__name__}"
                )
            if self.task.task_id != self.task_id:
                raise ControlContractError(
                    f"task contract is {self.task.task_id!r}, not {self.task_id!r}"
                )
        if self.terminal_state is LifecycleState.SUCCEEDED:
            self._require_verified_success()

    def _require_verified_success(self) -> None:
        """SUCCEEDED is recorded only when the recorded verification makes the task done."""
        if not self.verification:
            raise ControlContractError("SUCCEEDED with no verification result is a claim, not a record")
        latest: dict[str, bool] = {}
        for result in self.verification:
            latest[result.criterion_id] = result.passed
        unresolved = sorted(cid for cid, ok in latest.items() if not ok)
        if unresolved:
            raise ControlContractError(f"SUCCEEDED while criteria {unresolved} last verified as failing")
        if self.task is None or not self.executor_id.strip():
            raise ControlContractError(
                "SUCCEEDED needs the task contract and executor id, so the Task domain's done "
                "check can be run over the recorded verification; the execution record cannot "
                "decide success itself"
            )
        if self.task.contract_ref != self.contract_ref:
            # L3R-1: judge against the contract the record names, not one the caller built.
            raise ControlContractError(
                f"SUCCEEDED against a task whose contract_ref is {self.task.contract_ref!r}, not "
                f"{self.contract_ref!r}; take the task from the TaskGraph of the named contract"
            )
        verdict = definition_of_done(self.task, self.verification, executor_id=self.executor_id)
        if not verdict.done:
            raise ControlContractError(
                f"SUCCEEDED but the recorded verification does not make {self.task_id!r} done: "
                f"missing={verdict.missing} failed={verdict.failed} "
                f"unrecognised={verdict.unrecognised} discounted={verdict.discounted}"
            )

    @property
    def verdict(self) -> DoneVerdict | None:
        """The Task domain's verdict over the recorded verification, when the task is known."""
        if self.task is None or not self.executor_id.strip():
            return None
        return definition_of_done(self.task, self.verification, executor_id=self.executor_id)

    @property
    def failure_counts(self) -> Mapping[str, int]:
        return dict(sorted(Counter(f.value for f in self.failures).items(), key=lambda kv: int(kv[0][1:])))

    def as_note(self) -> str:
        """One deterministic, content-free line for a run record's ``notes``."""
        failures = ",".join(f"{k}:{v}" for k, v in self.failure_counts.items()) or "none"
        checks = ",".join(
            f"{r.criterion_id}@{r.level.value}:{'pass' if r.passed else 'fail'}:"
            f"{r.verifier_kind.value}:{r.verifier_id}"
            for r in self.verification
        ) or "none"
        return (
            f"{NOTE_PREFIX} task={self.task_id} contract={self.contract_ref} "
            f"state={self.terminal_state.value} git={self.git_sha} failures={failures} "
            f"verification={checks} executor={self.executor_id or 'none'}"
        )

    def attach_to(self, record: StagedRunRecord) -> StagedRunRecord:
        """*record* with this summary appended to its notes. The record re-validates itself."""
        return replace(record, notes=(*record.notes, self.as_note()))


def _require_token(value: object, name: str) -> str:
    """A note field: non-empty and free of whitespace, so it cannot forge or split a note."""
    return require_token(value, name)


def replay_key(provenance: Mapping[str, object], unit_id: str) -> str:
    """The exact replay identity of *unit_id* under a run record's ``provenance`` block.

    Two units with equal keys were (or would be) run by the same code, against the
    same artifacts, with the same configuration and environment — so re-running
    one is a replay of the other. Every provenance field participates, including
    library versions and thread counts: an exact replay is an exact one.
    """
    require_text(unit_id, "unit_id")
    if not provenance.get("git_sha"):
        raise ControlContractError("provenance without a git_sha names no code to replay")
    canonical = json.dumps({"provenance": provenance, "unit": unit_id}, sort_keys=True, ensure_ascii=True)
    return "rk_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _scored_splits(record: Mapping[str, Any]) -> dict[str, str]:
    """query_id -> split, as the record's fusion stage scored it."""
    out: dict[str, str] = {}
    for split in record["stages"]["fusion"]["splits"]:
        for row in split["per_query"]:
            out[row["query_id"]] = row["split"]
    return out


def checkpoint_problems(record: Mapping[str, Any], lines: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Every inconsistency between a run record and its per-unit checkpoint. Empty means consistent.

    A complete checkpoint has one line per declared unit, numbered 1..N in the
    order written, each unit once, each in the split the record scored it under.
    A partial checkpoint (an interrupted run) is consistent too, provided every
    line it does have is right; :func:`remaining_units` then says what is left.
    """
    problems: list[str] = []
    declared = list(record["subset"]["query_ids"])
    splits = _scored_splits(record)
    seen: set[str] = set()
    for expected_n, line in enumerate(lines, start=1):
        unit = str(line.get("query_id", ""))
        if line.get("n") != expected_n:
            problems.append(f"line {expected_n}: n is {line.get('n')!r}, expected {expected_n}")
        if unit not in declared:
            problems.append(f"line {expected_n}: {unit!r} is not in the declared subset")
            continue
        if unit in seen:
            problems.append(f"line {expected_n}: {unit!r} checkpointed twice")
        seen.add(unit)
        if splits and splits.get(unit) != line.get("split"):
            problems.append(f"line {expected_n}: {unit!r} split {line.get('split')!r} != {splits.get(unit)!r}")
        for key in ("fusion_docs", "rerank_docs"):
            if not isinstance(line.get(key), list):
                problems.append(f"line {expected_n}: {key} missing")
    return tuple(problems)


def remaining_units(record: Mapping[str, Any], lines: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Declared units the checkpoint does not cover, in declared order. Refuses a bad checkpoint."""
    problems = checkpoint_problems(record, lines)
    if problems:
        raise ControlContractError(f"checkpoint is inconsistent with its record: {problems[:3]}")
    done = {line["query_id"] for line in lines}
    return tuple(unit for unit in record["subset"]["query_ids"] if unit not in done)


__all__ = [
    "NOTE_PREFIX",
    "ExecutionSummary",
    "StageObservation",
    "checkpoint_problems",
    "observe_stages",
    "remaining_units",
    "replay_key",
]
