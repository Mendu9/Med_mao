"""Task-domain contracts: what work exists, what it depends on, and what "done" means.

The Task domain owns success. That is the whole reason this module exists as
something other than a list of dicts: the executor of a task must not be able to
redefine the criteria it is judged by, and a worker must not be able to declare
itself finished. So

* :class:`TaskContract` is frozen, and its criteria are fixed at construction;
* :func:`definition_of_done` decides completion from the contract's criteria and
  from verification results — never from anything the worker reports about
  itself, and never from a result for a criterion the contract does not name;
* :class:`RecoveryBudget` carries the contract's bounds, and refuses the one
  setting no task may choose for itself: automatic repair of a trust, privacy or
  security failure.

Nothing here stores progress. A :class:`TaskGraph` answers "what is ready given
this set of completed ids" as a pure function; *which* ids are complete lives in
the run record, the review evidence and Git, as it did in Wave 3.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from mao.control.errors import ControlContractError, require_text, require_token


class VerificationLevel(str, Enum):
    """The contract's verification hierarchy, cheapest first."""

    L0 = "L0"  # focused unit / static / schema / validator checks
    L1 = "L1"  # task / component and affected-contract tests
    L2 = "L2"  # integration plus impacted regression
    L3 = "L3"  # independent architecture / semantic review
    L4 = "L4"  # full applicable compatibility / regression gate

    @property
    def rank(self) -> int:
        return int(self.value[1:])


class VerifierKind(str, Enum):
    """Who produced a verification result. Decides whether it can count."""

    DETERMINISTIC = "deterministic"  # a test, schema, validator or benchmark
    REVIEW = "review"                # a model or person reviewing the work
    HUMAN = "human"                  # an explicit human approval


#: W3_5_CONTRACT.yaml ``budgets``: upper bounds, not defaults. A successor
#: contract that changes them changes this table in the same reviewed diff.
CONTRACT_BUDGET_CEILINGS: Mapping[str, int] = MappingProxyType({
    "ordinary_local_repair_max": 2,
    "infrastructure_tool_flaky_retry_max": 2,
    "lazy_context_expansion_max": 1,
    "invalid_assumption_blind_retry": 0,
    "material_replan_under_same_contract": 0,
})


@dataclass(frozen=True)
class RecoveryBudget:
    """The contract's ``budgets`` block. Every loop a task can enter is bounded here."""

    ordinary_local_repair_max: int = 2
    infrastructure_tool_flaky_retry_max: int = 2
    lazy_context_expansion_max: int = 1
    invalid_assumption_blind_retry: int = 0
    material_replan_under_same_contract: int = 0
    trust_privacy_security_auto_repair: bool = False

    def __post_init__(self) -> None:
        for name, ceiling in CONTRACT_BUDGET_CEILINGS.items():
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ControlContractError(f"{name} must be a non-negative int, got {value!r}")
            if value > ceiling:
                raise ControlContractError(
                    f"{name}={value} exceeds the contract bound {ceiling}; a task may tighten "
                    "its budget but never widen it"
                )
        if self.trust_privacy_security_auto_repair is not False:
            raise ControlContractError(
                "trust_privacy_security_auto_repair must be False. A trust, privacy or "
                "security failure escalates; no task contract may opt into repairing one "
                "automatically."
            )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> RecoveryBudget:
        known = set(cls.__dataclass_fields__)
        unknown = set(raw) - known
        if unknown:
            raise ControlContractError(f"unknown budget key(s): {sorted(unknown)}")
        return cls(**raw)  # type: ignore[arg-type]


@dataclass(frozen=True)
class SuccessCriterion:
    """One condition a task must meet, and the lowest level that may establish it."""

    criterion_id: str
    description: str
    level: VerificationLevel = VerificationLevel.L1

    def __post_init__(self) -> None:
        require_text(self.criterion_id, "criterion_id")
        require_text(self.description, "description")


@dataclass(frozen=True)
class VerificationResult:
    """The outcome of checking one criterion. ``evidence`` is a path or id, never content."""

    criterion_id: str
    level: VerificationLevel
    passed: bool
    verifier_kind: VerifierKind
    verifier_id: str
    evidence: str

    def __post_init__(self) -> None:
        require_text(self.criterion_id, "criterion_id")
        require_token(self.verifier_id, "verifier_id")
        require_text(self.evidence, "evidence")


@dataclass(frozen=True)
class TaskContract:
    """One node of a task graph. Frozen: the executor cannot edit what it is judged by."""

    task_id: str
    purpose: str
    success_criteria: tuple[SuccessCriterion, ...]
    depends_on: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    context_profile: str = ""
    budget: RecoveryBudget = field(default_factory=RecoveryBudget)
    escalation: tuple[str, ...] = ()
    #: ``"<contract id>@<version>"`` of the authorization contract this task was
    #: read from; empty for a task no contract declared. Stamped by
    #: :func:`task_graph_from_contract`. An :class:`ExecutionSummary` may record
    #: success only against a task whose ref is the summary's own (L3R-1).
    contract_ref: str = ""

    def __post_init__(self) -> None:
        require_text(self.task_id, "task_id")
        require_text(self.purpose, "purpose")
        if self.contract_ref:
            require_token(self.contract_ref, "contract_ref")
            if "@" not in self.contract_ref:
                raise ControlContractError("contract_ref must be '<contract id>@<version>'")
        for name in ("success_criteria", "depends_on", "outputs", "escalation"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.success_criteria:
            raise ControlContractError(
                f"task {self.task_id!r} has no success criteria; a task that cannot fail "
                "cannot be verified"
            )
        ids = [c.criterion_id for c in self.success_criteria]
        if len(set(ids)) != len(ids):
            raise ControlContractError(f"task {self.task_id!r} repeats a criterion id")
        if self.task_id in self.depends_on:
            raise ControlContractError(f"task {self.task_id!r} depends on itself")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ControlContractError(f"task {self.task_id!r} lists a dependency twice")

    @property
    def criterion_ids(self) -> frozenset[str]:
        return frozenset(c.criterion_id for c in self.success_criteria)


@dataclass(frozen=True)
class DoneVerdict:
    """Whether a task is done, and — when it is not — exactly why."""

    task_id: str
    done: bool
    missing: tuple[str, ...]
    failed: tuple[str, ...]
    unrecognised: tuple[str, ...]
    discounted: tuple[str, ...]

    def __post_init__(self) -> None:
        require_text(self.task_id, "task_id")
        if self.done != (not self.missing and not self.failed and not self.unrecognised):
            raise ControlContractError(
                f"verdict for {self.task_id!r} says done={self.done} but lists missing="
                f"{self.missing}, failed={self.failed}, unrecognised={self.unrecognised}"
            )


def definition_of_done(
    task: TaskContract,
    results: Iterable[VerificationResult],
    *,
    executor_id: str,
) -> DoneVerdict:
    """Decide completion from the contract's criteria and independent verification.

    A criterion is met only by a passing result at or above its level. Three kinds
    of result are refused rather than counted:

    * a result for a criterion the contract does not name (``unrecognised``) —
      counting it would let an executor add the criteria it happens to pass;
    * a REVIEW or HUMAN result whose verifier is the executor itself
      (``discounted``) — an executor approving its own work is not
      verification, whatever it calls the approval. Deterministic
      results the executor ran still count: the test is the oracle, not the
      person who pressed enter;
    * a result below the criterion's level (``discounted``) — an L0 unit test
      cannot discharge a criterion the contract placed at the L4 gate.

    *results* is in the order the checks ran. For each criterion the **latest**
    counted result decides, which is what bounded repair means: a failure is
    repaired and the criterion re-verified, and the re-verification is the
    verdict. The failure itself is not lost — it is the execution summary's to
    record (:class:`mao.control.trace.ExecutionSummary`), not the verdict's.
    """
    require_token(executor_id, "executor_id")
    latest: dict[str, bool] = {}
    unrecognised: set[str] = set()
    discounted: set[str] = set()
    levels = {c.criterion_id: c.level for c in task.success_criteria}
    for result in results:
        if result.criterion_id not in levels:
            unrecognised.add(result.criterion_id)
            continue
        if result.verifier_kind is not VerifierKind.DETERMINISTIC and result.verifier_id == executor_id:
            discounted.add(result.criterion_id)
            continue
        if result.level.rank < levels[result.criterion_id].rank:
            discounted.add(result.criterion_id)
            continue
        latest[result.criterion_id] = result.passed
    failed = {cid for cid, passed in latest.items() if not passed}
    missing = set(levels) - set(latest)
    return DoneVerdict(
        task_id=task.task_id,
        done=not missing and not failed and not unrecognised,
        missing=tuple(sorted(missing)),
        failed=tuple(sorted(failed)),
        unrecognised=tuple(sorted(unrecognised)),
        discounted=tuple(sorted(discounted)),
    )


@dataclass(frozen=True)
class TaskGraph:
    """A validated, acyclic set of task contracts. Answers readiness; stores nothing."""

    graph_id: str
    version: str
    tasks: tuple[TaskContract, ...]

    def __post_init__(self) -> None:
        require_text(self.graph_id, "graph_id")
        require_text(self.version, "version")
        object.__setattr__(self, "tasks", tuple(self.tasks))
        ids = [t.task_id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ControlContractError(f"graph {self.graph_id!r} repeats a task id")
        known = set(ids)
        ref = f"{self.graph_id}@{self.version}"
        for task in self.tasks:
            if task.contract_ref and task.contract_ref != ref:
                raise ControlContractError(
                    f"task {task.task_id!r} has contract_ref {task.contract_ref!r}; this graph is {ref!r}"
                )
            unknown = set(task.depends_on) - known
            if unknown:
                raise ControlContractError(
                    f"task {task.task_id!r} depends on unknown task(s) {sorted(unknown)}"
                )
        self.topological_order()  # raises on a cycle

    def get(self, task_id: str) -> TaskContract:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        raise ControlContractError(f"graph {self.graph_id!r} has no task {task_id!r}")

    def topological_order(self) -> tuple[str, ...]:
        """Kahn's algorithm, ties broken by id, so the order is the same every time."""
        remaining = {t.task_id: set(t.depends_on) for t in self.tasks}
        order: list[str] = []
        while remaining:
            ready = sorted(tid for tid, deps in remaining.items() if not deps)
            if not ready:
                raise ControlContractError(
                    f"graph {self.graph_id!r} has a dependency cycle among {sorted(remaining)}"
                )
            for tid in ready:
                order.append(tid)
                del remaining[tid]
            for deps in remaining.values():
                deps.difference_update(ready)
        return tuple(order)

    def ready(self, completed: Iterable[str]) -> tuple[str, ...]:
        """Tasks not yet complete whose every dependency is complete, sorted by id."""
        done = set(completed)
        unknown = done - {t.task_id for t in self.tasks}
        if unknown:
            raise ControlContractError(f"completed set names unknown task(s) {sorted(unknown)}")
        return tuple(
            sorted(t.task_id for t in self.tasks if t.task_id not in done and set(t.depends_on) <= done)
        )


def task_graph_from_contract(contract: Mapping[str, object]) -> TaskGraph:
    """Build the task graph an authorization contract (``W3_5_CONTRACT.yaml`` shape) declares."""
    header = _mapping(contract.get("contract"), "contract")
    tasks_raw = _mapping(contract.get("tasks"), "tasks")
    budget = RecoveryBudget.from_mapping(_mapping(contract.get("budgets") or {}, "budgets"))
    escalation = tuple(str(e) for e in _sequence(contract.get("escalation") or [], "escalation"))
    contract_ref = f"{header.get('id', '')}@{header.get('version', '')}"
    tasks = []
    for task_id, raw_task in tasks_raw.items():
        raw = _mapping(raw_task, f"tasks.{task_id}")
        tasks.append(
            TaskContract(
                task_id=str(task_id),
                purpose=str(raw.get("purpose", "")),
                success_criteria=tuple(
                    SuccessCriterion(criterion_id=str(s), description=str(s))
                    for s in _sequence(raw.get("success") or [], f"tasks.{task_id}.success")
                ),
                depends_on=tuple(str(d) for d in _sequence(raw.get("depends_on") or [], "depends_on")),
                outputs=tuple(str(o) for o in _sequence(raw.get("outputs") or [], "outputs")),
                budget=budget,
                escalation=escalation,
                contract_ref=contract_ref,
            )
        )
    return TaskGraph(
        graph_id=str(header.get("id", "")),
        version=str(header.get("version", "")),
        tasks=tuple(tasks),
    )


def check_resolution(graph: TaskGraph, resolution: Mapping[str, object]) -> tuple[str, ...]:
    """Every way a resolved-execution document steps outside its contract. Empty means within.

    The resolution may add files, commands and subtasks. It may not add or drop a
    task, change a dependency, claim a different contract, store runtime state,
    or declare that scope or success changed without a successor contract.
    """
    problems: list[str] = []
    header = _mapping(resolution.get("resolution") or {}, "resolution")
    claimed = _mapping(header.get("contract") or {}, "resolution.contract")
    if str(claimed.get("id")) != graph.graph_id or str(claimed.get("version")) != graph.version:
        problems.append(
            f"resolution names contract {claimed.get('id')}@{claimed.get('version')}, "
            f"not {graph.graph_id}@{graph.version}"
        )
    for flag in ("runtime_state_store", "contains_task_status_or_events"):
        if header.get(flag) is not False:
            problems.append(f"resolution.{flag} must be false")
    tasks = _mapping(resolution.get("tasks") or {}, "tasks")
    declared = {t.task_id for t in graph.tasks}
    if set(tasks) != declared:
        problems.append(
            f"task set differs from the contract: added {sorted(set(tasks) - declared)}, "
            f"dropped {sorted(declared - set(tasks))}"
        )
    for task in graph.tasks:
        raw = tasks.get(task.task_id)
        if not isinstance(raw, Mapping):
            continue
        blocked_by = tuple(str(d) for d in _sequence(raw.get("blocked_by") or [], "blocked_by"))
        if sorted(blocked_by) != sorted(task.depends_on):
            problems.append(
                f"{task.task_id}: blocked_by {sorted(blocked_by)} != contract depends_on "
                f"{sorted(task.depends_on)}"
            )
    authority = _mapping(resolution.get("authority_resolution") or {}, "authority_resolution")
    if authority.get("material_conflicts"):
        problems.append("material_conflicts is non-empty: a successor contract is required")
    scope = _mapping(resolution.get("scope_check") or {}, "scope_check")
    expected = {
        "all_resolved_work_within_contract": True,
        "later_wave_features_introduced": False,
        "success_criteria_changed": False,
        "graph_topology_changed_materially": False,
        "successor_contract_required": False,
    }
    for key, want in expected.items():
        if scope.get(key) is not want:
            problems.append(f"scope_check.{key} must be {want}")
    return tuple(problems)


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ControlContractError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ControlContractError(f"{name} must be a list, got {type(value).__name__}")
    return value


__all__ = [
    "DoneVerdict",
    "RecoveryBudget",
    "SuccessCriterion",
    "TaskContract",
    "TaskGraph",
    "VerificationLevel",
    "VerificationResult",
    "VerifierKind",
    "CONTRACT_BUDGET_CEILINGS",
    "check_resolution",
    "definition_of_done",
    "task_graph_from_contract",
]
