"""Worker contracts: work goes to a capability, never to a vendor.

A :class:`WorkerSpec` says what a worker can do and which trust classes it may
be handed. Who provides it — the provider, model id or model role — is carried
as :class:`ProviderMetadata` for traceability and is read by nothing that makes
a decision. :func:`assign` is a pure function of capabilities, trust classes and
worker ids; swapping every provider leaves every assignment unchanged, which
``tests/control/test_worker.py`` checks directly.

Two existing policies are reused here rather than restated:

* an *external* worker may not accept a class in
  :data:`mao.trust.classes.NEVER_EXTERNAL`. Declaring such a worker is refused
  at construction, so the egress policy holds at the worker boundary as well as
  at the gateway. This module cannot widen that policy; it only reads it.
* a :class:`WorkerResult` reports what the worker did, not whether the task is
  done. It has no field that could say so. Completion is
  :func:`mao.control.task.definition_of_done`'s decision.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

from mao.control.errors import ControlContractError, require_text
from mao.control.evidence import EvidenceRef
from mao.control.lifecycle import FailureClass
from mao.trust.classes import NEVER_EXTERNAL, TrustClass


class Capability(str, Enum):
    """What a task may require. Architecture Core Terms plus the engineering tools."""

    RETRIEVAL = "retrieval"
    EXTRACTION = "extraction"
    APPLICABILITY = "applicability"
    SUMMARIZATION = "summarization"
    VISION = "vision"
    VERIFICATION = "verification"
    REPO_READ = "repo_read"
    REPO_WRITE = "repo_write"
    SHELL = "shell"
    TEST_RUN = "test_run"
    REVIEW = "review"


@dataclass(frozen=True)
class ProviderMetadata:
    """Who currently fills a worker slot. Metadata only: no decision reads it."""

    provider: str = ""
    model_id: str = ""
    model_role: str = ""


@dataclass(frozen=True)
class WorkerSpec:
    worker_id: str
    capabilities: frozenset[Capability]
    accepted_trust_classes: frozenset[TrustClass]
    external: bool
    provider: ProviderMetadata = field(default_factory=ProviderMetadata)

    def __post_init__(self) -> None:
        require_text(self.worker_id, "worker_id")
        object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        object.__setattr__(self, "accepted_trust_classes", frozenset(self.accepted_trust_classes))
        if not self.capabilities:
            raise ControlContractError(f"worker {self.worker_id!r} declares no capability")
        if self.external:
            forbidden = self.accepted_trust_classes & NEVER_EXTERNAL
            if forbidden:
                raise ControlContractError(
                    f"external worker {self.worker_id!r} declares it accepts "
                    f"{sorted(c.value for c in forbidden)}; no external destination may receive "
                    "those classes under the approved policy, and a worker contract cannot "
                    "change that"
                )


@dataclass(frozen=True)
class WorkRequirement:
    """What one task needs from whoever executes it."""

    task_id: str
    capabilities: frozenset[Capability]
    input_trust_classes: frozenset[TrustClass] = frozenset()
    #: Workers that must NOT take this work — the executor, for a review task.
    independent_of: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        require_text(self.task_id, "task_id")
        if not self.capabilities:
            raise ControlContractError(f"requirement for {self.task_id!r} names no capability")


def eligible(requirement: WorkRequirement, workers: Iterable[WorkerSpec]) -> tuple[WorkerSpec, ...]:
    """Workers that can take *requirement*, least-capable first, then by id."""
    fit = [
        w
        for w in workers
        if requirement.capabilities <= w.capabilities
        and requirement.input_trust_classes <= w.accepted_trust_classes
        and w.worker_id not in requirement.independent_of
    ]
    return tuple(sorted(fit, key=lambda w: (len(w.capabilities), w.worker_id)))


def assign(requirement: WorkRequirement, workers: Iterable[WorkerSpec]) -> WorkerSpec:
    """The least-privileged eligible worker. Raises when there is none (an F3 dependency gap)."""
    candidates = eligible(requirement, workers)
    if not candidates:
        raise ControlContractError(
            f"no worker offers {sorted(c.value for c in requirement.capabilities)} for "
            f"{sorted(t.value for t in requirement.input_trust_classes)} "
            f"(task {requirement.task_id!r})"
        )
    return candidates[0]


class ResultStatus(str, Enum):
    COMPLETED = "completed"  # the worker finished its attempt — NOT "the task is done"
    FAILED = "failed"


@dataclass(frozen=True)
class WorkerResult:
    """What one attempt produced. References and classifications only; no success claim."""

    task_id: str
    worker_id: str
    status: ResultStatus
    outputs: tuple[str, ...] = ()
    evidence_refs: tuple[EvidenceRef, ...] = ()
    failure_class: FailureClass | None = None

    def __post_init__(self) -> None:
        require_text(self.task_id, "task_id")
        require_text(self.worker_id, "worker_id")
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        for ref in self.evidence_refs:
            if not isinstance(ref, EvidenceRef):
                raise ControlContractError(
                    f"evidence_refs holds a {type(ref).__name__}; a worker returns evidence only "
                    "as provenance-bearing EvidenceRef values"
                )
        if self.status is ResultStatus.FAILED and self.failure_class is None:
            raise ControlContractError("a failed result must be classified before it is recovered")
        if self.status is ResultStatus.COMPLETED and self.failure_class is not None:
            raise ControlContractError("a completed result carries no failure class")


__all__ = [
    "Capability",
    "ProviderMetadata",
    "ResultStatus",
    "WorkRequirement",
    "WorkerResult",
    "WorkerSpec",
    "assign",
    "eligible",
]
