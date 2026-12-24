"""Execution-domain lifecycle, failure taxonomy, and bounded recovery.

Three rules from the engineering core, made executable:

* **Explicit lifecycle.** A task moves through named states along a declared
  transition table. ``SUCCEEDED`` is reachable only from ``VERIFYING``: nothing
  becomes done without passing through verification.
* **Classify before recovering.** A failure is one of F1-F12 before anything is
  retried. "Try again" is not a recovery policy.
* **Every loop is bounded.** Each recoverable class draws on one pool of the
  task's :class:`~mao.control.task.RecoveryBudget`. When the pool is spent the
  decision is ESCALATE, never another attempt. Classes the contract says must
  not be retried — an invalid assumption, a missing requirement, a trust,
  privacy or security violation — escalate on first sight.

:func:`decide` is a pure function of the failure, the failures already seen and
the budget. It keeps no count of its own: the caller's history is the input, so
there is no second place for attempt state to live and drift.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from mao.control.errors import ControlContractError
from mao.control.task import RecoveryBudget


class LifecycleState(str, Enum):
    PENDING = "pending"
    READY = "ready"
    CLAIMED = "claimed"
    RUNNING = "running"
    VERIFYING = "verifying"
    SUCCEEDED = "succeeded"
    BLOCKED = "blocked"
    RETRY_WAIT = "retry_wait"
    REPAIR = "repair"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"
    SUPERSEDED = "superseded"
    NEEDS_HUMAN = "needs_human"


S = LifecycleState

#: States with no way out. NEEDS_HUMAN is deliberately NOT terminal: it is a
#: stop that a human decision resumes, cancels or supersedes.
TERMINAL: frozenset[LifecycleState] = frozenset(
    {S.SUCCEEDED, S.FAILED, S.CANCELLED, S.SKIPPED, S.SUPERSEDED}
)

TRANSITIONS: Mapping[LifecycleState, frozenset[LifecycleState]] = MappingProxyType(
    {
        S.PENDING: frozenset({S.READY, S.BLOCKED, S.CANCELLED, S.SKIPPED, S.SUPERSEDED}),
        S.BLOCKED: frozenset({S.READY, S.NEEDS_HUMAN, S.CANCELLED, S.SUPERSEDED}),
        S.READY: frozenset({S.CLAIMED, S.BLOCKED, S.CANCELLED, S.SUPERSEDED}),
        S.CLAIMED: frozenset({S.RUNNING, S.READY, S.CANCELLED}),
        S.RUNNING: frozenset(
            {S.VERIFYING, S.REPAIR, S.RETRY_WAIT, S.BLOCKED, S.FAILED, S.NEEDS_HUMAN, S.CANCELLED}
        ),
        S.VERIFYING: frozenset(
            {S.SUCCEEDED, S.REPAIR, S.RETRY_WAIT, S.FAILED, S.NEEDS_HUMAN, S.CANCELLED}
        ),
        S.REPAIR: frozenset({S.RUNNING, S.VERIFYING, S.FAILED, S.NEEDS_HUMAN, S.CANCELLED}),
        S.RETRY_WAIT: frozenset({S.RUNNING, S.FAILED, S.NEEDS_HUMAN, S.CANCELLED}),
        S.NEEDS_HUMAN: frozenset({S.READY, S.FAILED, S.CANCELLED, S.SUPERSEDED}),
        **{state: frozenset() for state in TERMINAL},
    }
)


def require_transition(current: LifecycleState, target: LifecycleState) -> LifecycleState:
    """Return *target* if the table allows ``current -> target``; raise otherwise."""
    if target not in TRANSITIONS[current]:
        raise ControlContractError(
            f"lifecycle transition {current.value} -> {target.value} is not allowed"
        )
    return target


class FailureClass(str, Enum):
    """AGENT_ENGINEERING_CORE §13, verbatim."""

    F1_IMPLEMENTATION = "F1"
    F2_VERIFICATION = "F2"
    F3_DEPENDENCY = "F3"
    F4_INFRASTRUCTURE = "F4"
    F5_TOOL = "F5"
    F6_INVALID_ASSUMPTION = "F6"
    F7_MISSING_REQUIREMENT = "F7"
    F8_CONTEXT_INSUFFICIENCY = "F8"
    F9_TRUST_BOUNDARY = "F9"
    F10_BUDGET_EXCEEDED = "F10"
    F11_HUMAN_DECISION = "F11"
    F12_NON_DETERMINISTIC = "F12"


F = FailureClass


class RecoveryAction(str, Enum):
    LOCAL_REPAIR = "local_repair"
    RETRY = "retry"
    EXPAND_CONTEXT = "expand_context"
    WAIT_FOR_DEPENDENCY = "wait_for_dependency"
    ESCALATE = "escalate"


@dataclass(frozen=True)
class _Route:
    action: RecoveryAction
    pool: str | None  # the RecoveryBudget field this action draws on; None = unbudgeted
    next_state: LifecycleState


#: Which pool each class draws on. Classes sharing a pool share one bound: two
#: implementation fixes and a verification fix are three local repairs, not two
#: of one kind and one of another.
_ROUTES: Mapping[FailureClass, _Route] = MappingProxyType(
    {
        F.F1_IMPLEMENTATION: _Route(RecoveryAction.LOCAL_REPAIR, "ordinary_local_repair_max", S.REPAIR),
        F.F2_VERIFICATION: _Route(RecoveryAction.LOCAL_REPAIR, "ordinary_local_repair_max", S.REPAIR),
        F.F4_INFRASTRUCTURE: _Route(
            RecoveryAction.RETRY, "infrastructure_tool_flaky_retry_max", S.RETRY_WAIT
        ),
        F.F5_TOOL: _Route(RecoveryAction.RETRY, "infrastructure_tool_flaky_retry_max", S.RETRY_WAIT),
        F.F12_NON_DETERMINISTIC: _Route(
            RecoveryAction.RETRY, "infrastructure_tool_flaky_retry_max", S.RETRY_WAIT
        ),
        F.F8_CONTEXT_INSUFFICIENCY: _Route(
            RecoveryAction.EXPAND_CONTEXT, "lazy_context_expansion_max", S.RETRY_WAIT
        ),
        F.F6_INVALID_ASSUMPTION: _Route(
            RecoveryAction.RETRY, "invalid_assumption_blind_retry", S.RETRY_WAIT
        ),
        F.F3_DEPENDENCY: _Route(RecoveryAction.WAIT_FOR_DEPENDENCY, None, S.BLOCKED),
        F.F7_MISSING_REQUIREMENT: _Route(RecoveryAction.ESCALATE, None, S.NEEDS_HUMAN),
        F.F9_TRUST_BOUNDARY: _Route(RecoveryAction.ESCALATE, None, S.NEEDS_HUMAN),
        F.F10_BUDGET_EXCEEDED: _Route(RecoveryAction.ESCALATE, None, S.NEEDS_HUMAN),
        F.F11_HUMAN_DECISION: _Route(RecoveryAction.ESCALATE, None, S.NEEDS_HUMAN),
    }
)


def budget_pool(failure: FailureClass) -> str | None:
    """The budget field *failure* draws on, or None if it is never retried."""
    return _ROUTES[failure].pool


@dataclass(frozen=True)
class RecoveryDecision:
    failure: FailureClass
    action: RecoveryAction
    next_state: LifecycleState
    attempt: int  # 1-based attempt this decision authorises within its pool; 0 = none
    limit: int    # the pool's bound; 0 for unbudgeted classes
    reason: str


def decide(
    failure: FailureClass,
    prior_failures: Sequence[FailureClass],
    budget: RecoveryBudget,
) -> RecoveryDecision:
    """What to do about *failure*, given every earlier failure of the same task."""
    route = _ROUTES[failure]
    if route.pool is None:
        return RecoveryDecision(
            failure=failure,
            action=route.action,
            next_state=route.next_state,
            attempt=0,
            limit=0,
            reason=f"{failure.value} is never retried: {route.action.value}",
        )
    limit = getattr(budget, route.pool)
    used = sum(1 for earlier in prior_failures if _ROUTES[earlier].pool == route.pool)
    if used >= limit:
        return RecoveryDecision(
            failure=failure,
            action=RecoveryAction.ESCALATE,
            next_state=S.NEEDS_HUMAN,
            attempt=0,
            limit=limit,
            reason=(
                f"{failure.value}: {route.pool} spent ({used}/{limit}); escalating as "
                f"{F.F10_BUDGET_EXCEEDED.value}"
            ),
        )
    return RecoveryDecision(
        failure=failure,
        action=route.action,
        next_state=route.next_state,
        attempt=used + 1,
        limit=limit,
        reason=f"{failure.value}: {route.action.value} {used + 1}/{limit} from {route.pool}",
    )


__all__ = [
    "TERMINAL",
    "TRANSITIONS",
    "FailureClass",
    "LifecycleState",
    "RecoveryAction",
    "RecoveryDecision",
    "budget_pool",
    "decide",
    "require_transition",
]
