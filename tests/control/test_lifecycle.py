"""Explicit lifecycle, classified failures, and recovery that always ends."""
from __future__ import annotations

import itertools

import pytest

from mao.control.errors import ControlContractError
from mao.control.lifecycle import (
    TERMINAL,
    TRANSITIONS,
    FailureClass,
    LifecycleState,
    RecoveryAction,
    budget_pool,
    decide,
    require_transition,
)
from mao.control.task import RecoveryBudget

S = LifecycleState
F = FailureClass
BUDGET = RecoveryBudget()


# --- lifecycle ---------------------------------------------------------------------


def test_every_state_has_a_row_and_terminal_states_have_no_exit() -> None:
    assert set(TRANSITIONS) == set(LifecycleState)
    assert TERMINAL == {S.SUCCEEDED, S.FAILED, S.CANCELLED, S.SKIPPED, S.SUPERSEDED}
    for state in TERMINAL:
        assert TRANSITIONS[state] == frozenset()


def test_needs_human_is_a_stop_not_an_end() -> None:
    assert S.NEEDS_HUMAN not in TERMINAL
    assert S.READY in TRANSITIONS[S.NEEDS_HUMAN]


def test_success_is_reachable_only_through_verification() -> None:
    sources = {state for state, targets in TRANSITIONS.items() if S.SUCCEEDED in targets}
    assert sources == {S.VERIFYING}


def test_every_non_terminal_state_can_reach_a_terminal_state() -> None:
    for start in set(LifecycleState) - TERMINAL:
        seen, frontier = {start}, [start]
        while frontier:
            for nxt in TRANSITIONS[frontier.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append(nxt)
        assert seen & TERMINAL, start


def test_a_disallowed_transition_raises() -> None:
    assert require_transition(S.VERIFYING, S.SUCCEEDED) is S.SUCCEEDED
    with pytest.raises(ControlContractError, match="running -> succeeded"):
        require_transition(S.RUNNING, S.SUCCEEDED)
    with pytest.raises(ControlContractError):
        require_transition(S.SUCCEEDED, S.RUNNING)


# --- failure taxonomy ----------------------------------------------------------------


def test_the_taxonomy_is_f1_to_f12() -> None:
    assert [f.value for f in FailureClass] == [f"F{i}" for i in range(1, 13)]


@pytest.mark.parametrize("failure", list(FailureClass))
def test_every_decision_lands_in_a_state_the_table_allows(failure: FailureClass) -> None:
    decision = decide(failure, (), BUDGET)
    assert decision.next_state in TRANSITIONS[S.RUNNING] | TRANSITIONS[S.VERIFYING]


# --- bounded recovery ------------------------------------------------------------------


def test_local_repair_is_bounded_at_two_and_shared_by_f1_and_f2() -> None:
    first = decide(F.F1_IMPLEMENTATION, (), BUDGET)
    assert (first.action, first.attempt, first.next_state) == (RecoveryAction.LOCAL_REPAIR, 1, S.REPAIR)
    second = decide(F.F2_VERIFICATION, (F.F1_IMPLEMENTATION,), BUDGET)
    assert (second.action, second.attempt) == (RecoveryAction.LOCAL_REPAIR, 2)
    third = decide(F.F1_IMPLEMENTATION, (F.F1_IMPLEMENTATION, F.F2_VERIFICATION), BUDGET)
    assert third.action is RecoveryAction.ESCALATE
    assert third.next_state is S.NEEDS_HUMAN
    assert "F10" in third.reason


def test_infrastructure_tool_and_flaky_share_one_retry_pool() -> None:
    prior = (F.F4_INFRASTRUCTURE, F.F12_NON_DETERMINISTIC)
    assert decide(F.F5_TOOL, prior[:1], BUDGET).action is RecoveryAction.RETRY
    assert decide(F.F5_TOOL, prior, BUDGET).action is RecoveryAction.ESCALATE


def test_repair_and_retry_pools_are_independent() -> None:
    prior = (F.F4_INFRASTRUCTURE, F.F4_INFRASTRUCTURE)
    assert decide(F.F1_IMPLEMENTATION, prior, BUDGET).action is RecoveryAction.LOCAL_REPAIR


def test_context_expands_once() -> None:
    assert decide(F.F8_CONTEXT_INSUFFICIENCY, (), BUDGET).action is RecoveryAction.EXPAND_CONTEXT
    again = decide(F.F8_CONTEXT_INSUFFICIENCY, (F.F8_CONTEXT_INSUFFICIENCY,), BUDGET)
    assert again.action is RecoveryAction.ESCALATE


@pytest.mark.parametrize(
    "failure",
    [F.F6_INVALID_ASSUMPTION, F.F7_MISSING_REQUIREMENT, F.F9_TRUST_BOUNDARY, F.F10_BUDGET_EXCEEDED, F.F11_HUMAN_DECISION],
)
def test_classes_the_contract_forbids_retrying_escalate_on_first_sight(failure: FailureClass) -> None:
    decision = decide(failure, (), BUDGET)
    assert decision.action is RecoveryAction.ESCALATE
    assert decision.next_state is S.NEEDS_HUMAN
    assert decision.attempt == 0


def test_a_trust_failure_escalates_whatever_else_has_happened() -> None:
    assert budget_pool(F.F9_TRUST_BOUNDARY) is None
    for prior in ((), (F.F1_IMPLEMENTATION,), (F.F4_INFRASTRUCTURE,) * 5):
        assert decide(F.F9_TRUST_BOUNDARY, prior, BUDGET).action is RecoveryAction.ESCALATE


def test_a_dependency_gap_blocks_rather_than_retries() -> None:
    decision = decide(F.F3_DEPENDENCY, (F.F3_DEPENDENCY,) * 10, BUDGET)
    assert (decision.action, decision.next_state) == (RecoveryAction.WAIT_FOR_DEPENDENCY, S.BLOCKED)


def test_no_failure_history_ever_buys_more_attempts_than_its_pool() -> None:
    """Exhaustively: replaying any sequence of up to 5 failures, the attempts each
    pool authorises never exceed that pool's bound. Five is past every bound (the
    largest is 2) by more than a full pool, so a leak in any pool shows up here."""
    budgeted = [f for f in FailureClass if budget_pool(f) is not None]
    for length in range(1, 6):
        for sequence in itertools.product(budgeted, repeat=length):
            granted: dict[str, int] = {}
            for i, failure in enumerate(sequence):
                decision = decide(failure, sequence[:i], BUDGET)
                if decision.action is not RecoveryAction.ESCALATE:
                    pool = budget_pool(failure)
                    assert pool is not None
                    granted[pool] = granted.get(pool, 0) + 1
            for pool, count in granted.items():
                assert count <= getattr(BUDGET, pool), (sequence, pool)
