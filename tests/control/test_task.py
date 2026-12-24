"""Task contracts own success: frozen criteria, an acyclic graph, verifier-owned done-ness."""
from __future__ import annotations

import copy
import dataclasses

import pytest

from mao.control.errors import ControlContractError
from mao.control.task import (
    RecoveryBudget,
    SuccessCriterion,
    TaskContract,
    TaskGraph,
    VerificationLevel,
    VerificationResult,
    VerifierKind,
    check_resolution,
    definition_of_done,
    task_graph_from_contract,
)

#: The W3.5 contract's task DAG and budgets, in the contract's own shape.
W3_5_SHAPE = {
    "contract": {"id": "MAO-P2-W3.5", "version": "1.0.0"},
    "tasks": {
        "M0": {"depends_on": [], "purpose": "challenge", "success": ["authority_confirmed"]},
        "M1": {"depends_on": ["M0"], "purpose": "seal", "success": ["baseline_identified"]},
        "M2": {"depends_on": ["M1"], "purpose": "kernel", "success": ["typed_boundaries"]},
        "M3": {"depends_on": ["M2"], "purpose": "context", "success": ["progressive_disclosure"]},
        "M4": {"depends_on": ["M2"], "purpose": "lifecycle", "success": ["bounded_loops"]},
        "M5": {"depends_on": ["M2"], "purpose": "workers", "success": ["capability_based_assignment"]},
        "M6": {"depends_on": ["M2"], "purpose": "evidence", "success": ["C1_C6_preserved"]},
        "M7": {"depends_on": ["M2", "M4", "M5"], "purpose": "trace", "success": ["no_second_ledger"]},
        "M8": {"depends_on": ["M7"], "purpose": "improvement", "success": ["proposal_only"]},
        "M9": {
            "depends_on": ["M3", "M4", "M5", "M6", "M7", "M8"],
            "purpose": "integration",
            "success": ["Wave3_behavior_preserved", "trust_behavior_preserved", "no_later_wave_scope"],
        },
    },
    "budgets": {
        "ordinary_local_repair_max": 2,
        "infrastructure_tool_flaky_retry_max": 2,
        "lazy_context_expansion_max": 1,
        "invalid_assumption_blind_retry": 0,
        "material_replan_under_same_contract": 0,
        "trust_privacy_security_auto_repair": False,
    },
    "escalation": ["material_authority_conflict"],
}


def _resolution() -> dict:
    return {
        "resolution": {
            "contract": {"id": "MAO-P2-W3.5", "version": "1.0.0"},
            "runtime_state_store": False,
            "contains_task_status_or_events": False,
        },
        "authority_resolution": {"material_conflicts": []},
        "tasks": {
            tid: {"blocked_by": list(raw["depends_on"])} for tid, raw in W3_5_SHAPE["tasks"].items()
        },
        "scope_check": {
            "all_resolved_work_within_contract": True,
            "later_wave_features_introduced": False,
            "success_criteria_changed": False,
            "graph_topology_changed_materially": False,
            "successor_contract_required": False,
        },
    }


def _task(**overrides: object) -> TaskContract:
    fields = {
        "task_id": "T",
        "purpose": "p",
        "success_criteria": (
            SuccessCriterion("unit", "unit tests pass", VerificationLevel.L0),
            SuccessCriterion("gate", "full gate passes", VerificationLevel.L4),
        ),
    }
    fields.update(overrides)
    return TaskContract(**fields)  # type: ignore[arg-type]


def _result(cid: str, level: VerificationLevel, passed: bool = True, **kw: object) -> VerificationResult:
    fields = {
        "criterion_id": cid,
        "level": level,
        "passed": passed,
        "verifier_kind": VerifierKind.DETERMINISTIC,
        "verifier_id": "pytest",
        "evidence": "logs/x.log",
    }
    fields.update(kw)
    return VerificationResult(**fields)  # type: ignore[arg-type]


# --- the W3.5 graph --------------------------------------------------------------


def test_the_w3_5_contract_is_a_valid_task_graph() -> None:
    graph = task_graph_from_contract(W3_5_SHAPE)
    assert graph.graph_id == "MAO-P2-W3.5"
    assert graph.topological_order() == ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9")


def test_readiness_follows_the_contract_sequence() -> None:
    graph = task_graph_from_contract(W3_5_SHAPE)
    assert graph.ready([]) == ("M0",)
    assert graph.ready(["M0", "M1", "M2"]) == ("M3", "M4", "M5", "M6")
    # M7 waits on M4 and M5 even though M3 and M6 are done.
    assert graph.ready(["M0", "M1", "M2", "M3", "M6"]) == ("M4", "M5")
    assert graph.ready(["M0", "M1", "M2", "M3", "M4", "M5", "M6"]) == ("M7",)
    assert graph.ready([f"M{i}" for i in range(10)]) == ()


def test_every_task_carries_the_contract_budget_and_escalation() -> None:
    graph = task_graph_from_contract(W3_5_SHAPE)
    assert {t.budget for t in graph.tasks} == {RecoveryBudget()}
    assert all(t.escalation == ("material_authority_conflict",) for t in graph.tasks)


def test_a_cycle_is_refused() -> None:
    shape = copy.deepcopy(W3_5_SHAPE)
    shape["tasks"]["M0"]["depends_on"] = ["M9"]
    with pytest.raises(ControlContractError, match="cycle"):
        task_graph_from_contract(shape)


def test_an_unknown_dependency_is_refused() -> None:
    shape = copy.deepcopy(W3_5_SHAPE)
    shape["tasks"]["M8"]["depends_on"] = ["M7", "M10"]
    with pytest.raises(ControlContractError, match="M10"):
        task_graph_from_contract(shape)


def test_readiness_refuses_an_unknown_completed_id() -> None:
    with pytest.raises(ControlContractError, match="unknown"):
        task_graph_from_contract(W3_5_SHAPE).ready(["M0", "W4"])


def test_graph_refuses_duplicate_task_ids() -> None:
    with pytest.raises(ControlContractError, match="repeats a task id"):
        TaskGraph("g", "1", (_task(), _task()))


# --- task contracts ----------------------------------------------------------------


def test_a_task_without_success_criteria_is_refused() -> None:
    with pytest.raises(ControlContractError, match="no success criteria"):
        _task(success_criteria=())


def test_a_task_cannot_depend_on_itself() -> None:
    with pytest.raises(ControlContractError, match="itself"):
        _task(depends_on=("T",))


def test_success_criteria_cannot_be_edited_after_construction() -> None:
    task = _task()
    with pytest.raises(dataclasses.FrozenInstanceError):
        task.success_criteria = ()  # type: ignore[misc]


def test_the_budget_refuses_automatic_trust_repair() -> None:
    with pytest.raises(ControlContractError, match="escalates"):
        RecoveryBudget(trust_privacy_security_auto_repair=True)
    with pytest.raises(ControlContractError, match="escalates"):
        RecoveryBudget.from_mapping({"trust_privacy_security_auto_repair": True})


@pytest.mark.parametrize(
    "field, value",
    [
        ("ordinary_local_repair_max", 3),
        ("infrastructure_tool_flaky_retry_max", 3),
        ("lazy_context_expansion_max", 2),
        ("invalid_assumption_blind_retry", 1),
        ("material_replan_under_same_contract", 1),
    ],
)
def test_the_budget_can_tighten_but_never_widen_the_contract(field: str, value: int) -> None:
    """L3-1: contract budgets are ceilings, not defaults."""
    with pytest.raises(ControlContractError, match="exceeds the contract bound"):
        RecoveryBudget(**{field: value})
    with pytest.raises(ControlContractError, match="exceeds the contract bound"):
        RecoveryBudget.from_mapping({field: value})
    RecoveryBudget(**{field: 0})


def test_the_budget_refuses_negative_or_unknown_bounds() -> None:
    with pytest.raises(ControlContractError, match="non-negative"):
        RecoveryBudget(ordinary_local_repair_max=-1)
    with pytest.raises(ControlContractError, match="unknown budget key"):
        RecoveryBudget.from_mapping({"unbounded_retries": 99})


# --- definition of done --------------------------------------------------------------


def test_done_needs_every_criterion_at_its_level() -> None:
    task = _task()
    results = [_result("unit", VerificationLevel.L0), _result("gate", VerificationLevel.L4)]
    verdict = definition_of_done(task, results, executor_id="claude")
    assert verdict.done
    assert verdict.missing == verdict.failed == verdict.unrecognised == ()


def test_a_missing_criterion_is_not_done() -> None:
    verdict = definition_of_done(_task(), [_result("unit", VerificationLevel.L0)], executor_id="claude")
    assert not verdict.done
    assert verdict.missing == ("gate",)


def test_a_result_below_the_criterion_level_does_not_count() -> None:
    results = [_result("unit", VerificationLevel.L0), _result("gate", VerificationLevel.L1)]
    verdict = definition_of_done(_task(), results, executor_id="claude")
    assert not verdict.done
    assert verdict.missing == ("gate",)
    assert verdict.discounted == ("gate",)


def test_an_executor_cannot_add_a_criterion_it_happens_to_pass() -> None:
    results = [
        _result("unit", VerificationLevel.L0),
        _result("gate", VerificationLevel.L4),
        _result("looks_good", VerificationLevel.L4),
    ]
    verdict = definition_of_done(_task(), results, executor_id="claude")
    assert not verdict.done
    assert verdict.unrecognised == ("looks_good",)


def test_the_contract_graph_is_judged_on_every_criterion() -> None:
    """L3-8: a multi-criterion task (as the contract's are) is done only when all are met."""
    m9 = task_graph_from_contract(W3_5_SHAPE).get("M9")
    assert len(m9.success_criteria) == 3
    two = [
        _result("Wave3_behavior_preserved", VerificationLevel.L1),
        _result("trust_behavior_preserved", VerificationLevel.L1),
    ]
    verdict = definition_of_done(m9, two, executor_id="claude")
    assert not verdict.done
    assert verdict.missing == ("no_later_wave_scope",)
    three = [*two, _result("no_later_wave_scope", VerificationLevel.L1)]
    assert definition_of_done(m9, three, executor_id="claude").done


def test_self_approval_under_any_label_is_not_verification() -> None:
    """L3-2: the executor approving itself as HUMAN is discounted exactly like REVIEW."""
    task = _task(success_criteria=(SuccessCriterion("ok", "approved", VerificationLevel.L3),))
    for kind in (VerifierKind.REVIEW, VerifierKind.HUMAN):
        own = _result("ok", VerificationLevel.L3, verifier_kind=kind, verifier_id="claude")
        assert not definition_of_done(task, [own], executor_id="claude").done, kind


def test_self_review_is_not_verification() -> None:
    task = _task(success_criteria=(SuccessCriterion("arch", "review clean", VerificationLevel.L3),))
    own = _result("arch", VerificationLevel.L3, verifier_kind=VerifierKind.REVIEW, verifier_id="claude")
    verdict = definition_of_done(task, [own], executor_id="claude")
    assert not verdict.done
    assert verdict.discounted == ("arch",)
    independent = dataclasses.replace(own, verifier_id="fresh-reviewer")
    assert definition_of_done(task, [independent], executor_id="claude").done


def test_the_latest_result_decides_so_repair_can_succeed() -> None:
    task = _task()
    failing_then_repaired = [
        _result("unit", VerificationLevel.L0, passed=False),
        _result("unit", VerificationLevel.L0, passed=True),
        _result("gate", VerificationLevel.L4),
    ]
    assert definition_of_done(task, failing_then_repaired, executor_id="claude").done
    regressed = [*failing_then_repaired, _result("gate", VerificationLevel.L4, passed=False)]
    verdict = definition_of_done(task, regressed, executor_id="claude")
    assert not verdict.done
    assert verdict.failed == ("gate",)


# --- resolution within contract --------------------------------------------------------


def test_a_faithful_resolution_is_within_the_contract() -> None:
    assert check_resolution(task_graph_from_contract(W3_5_SHAPE), _resolution()) == ()


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda r: r["tasks"].pop("M8"), "dropped ['M8']"),
        (lambda r: r["tasks"].__setitem__("M10", {"blocked_by": ["M9"]}), "added ['M10']"),
        (lambda r: r["tasks"]["M7"].__setitem__("blocked_by", ["M2"]), "M7: blocked_by"),
        (lambda r: r["resolution"]["contract"].__setitem__("version", "1.1.0"), "names contract"),
        (lambda r: r["resolution"].__setitem__("runtime_state_store", True), "runtime_state_store"),
        (lambda r: r["authority_resolution"]["material_conflicts"].append("x"), "successor contract"),
        (lambda r: r["scope_check"].__setitem__("success_criteria_changed", True), "success_criteria"),
        (lambda r: r["scope_check"].__setitem__("later_wave_features_introduced", True), "later_wave"),
    ],
)
def test_a_resolution_that_leaves_the_contract_is_reported(mutate, fragment: str) -> None:
    resolution = _resolution()
    mutate(resolution)
    problems = check_resolution(task_graph_from_contract(W3_5_SHAPE), resolution)
    assert any(fragment in p for p in problems), problems
