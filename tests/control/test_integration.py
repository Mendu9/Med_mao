"""The control layer end to end: one task from contract to summary to proposal.

Walks a W3.5 task through every domain boundary in order — Task contract,
capability assignment, lifecycle, classified failure and bounded recovery,
verifier-owned done-ness, the execution summary on a §5.4-shaped notes tuple,
and an improvement proposal from the observed failures — using only the public
surface of :mod:`mao.control`.
"""
from __future__ import annotations

import mao.control as control
from mao.control.lifecycle import RecoveryAction, require_transition
from mao.control.task import task_graph_from_contract
from mao.trust.classes import TrustClass
from tests.control.test_task import W3_5_SHAPE

S = control.LifecycleState
F = control.FailureClass
L = control.VerificationLevel


def test_a_task_travels_every_boundary() -> None:
    graph = task_graph_from_contract(W3_5_SHAPE)
    completed = [f"M{i}" for i in range(7)]
    (task_id,) = graph.ready(completed)
    task = graph.get(task_id)
    assert task_id == "M7"

    pack = control.resolve(control.PROFILES["w3_5_control"], task.budget)
    pack = pack.expand(["run_record", "stage_observer"])
    assert "run_record" in pack.source_ids

    workers = (
        control.WorkerSpec(
            "implementer",
            frozenset({control.Capability.REPO_WRITE, control.Capability.TEST_RUN, control.Capability.REPO_READ}),
            frozenset({TrustClass.PUBLIC_EVIDENCE}),
            external=True,
        ),
    )
    worker = control.assign(control.WorkRequirement(task_id, frozenset({control.Capability.REPO_WRITE})), workers)

    state = S.PENDING
    for nxt in (S.READY, S.CLAIMED, S.RUNNING, S.VERIFYING):
        state = require_transition(state, nxt)

    failures: list[control.FailureClass] = []
    verification: list[control.VerificationResult] = [
        control.VerificationResult(task.success_criteria[0].criterion_id, L.L1, False, control.VerifierKind.DETERMINISTIC, "pytest", "logs/L1.log")
    ]
    first = control.decide(F.F2_VERIFICATION, failures, task.budget)
    failures.append(F.F2_VERIFICATION)
    assert first.action is RecoveryAction.LOCAL_REPAIR
    state = require_transition(state, first.next_state)
    state = require_transition(state, S.VERIFYING)
    verification.append(
        control.VerificationResult(task.success_criteria[0].criterion_id, L.L1, True, control.VerifierKind.DETERMINISTIC, "pytest", "logs/L1.rerun.log")
    )

    verdict = control.definition_of_done(task, verification, executor_id=worker.worker_id)
    assert verdict.done
    state = require_transition(state, S.SUCCEEDED)

    summary = control.ExecutionSummary(
        task_id=task_id,
        contract_ref=f"{graph.graph_id}@{graph.version}",
        terminal_state=state,
        failures=tuple(failures),
        verification=tuple(verification),
        git_sha="0" * 40,
        task=task,
        executor_id=worker.worker_id,
    )
    assert summary.verdict == verdict
    notes = ("existing note", summary.as_note())
    assert notes[1].endswith(
        ":fail:deterministic:pytest,no_second_ledger@L1:pass:deterministic:pytest executor=implementer"
    )

    proposals = control.propose(
        [
            control.FailureObservation(task_id, "mao/control", F.F2_VERIFICATION, "tests/control::x", "logs/L1.log"),
            control.FailureObservation("M8", "mao/control", F.F2_VERIFICATION, "tests/control::x", "logs/L1b.log"),
        ],
        required_evaluations=("full applicable Wave-3 regression",),
    )
    assert len(proposals) == 1
    assert proposals[0].status == "proposed"


def test_the_public_surface_exposes_a_valid_domain_mapping() -> None:
    control.validate_domain_planes(control.DOMAIN_PLANES)
    assert set(control.GraphDomain) == set(control.DOMAIN_PLANES)
