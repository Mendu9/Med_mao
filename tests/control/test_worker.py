"""Workers are chosen by capability and trust class; provider identity decides nothing."""
from __future__ import annotations

import dataclasses

import pytest

from mao.control.errors import ControlContractError
from mao.control.lifecycle import FailureClass
from mao.control.worker import (
    Capability,
    ProviderMetadata,
    ResultStatus,
    WorkerResult,
    WorkerSpec,
    WorkRequirement,
    assign,
    eligible,
)
from mao.trust.classes import NEVER_EXTERNAL, TrustClass

C = Capability
T = TrustClass


def _workers(provider_a: str = "anthropic", provider_b: str = "groq") -> tuple[WorkerSpec, ...]:
    return (
        WorkerSpec(
            "implementer",
            frozenset({C.REPO_READ, C.REPO_WRITE, C.SHELL, C.TEST_RUN}),
            frozenset({T.PUBLIC_EVIDENCE}),
            external=True,
            provider=ProviderMetadata(provider_a, "model-a", "general_synthesis"),
        ),
        WorkerSpec(
            "reviewer",
            frozenset({C.REPO_READ, C.REVIEW}),
            frozenset({T.PUBLIC_EVIDENCE}),
            external=True,
            provider=ProviderMetadata(provider_b, "model-b", "safety_judge"),
        ),
        WorkerSpec(
            "local-verifier",
            frozenset({C.VERIFICATION, C.REPO_READ}),
            frozenset({T.PROTECTED_CASE_CONTEXT, T.PUBLIC_EVIDENCE}),
            external=False,
        ),
    )


REQUIREMENTS = (
    WorkRequirement("M2", frozenset({C.REPO_WRITE, C.TEST_RUN})),
    WorkRequirement("L3", frozenset({C.REVIEW}), independent_of=frozenset({"implementer"})),
    WorkRequirement("verify", frozenset({C.VERIFICATION}), frozenset({T.PROTECTED_CASE_CONTEXT})),
    WorkRequirement("read", frozenset({C.REPO_READ})),
)


def test_assignment_is_by_capability() -> None:
    workers = _workers()
    assert [assign(r, workers).worker_id for r in REQUIREMENTS] == [
        "implementer",
        "reviewer",
        "local-verifier",
        "local-verifier",  # least-capable eligible worker, then id
    ]


def test_swapping_every_provider_changes_no_assignment() -> None:
    before = [assign(r, _workers()).worker_id for r in REQUIREMENTS]
    after = [assign(r, _workers("groq", "anthropic")).worker_id for r in REQUIREMENTS]
    blank = tuple(dataclasses.replace(w, provider=ProviderMetadata()) for w in _workers())
    assert before == after == [assign(r, blank).worker_id for r in REQUIREMENTS]


def test_assignment_does_not_depend_on_worker_order() -> None:
    workers = _workers()
    for requirement in REQUIREMENTS:
        assert assign(requirement, workers) == assign(requirement, tuple(reversed(workers)))


def test_a_review_is_never_assigned_to_the_worker_under_review() -> None:
    requirement = WorkRequirement("L3", frozenset({C.REPO_READ}), independent_of=frozenset({"implementer"}))
    assert "implementer" not in {w.worker_id for w in eligible(requirement, _workers())}


def test_protected_input_never_goes_to_an_external_worker() -> None:
    requirement = WorkRequirement("x", frozenset({C.REPO_READ}), frozenset({T.PROTECTED_CASE_CONTEXT}))
    assert all(not w.external for w in eligible(requirement, _workers()))


@pytest.mark.parametrize("forbidden", sorted(NEVER_EXTERNAL, key=lambda c: c.value))
def test_an_external_worker_cannot_declare_a_never_external_class(forbidden: TrustClass) -> None:
    with pytest.raises(ControlContractError, match="no external destination"):
        WorkerSpec("leaky", frozenset({C.SUMMARIZATION}), frozenset({forbidden}), external=True)
    # The same declaration is fine for a local worker: the policy is about egress.
    WorkerSpec("local", frozenset({C.SUMMARIZATION}), frozenset({forbidden}), external=False)


def test_no_eligible_worker_raises() -> None:
    with pytest.raises(ControlContractError, match="no worker offers"):
        assign(WorkRequirement("x", frozenset({C.VISION})), _workers())


def test_a_worker_result_cannot_claim_the_task_is_done() -> None:
    fields = {f.name for f in dataclasses.fields(WorkerResult)}
    assert not fields & {"done", "succeeded", "success", "passed", "verified"}


def test_a_failed_result_must_be_classified_and_a_completed_one_must_not_be() -> None:
    with pytest.raises(ControlContractError, match="classified"):
        WorkerResult("M2", "implementer", ResultStatus.FAILED)
    with pytest.raises(ControlContractError, match="no failure class"):
        WorkerResult("M2", "implementer", ResultStatus.COMPLETED, failure_class=FailureClass.F1_IMPLEMENTATION)
    WorkerResult("M2", "implementer", ResultStatus.FAILED, failure_class=FailureClass.F12_NON_DETERMINISTIC)


def test_a_worker_returns_evidence_only_as_refs() -> None:
    with pytest.raises(ControlContractError, match="EvidenceRef"):
        WorkerResult("M2", "implementer", ResultStatus.COMPLETED, evidence_refs=("PMC123 says so",))  # type: ignore[arg-type]
