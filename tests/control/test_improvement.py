"""Improvement observes, clusters and proposes. It cannot promote or apply."""
from __future__ import annotations

import pytest

from mao.control.errors import ControlContractError
from mao.control.improvement import PROPOSED, ChangeProposal, FailureObservation, cluster, propose
from mao.control.lifecycle import FailureClass

F = FailureClass


def _obs(task: str, signature: str = "tests/api/test_chat.py::test_x", failure: FailureClass = F.F12_NON_DETERMINISTIC) -> FailureObservation:
    return FailureObservation(task, "tests/api", failure, signature, f"logs/{task}.log")


def test_repeated_patterns_become_one_proposal_each() -> None:
    observations = [_obs("M1"), _obs("M9"), _obs("M9", "other::test"), _obs("M4", failure=F.F4_INFRASTRUCTURE)]
    proposals = propose(observations, required_evaluations=("full applicable regression",))
    assert len(proposals) == 1
    (proposal,) = proposals
    assert proposal.status == PROPOSED
    assert [o.task_id for o in proposal.observations] == ["M1", "M9"]
    assert proposal.target_component == "tests/api"


def test_proposal_ids_are_deterministic() -> None:
    observations = [_obs("M1"), _obs("M9")]
    first = propose(observations, required_evaluations=("r",))
    assert first == propose(list(observations), required_evaluations=("r",))
    assert first[0].proposal_id.startswith("cp_")


def test_a_single_occurrence_is_not_a_pattern() -> None:
    assert propose([_obs("M1")], required_evaluations=("r",)) == ()
    with pytest.raises(ControlContractError, match="incident"):
        propose([_obs("M1")], required_evaluations=("r",), min_repeats=1)


def test_a_proposal_cannot_be_born_promoted() -> None:
    with pytest.raises(ControlContractError, match="only proposes"):
        ChangeProposal("cp_x", "c", "h", (_obs("M1"),), ("r",), status="promoted")


def test_a_proposal_needs_evidence_and_named_evaluations() -> None:
    with pytest.raises(ControlContractError, match="no observed failure"):
        ChangeProposal("cp_x", "c", "h", (), ("r",))
    with pytest.raises(ControlContractError, match="evaluations"):
        ChangeProposal("cp_x", "c", "h", (_obs("M1"),), ())


def test_an_observation_signature_is_a_key_not_a_captured_message() -> None:
    with pytest.raises(ControlContractError, match="single-line key"):
        _obs("M1", signature="Traceback (most recent call last):\n  patient John Smith ...")
    with pytest.raises(ControlContractError, match="single-line key"):
        _obs("M1", signature="x" * 201)


def test_clusters_preserve_first_seen_order() -> None:
    groups = cluster([_obs("A", "s2"), _obs("B", "s1"), _obs("C", "s2")])
    assert [key[2] for key in groups] == ["s2", "s1"]
    assert [o.task_id for o in groups[("tests/api", "F12", "s2")]] == ["A", "C"]
