"""W70: Wave-7 context profiles are declared in mao.control shapes and resolve within budget."""
from __future__ import annotations

import pytest

from mao.control.context import PROFILES, ContextLayer, resolve
from mao.control.task import RecoveryBudget

W7_PROFILES = ("w7_foundation", "w7_evaluation", "w7_promotion", "w7_join", "w7_gate_review")


@pytest.mark.parametrize("name", W7_PROFILES)
def test_w7_profile_resolves_from_the_w7_contract_within_budget(name: str) -> None:
    pack = resolve(PROFILES[name], RecoveryBudget())
    assert pack.sources[0].layer is ContextLayer.CORE_CONTRACT
    assert {"w7_contract", "w7_resolution"} <= set(pack.source_ids)
    assert pack.expansion_limit <= RecoveryBudget().lazy_context_expansion_max


def test_the_evaluation_does_not_load_the_promotion_surface() -> None:
    """The package evaluation reads rules fixed in the contract, not the code that will promote."""
    evaluation = PROFILES["w7_evaluation"]
    assert "retrieval_package" not in evaluation.load + evaluation.lazy


def test_the_gate_reviewer_does_not_inherit_the_implementers_references() -> None:
    review = PROFILES["w7_gate_review"]
    assert "mao_engineering_ref" in review.exclude and "engineering_bridge" in review.exclude
