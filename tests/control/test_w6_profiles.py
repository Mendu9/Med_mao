"""W60: Wave-6 context profiles are declared in mao.control shapes and resolve within budget."""
from __future__ import annotations

import pytest

from mao.control.context import PROFILES, ContextLayer, resolve
from mao.control.task import RecoveryBudget

W6_PROFILES = ("w6_foundation", "w6_fusion", "w6_reranking", "w6_join", "w6_gate_review")


@pytest.mark.parametrize("name", W6_PROFILES)
def test_w6_profile_resolves_from_the_w6_contract_within_budget(name: str) -> None:
    pack = resolve(PROFILES[name], RecoveryBudget())
    assert pack.sources[0].layer is ContextLayer.CORE_CONTRACT
    assert {"w6_contract", "w6_resolution"} <= set(pack.source_ids)
    assert pack.expansion_limit <= RecoveryBudget().lazy_context_expansion_max


def test_fusion_does_not_load_the_reranker_surface() -> None:
    """S4: fusion is tuned without the reranker in view; the reranker reads fusion only."""
    assert {"reranker", "reranker_registry"} <= set(PROFILES["w6_fusion"].exclude)
    assert "fusion_leg" in PROFILES["w6_reranking"].load


def test_the_gate_reviewer_does_not_inherit_the_implementers_references() -> None:
    review = PROFILES["w6_gate_review"]
    assert "mao_engineering_ref" in review.exclude and "engineering_bridge" in review.exclude
