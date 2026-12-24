"""W50: Wave-5 context profiles are declared in mao.control shapes and resolve within budget."""
from __future__ import annotations

import pytest

from mao.control.context import PROFILES, ContextLayer, resolve
from mao.control.task import RecoveryBudget

W5_PROFILES = ("w5_foundation", "w5_embeddings", "w5_vector_topology", "w5_join", "w5_gate_review")


@pytest.mark.parametrize("name", W5_PROFILES)
def test_w5_profile_resolves_from_the_w5_contract_within_budget(name: str) -> None:
    pack = resolve(PROFILES[name], RecoveryBudget())
    assert pack.sources[0].layer is ContextLayer.CORE_CONTRACT
    assert {"w5_contract", "w5_resolution"} <= set(pack.source_ids)
    assert pack.expansion_limit <= RecoveryBudget().lazy_context_expansion_max


def test_the_workers_do_not_load_each_others_surface() -> None:
    """B1 is the model's worker, B2 the store's; R-22 keeps them apart."""
    assert "vector_store" in PROFILES["w5_embeddings"].exclude
    assert "embedder" in PROFILES["w5_vector_topology"].exclude
    assert "dense_index" in PROFILES["w5_embeddings"].load
    assert "dense_index" in PROFILES["w5_vector_topology"].load


def test_the_gate_reviewer_does_not_inherit_the_implementers_references() -> None:
    review = PROFILES["w5_gate_review"]
    assert "mao_engineering_ref" in review.exclude and "engineering_bridge" in review.exclude
