"""W7-S1: successor context profiles are declared in mao.control shapes and resolve within budget."""
from __future__ import annotations

import pytest

from mao.control.context import PROFILES, ContextLayer, resolve
from mao.control.task import RecoveryBudget

S1_PROFILES = ("w7s1_foundation", "w7s1_evaluation", "w7s1_graph", "w7s1_gate_review")


@pytest.mark.parametrize("name", S1_PROFILES)
def test_s1_profile_resolves_from_the_successor_contract_within_budget(name: str) -> None:
    pack = resolve(PROFILES[name], RecoveryBudget())
    assert pack.sources[0].layer is ContextLayer.CORE_CONTRACT
    assert {"w7s1_contract", "w7s1_resolution"} <= set(pack.source_ids)
    assert pack.expansion_limit <= RecoveryBudget().lazy_context_expansion_max


def test_the_graph_builder_does_not_load_the_retrieval_leg_it_will_be_judged_against() -> None:
    assert "hybrid_leg" in PROFILES["w7s1_graph"].exclude
