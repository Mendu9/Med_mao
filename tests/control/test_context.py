"""Context profiles are declarative, deterministic, layered and bounded."""
from __future__ import annotations

from pathlib import Path

import pytest

from mao.control.context import (
    PROFILES,
    SOURCES,
    ContextLayer,
    ContextProfile,
    ContextSource,
    missing_tracked_sources,
    resolve,
)
from mao.control.errors import ControlContractError
from mao.control.task import RecoveryBudget

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_every_tracked_source_exists_in_this_checkout() -> None:
    assert missing_tracked_sources(REPO_ROOT) == ()


def test_the_missing_check_fires_on_a_path_that_is_not_there() -> None:
    ghost = ContextSource("ghost", ContextLayer.TARGETED_SUPPORT, "mao/control/ghost.py")
    assert missing_tracked_sources(REPO_ROOT, [ghost]) == ("mao/control/ghost.py",)


def test_local_only_is_exactly_the_control_documents() -> None:
    for source in SOURCES.values():
        assert source.local_only == source.path.startswith("docs/ai-control/"), source
    with pytest.raises(ControlContractError, match="local_only"):
        ContextSource("x", ContextLayer.CORE_CONTRACT, "docs/ai-control/00_RULES.md", local_only=False)
    with pytest.raises(ControlContractError, match="repo-relative"):
        ContextSource("x", ContextLayer.CORE_CONTRACT, "../outside.md")


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_every_shipped_profile_resolves_in_layer_order(name: str) -> None:
    pack = resolve(PROFILES[name])
    orders = [s.layer.order for s in pack.sources]
    assert orders == sorted(orders)
    assert pack.sources[0].layer is ContextLayer.CORE_CONTRACT
    assert set(pack.source_ids) == set(PROFILES[name].load)


def test_resolution_is_deterministic() -> None:
    profile = PROFILES["w3_5_control"]
    assert resolve(profile) == resolve(profile)
    assert resolve(profile).expand(["run_record"]) == resolve(profile).expand(["run_record"])


def test_the_gate_reviewer_does_not_inherit_the_implementers_references() -> None:
    review = PROFILES["w3_5_gate_review"]
    assert {"mao_engineering_ref", "agent_core_ref"} <= set(review.exclude)


def test_one_lazy_expansion_is_allowed_and_a_second_is_refused() -> None:
    pack = resolve(PROFILES["w3_5_control"])
    once = pack.expand(["run_record", "stage_observer"])
    assert once.expanded == ("run_record", "stage_observer")
    assert once.expansions_used == 1
    with pytest.raises(ControlContractError, match="budget spent"):
        once.expand(["trust_classes"])


def test_the_contract_budget_can_only_tighten_a_profile() -> None:
    profile = PROFILES["w3_5_control"]
    assert resolve(profile, RecoveryBudget(lazy_context_expansion_max=0)).expansion_limit == 0
    generous = ContextProfile(
        task_class="generous", load=profile.load, lazy=profile.lazy, max_lazy_expansions=5
    )
    assert resolve(generous, RecoveryBudget()).expansion_limit == 1
    assert resolve(generous).expansion_limit == 1  # capped even when no budget is passed


def test_expansion_refuses_excluded_and_undeclared_sources() -> None:
    pack = resolve(PROFILES["w3_5_control"])
    with pytest.raises(ControlContractError, match="excluded"):
        pack.expand(["graph_ref"])
    with pytest.raises(ControlContractError, match="not a lazy source"):
        pack.expand(["rules"])
    with pytest.raises(ControlContractError, match="at least one"):
        pack.expand([])


def test_a_profile_must_start_from_core_and_task_contracts() -> None:
    with pytest.raises(ControlContractError, match="core_contract"):
        ContextProfile(task_class="x", load=("w3_5_contract",))
    with pytest.raises(ControlContractError, match="task_contract"):
        ContextProfile(task_class="x", load=("rules",))


def test_a_source_cannot_be_both_loaded_and_excluded() -> None:
    with pytest.raises(ControlContractError, match="both load and exclude"):
        ContextProfile(task_class="x", load=("rules", "w3_5_contract"), exclude=("rules",))


def test_an_unknown_source_is_refused() -> None:
    with pytest.raises(ControlContractError, match="unknown source"):
        ContextProfile(task_class="x", load=("rules", "w3_5_contract", "all_history"))
