"""MAO-P2-FA FA-4 promotion fence: a fenced model may not be newly bound and a W8 benchmark candidate may not enter the
production catalogue, without a separate prospective validation contract (which would update the fence record)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

REG = importlib.import_module("mao.providers.registry")  # the package also exports a function named `registry`

FENCE = Path(__file__).resolve().parents[2] / "reports" / "groupd" / "phase2" / "FA4_PROMOTION_FENCE.json"


def _fence() -> dict:
    return json.loads(FENCE.read_text(encoding="utf-8"))


def test_production_bindings_are_exactly_the_legacy_incumbents() -> None:
    bindings = {role.name: model for role, model in REG._DEFAULT_BINDINGS.items()}
    assert bindings == _fence()["legacy_bindings_unchanged"]


def test_no_fenced_model_is_bound_outside_its_legacy_roles() -> None:
    fence = _fence()
    legacy = fence["legacy_bindings_unchanged"]
    fenced = {f["model"] for f in fence["fenced"] if "model" in f}
    for role, model in REG._DEFAULT_BINDINGS.items():
        if model in fenced:
            assert legacy.get(role.name) == model, f"{model} newly bound to {role.name}"


def test_no_w8_benchmark_candidate_is_in_the_production_catalogue() -> None:
    production = {r.model_id for r in REG.production_records()}
    candidates = {r.model_id for r in REG.BENCHMARK_CANDIDATES}
    assert not production & candidates
    assert not set(REG._DEFAULT_BINDINGS.values()) & candidates
