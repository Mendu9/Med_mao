"""P07 Task 4: the local adapter moves no default binding, and the registry change is still IDM-1 additive."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from mao.providers.registry import _DEFAULT_BINDINGS, ModelRegistry, ModelRole
from scripts.groupd_join import BASELINE, _blob, idm1_additive

# `mao.providers` re-exports a function named `registry`, which shadows the module on attribute import
R = importlib.import_module("mao.providers.registry")

_REPO = Path(__file__).resolve().parents[2]
_REL = "mao/providers/registry.py"
_LEGACY = json.loads((_REPO / "reports" / "groupd" / "phase2" / "FA4_PROMOTION_FENCE.json")
                     .read_text(encoding="utf-8"))["legacy_bindings_unchanged"]


def test_default_bindings_are_exactly_the_fa4_legacy_bindings() -> None:
    assert {role.name: model for role, model in _DEFAULT_BINDINGS.items()} == _LEGACY


def test_with_no_local_configuration_every_role_resolves_to_its_hosted_default(
        monkeypatch: pytest.MonkeyPatch) -> None:
    for role in ModelRole:
        monkeypatch.delenv(R.local_role_env(role), raising=False)
        monkeypatch.delenv(role.env_var, raising=False)
    registry = ModelRegistry.default()
    assert {role.name: registry.model_id_for(role) for role in ModelRole} == _LEGACY
    assert set(registry.records) == {r.model_id for r in R.production_records()}
    assert {record.provider for record in registry.records.values()} == {"groq"}


def test_the_registry_diff_is_still_idm1_additive() -> None:
    base = _blob(BASELINE, _REL)
    assert base is not None
    result = idm1_additive(base.decode("utf-8"), (_REPO / _REL).read_text(encoding="utf-8"))
    assert result["default_bindings_identical"]
    assert [p for p in result["problems"] if p != "changed top-level definitions: ['ModelRegistry']"] == []
