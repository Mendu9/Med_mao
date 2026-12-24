"""Phase-3 entry E3 (FA-4-V10): the ratified FA-4 promotion fence holds at runtime.

`ModelRegistry.default()` used to accept any `MAO_MODEL_<ROLE>` id, so one environment variable could bind a fenced
model (for example the W8 benchmark candidate gpt-oss-20b) to SAFETY_JUDGE. A fenced model may be bound only to the
roles it already held as a legacy incumbent; anything else fails closed at construction."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from mao.providers.registry import ModelRegistry, ModelRole

# `mao.providers` re-exports a function named `registry`, which shadows the module on attribute import
R = importlib.import_module("mao.providers.registry")

FENCE = Path(__file__).resolve().parents[2] / "reports" / "groupd" / "phase2" / "FA4_PROMOTION_FENCE.json"


def _clear_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for role in ModelRole:
        monkeypatch.delenv(role.env_var, raising=False)


@pytest.mark.parametrize(("role", "model"), [
    (ModelRole.SAFETY_JUDGE, "openai/gpt-oss-20b"),
    (ModelRole.SAFETY_JUDGE, "openai/gpt-oss-120b"),
    (ModelRole.SAFETY_JUDGE, "qwen/qwen3.8-27b"),
    (ModelRole.ROUTER_FAST, "openai/gpt-oss-20b"),
    (ModelRole.ROUTER_FAST, "openai/gpt-oss-120b"),
    (ModelRole.CLINICAL_SYNTHESIS, "qwen/qwen3.8-27b"),
    (ModelRole.EXTRACTION_FAST, "openai/gpt-oss-120b"),
])
def test_an_override_that_binds_a_fenced_model_to_a_new_role_is_refused(
        monkeypatch: pytest.MonkeyPatch, role: ModelRole, model: str) -> None:
    _clear_overrides(monkeypatch)
    monkeypatch.setenv(role.env_var, model)
    with pytest.raises(R.FencedBindingError, match="FA-4"):
        ModelRegistry.default()


def test_whitespace_or_case_does_not_slip_a_fenced_id_past_the_fence(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_overrides(monkeypatch)
    monkeypatch.setenv(ModelRole.SAFETY_JUDGE.env_var, "  OpenAI/GPT-OSS-20B ")
    with pytest.raises(R.FencedBindingError):
        ModelRegistry.default()


def test_the_legacy_bindings_are_unchanged_and_still_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_overrides(monkeypatch)
    registry = ModelRegistry.default()
    legacy = json.loads(FENCE.read_text(encoding="utf-8"))["legacy_bindings_unchanged"]
    assert {role.name: registry.binding_for(role) for role in ModelRole} == legacy


def test_an_override_restating_the_legacy_binding_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_overrides(monkeypatch)
    monkeypatch.setenv(ModelRole.CLINICAL_SYNTHESIS.env_var, "openai/gpt-oss-120b")
    assert ModelRegistry.default().binding_for(ModelRole.CLINICAL_SYNTHESIS) == "openai/gpt-oss-120b"


def test_a_non_fenced_override_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_overrides(monkeypatch)
    monkeypatch.setenv(ModelRole.GENERAL_SYNTHESIS.env_var, "example/unfenced-model")
    assert ModelRegistry.default().binding_for(ModelRole.GENERAL_SYNTHESIS) == "example/unfenced-model"


def test_the_runtime_fence_is_the_ratified_fence_record() -> None:
    record = json.loads(FENCE.read_text(encoding="utf-8"))
    fenced = {f["model"] for f in record["fenced"] if "model" in f}
    allowed = {m: {r for r, b in record["legacy_bindings_unchanged"].items() if b == m} for m in fenced}
    assert {m: {r.name for r in roles} for m, roles in R.FENCED_MODELS.items()} == allowed


# --- P3E-R-4: the fence holds on the RESOLVED binding (retired-id fallbacks) ----------------------------------


@pytest.mark.parametrize(("role", "retired"), [
    (ModelRole.SAFETY_JUDGE, "llama-3.1-8b-instant"),
    (ModelRole.SAFETY_JUDGE, "mixtral-8x7b-32768"),
    (ModelRole.SAFETY_JUDGE, "llama-3.3-70b-versatile"),
    (ModelRole.CLINICAL_SYNTHESIS, "llama-3.2-11b-vision-preview"),
])
def test_a_retired_override_cannot_fall_back_into_a_fenced_binding(
        monkeypatch: pytest.MonkeyPatch, role: ModelRole, retired: str) -> None:
    _clear_overrides(monkeypatch)
    monkeypatch.setenv(role.env_var, retired)
    with pytest.raises(R.FencedBindingError):
        ModelRegistry.default()
