"""W8 / M80: IDM-1 is additive metadata; benchmark candidates are pinned and NOT bound."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from mao.benchmarks.static_router import candidates
from mao.benchmarks.static_router.identity import IdentityError, parse_model
from mao.benchmarks.static_router.spec import ARM_MODEL
from mao.providers.registry import (
    _DEFAULT_BINDINGS,
    BENCHMARK_CANDIDATES,
    ModelRecord,
    ModelRegistry,
    ModelRole,
    Modality,
)

_REPO = Path(__file__).resolve().parents[2]

#: The production bindings at e653825. IDM-1 must not change them.
BASELINE_BINDINGS = {
    ModelRole.ROUTER_FAST: "qwen/qwen3.8-27b",
    ModelRole.EXTRACTION_FAST: "qwen/qwen3.8-27b",
    ModelRole.GENERAL_SYNTHESIS: "openai/gpt-oss-120b",
    ModelRole.CLINICAL_SYNTHESIS: "openai/gpt-oss-120b",
    ModelRole.RESEARCH_SYNTHESIS: "openai/gpt-oss-120b",
    ModelRole.VISION: "qwen/qwen3.8-27b",
    ModelRole.SAFETY_JUDGE: "openai/gpt-oss-safeguard-20b",
}


def test_idm1_fields_are_additive_with_defaults() -> None:
    record = ModelRecord(provider="p", model_id="m", modality=Modality.TEXT, context_limit=1)
    assert (record.license, record.license_verified, record.weights_revision, record.capabilities,
            record.source_url) == ("", False, "", (), "")
    names = [f.name for f in dataclasses.fields(ModelRecord)]
    # the pre-IDM-1 fields keep their order; the new ones are appended
    assert names[:14] == ["provider", "model_id", "modality", "context_limit", "status", "revision",
                          "supports_structured_output", "supports_tools", "fallbacks", "cost_per_1m_input_usd",
                          "cost_per_1m_output_usd", "typical_latency_ms", "last_verified_at",
                          "reasoning_overhead_tokens"]


def test_role_bindings_are_unchanged() -> None:
    assert dict(_DEFAULT_BINDINGS) == BASELINE_BINDINGS


def test_benchmark_candidates_are_not_bound_and_not_in_the_default_registry(monkeypatch) -> None:
    for role in ModelRole:
        monkeypatch.delenv(role.env_var, raising=False)
    registry = ModelRegistry.default()
    for record in BENCHMARK_CANDIDATES:
        assert record.model_id not in registry.records
        assert record.model_id not in registry.role_bindings.values()


def test_local_candidates_are_pinned_and_licence_verified() -> None:
    local = [r for r in BENCHMARK_CANDIDATES if r.provider == "hf-local"]
    assert 1 <= len(local) <= 2
    for record in local:
        assert len(record.weights_revision) == 40 and record.revision == record.weights_revision
        assert record.license in ("apache-2.0", "mit") and record.license_verified
        assert record.cost_per_1m_input_usd == 0.0 and record.cost_per_1m_output_usd == 0.0


@pytest.mark.parametrize("model_id", sorted(set(ARM_MODEL.values())))
def test_every_candidate_has_a_pinned_identity_and_a_manifest(model_id: str) -> None:
    ident = candidates.identity(model_id)
    parsed = parse_model(ident)
    assert parsed.model_id == model_id
    record = candidates.candidate_record(model_id)
    assert record.capabilities, "capabilities must be recorded"
    assert record.license, "licence must be recorded"
    manifest = json.loads((_REPO / "manifests" / "candidates" / f"model.{candidates.slug(record)}.json")
                          .read_text(encoding="utf-8"))
    assert manifest["identity"] == ident
    assert manifest["bound_to_production_role"] is False
    if record.provider == "hf-local":
        assert manifest["local"]["files"], "weights must be listed with digests"
        assert manifest["local"]["justification"] and manifest["local"]["ram_estimate_gb_fp32"] > 0


def test_a_floating_record_cannot_be_identified() -> None:
    floating = ModelRecord(provider="groq", model_id="some/model", modality=Modality.TEXT, context_limit=1)
    with pytest.raises(IdentityError, match="floating"):
        candidates.identity_of_record(floating)


def test_the_benchmark_registry_binds_one_role_without_fallbacks() -> None:
    registry = candidates.benchmark_registry("openai/gpt-oss-20b", ModelRole.ROUTER_FAST)
    assert registry.model_id_for(ModelRole.ROUTER_FAST) == "openai/gpt-oss-20b"
    assert registry.resolve(ModelRole.ROUTER_FAST).fallbacks == ()
    with pytest.raises(LookupError):
        registry.resolve(ModelRole.SAFETY_JUDGE)
    with pytest.raises(ValueError):
        candidates.benchmark_registry("openbmb/MiniCPM5-1B", ModelRole.ROUTER_FAST)


def test_bound_restores_the_process_registry() -> None:
    from mao.providers import gateway

    before = gateway.registry()
    with candidates.bound("openai/gpt-oss-20b", ModelRole.ROUTER_FAST):
        assert gateway.model_id_for(ModelRole.ROUTER_FAST) == "openai/gpt-oss-20b"
    assert gateway.registry() is before
    assert gateway.model_id_for(ModelRole.ROUTER_FAST) == before.model_id_for(ModelRole.ROUTER_FAST)
