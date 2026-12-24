"""P04E: the owner's dated exception to the FA-4 fence (2026-12-10), for the public demo's four reviews only.

It is an exception, not a validation. The frozen fence record, its floors and every other binding are unchanged.
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
from pathlib import Path

import pytest

from mao.agents import llm_council
from mao.providers import gateway
from mao.providers.llm.base import ProviderResponse
from mao.providers.registry import ModelRegistry, ModelRole
from mao.safety import verification

R = importlib.import_module("mao.providers.registry")

OSS, QWEN, OLD = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-safeguard-20b"
REVIEWS = ("judge", "safety", "accuracy", "hallucination")


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    for name in (R.REVIEW_MODELS_ENV, *R.HOSTED_SPACE_ENV_VARS,
                 *(r.env_var for r in ModelRole), *(R.local_role_env(r) for r in ModelRole)):
        monkeypatch.delenv(name, raising=False)
    gateway.reset_registry()
    yield
    gateway.reset_registry()
    gateway.reset_provider()


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setenv(R.REVIEW_MODELS_ENV, "public-demo")


class Provider:
    name = "test"

    def __init__(self, broken: str = "") -> None:
        self.broken, self.asked = broken, []

    def complete(self, *, model_id, messages, temperature, max_tokens):
        self.asked.append((model_id, max_tokens))
        if model_id == self.broken:
            raise RuntimeError("Error code: 503")
        return ProviderResponse(text='VERDICT: PASS {"safety": 9, "groundedness": 9}', input_tokens=1,
                                output_tokens=1, truncated=False)


def _reviews() -> dict[str, str]:
    registry = ModelRegistry.default()
    return {review: registry.resolve_review(review).model_id for review in REVIEWS}


@pytest.mark.parametrize("value", ["", "safeguard"])
def test_the_old_model_reviews_everything_unless_the_demo_asks(monkeypatch, value) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setenv(R.REVIEW_MODELS_ENV, value)
    assert set(_reviews().values()) == {OLD}
    assert OSS not in ModelRegistry.default().records


def test_the_public_demo_uses_the_two_models_the_owner_named(demo) -> None:
    assert _reviews() == {"judge": OSS, "safety": OSS, "accuracy": QWEN, "hallucination": QWEN}


def test_it_is_refused_anywhere_but_a_hosted_space(monkeypatch) -> None:
    monkeypatch.setenv(R.REVIEW_MODELS_ENV, "public-demo")
    with pytest.raises(R.FencedBindingError, match="public demo"):
        ModelRegistry.default()


@pytest.mark.parametrize("value", ["public", "true", OSS, "PUBLIC-DEMO"])
def test_any_other_setting_is_refused(monkeypatch, value) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setenv(R.REVIEW_MODELS_ENV, value)
    with pytest.raises(ValueError, match=R.REVIEW_MODELS_ENV):
        ModelRegistry.default()


def test_it_cannot_be_combined_with_another_judge_binding(monkeypatch, demo) -> None:
    monkeypatch.setenv(ModelRole.SAFETY_JUDGE.env_var, "example/judge")
    with pytest.raises(ValueError, match="ambiguous"):
        ModelRegistry.default()


def test_every_role_keeps_its_binding_and_the_fence_holds_for_everything_else(monkeypatch, demo) -> None:
    registry = ModelRegistry.default()
    assert {role: registry.model_id_for(role) for role in ModelRole} == R._DEFAULT_BINDINGS
    for role, model in ((ModelRole.SAFETY_JUDGE, OSS), (ModelRole.ROUTER_FAST, OSS),
                        (ModelRole.CLINICAL_SYNTHESIS, QWEN), (ModelRole.SAFETY_JUDGE, QWEN)):
        with monkeypatch.context() as m:
            m.delenv(R.REVIEW_MODELS_ENV)
            m.setenv(role.env_var, model)
            with pytest.raises(R.FencedBindingError):
                ModelRegistry.default()


def test_an_unknown_review_is_refused_in_the_demo(demo) -> None:
    with pytest.raises(LookupError):
        ModelRegistry.default().resolve_review("typo")


def test_only_the_safety_judge_role_may_name_a_review(demo) -> None:
    from mao.trust.classes import TrustClass
    from mao.trust.egress.policy import EgressPurpose

    with pytest.raises(ValueError, match="review"):
        gateway.complete(role=ModelRole.ROUTER_FAST, review="judge", messages=[{"role": "user", "content": "x"}],
                         purpose=EgressPurpose.SAFETY_VERIFICATION, trust_class=TrustClass.SAFE_DERIVED_TEXT)


def test_each_review_reaches_its_model_with_that_models_allowance(demo) -> None:
    provider = Provider()
    gateway.set_provider(provider)
    verification._run_judge("answer", "evidence")
    verdict = asyncio.run(llm_council.run_council_async("answer", "evidence"))
    assert verdict["passed"] is True
    assert sorted(provider.asked) == sorted(
        [(OSS, 300 + 768), (OSS, 200 + 768), (QWEN, 200 + 128), (QWEN, 200 + 128)])


@pytest.mark.parametrize("broken", [OSS, QWEN])
def test_a_review_model_that_fails_is_not_replaced(demo, broken) -> None:
    provider = Provider(broken)
    gateway.set_provider(provider)
    verdict = asyncio.run(llm_council.run_council_async("answer", "evidence"))
    assert verdict["passed"] is False and verdict["blocked_by"] == llm_council.REVIEW_UNAVAILABLE
    assert {model for model, _ in provider.asked} <= {OSS, QWEN}


class TestTheSpaceTurnsItOn:
    @pytest.mark.parametrize(("env", "expected"), [
        ({"SPACE_ID": "owner/space"}, "public-demo"),
        ({"SPACE_ID": "owner/space", "MAO_REVIEW_MODELS": "safeguard"}, "safeguard"),
        ({}, None),
    ])
    def test_only_on_a_space_and_never_over_the_operators_choice(self, monkeypatch, env, expected) -> None:
        import os

        # By path: `tests/deploy` shadows the top-level `deploy` package once pytest has imported it.
        path = Path(__file__).resolve().parents[2] / "deploy" / "huggingface" / "space_entrypoint.py"
        spec = importlib.util.spec_from_file_location("space_entrypoint_under_test", path)
        space_entrypoint = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(space_entrypoint)
        monkeypatch.setattr(os, "environ", dict(env))
        space_entrypoint.configure_environment()
        assert os.environ.get("MAO_REVIEW_MODELS") == expected
