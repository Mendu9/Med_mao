"""W5-R49b: the reranker is loaded at an exact revision, never by name alone.

`FlagReranker(cfg.reranker_model)` took whatever the hub's `main` pointed at on
the day the process started, and every run record said "unpinned". The registry
now pins the incumbent to one commit, the production load resolves that commit's
snapshot, a model with no pin is refused into the deterministic fallback, and the
revision reaches the cache fingerprint and the run record.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from mao.rag import reranker as reranker_module
from mao.rag import reranker_registry as registry
from mao.rag.reranker_registry import (
    INCUMBENT_SPEC_ID,
    RerankerRegistryError,
    pinned_revision,
    spec_for_model,
)

INCUMBENT_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


def _use_model(monkeypatch: pytest.MonkeyPatch, model_id: str) -> None:
    """cfg is frozen: swap it, in both places the reranker's identity is read from."""
    import mao.core.config as config_module

    swapped = dataclasses.replace(config_module.cfg, reranker_model=model_id)
    monkeypatch.setattr(config_module, "cfg", swapped)
    monkeypatch.setattr(reranker_module, "cfg", swapped)


@pytest.fixture(autouse=True)
def _fresh_reranker_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAO_DISABLE_RERANKER", raising=False)
    monkeypatch.setattr(reranker_module, "_reranker", None)
    monkeypatch.setattr(reranker_module, "_reranker_failed", False)
    monkeypatch.setattr(reranker_module, "_FLAG_AVAILABLE", True)


def test_the_incumbent_is_pinned_to_an_exact_revision() -> None:
    spec = spec_for_model("BAAI/bge-reranker-v2-m3")
    assert spec.spec_id == INCUMBENT_SPEC_ID
    assert spec.pin.revision == INCUMBENT_REVISION
    assert len(spec.pin.weights_sha256) == 64
    assert pinned_revision("BAAI/bge-reranker-v2-m3") == INCUMBENT_REVISION


def test_an_unregistered_model_has_no_pin() -> None:
    with pytest.raises(RerankerRegistryError, match="not a registered reranker"):
        spec_for_model("someone/else-reranker")


def test_the_production_load_resolves_the_pinned_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def fake_snapshot(repo_id: str, revision: str) -> Path:
        seen["snapshot"] = (repo_id, revision)
        return tmp_path

    class FakeFlagReranker:
        def __init__(self, model_name_or_path: str, **kwargs: object) -> None:
            seen["loaded"] = model_name_or_path

    monkeypatch.setattr(registry, "pinned_snapshot", fake_snapshot)
    monkeypatch.setattr(reranker_module, "FlagReranker", FakeFlagReranker)
    _use_model(monkeypatch, "BAAI/bge-reranker-v2-m3")
    assert reranker_module._get_reranker() is not None
    assert seen["snapshot"] == ("BAAI/bge-reranker-v2-m3", INCUMBENT_REVISION)
    assert seen["loaded"] == str(tmp_path), "the model must be loaded from the pinned snapshot, not by name"


def test_an_unpinned_model_is_refused_into_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    class MustNotLoad:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("an unpinned reranker was loaded")

    monkeypatch.setattr(reranker_module, "FlagReranker", MustNotLoad)
    _use_model(monkeypatch, "someone/else-reranker")
    assert reranker_module._get_reranker() is None
    ranked = reranker_module.rerank("q", [{"text": "a", "score": 2.0}, {"text": "b", "score": 1.0}], top_k=2)
    assert [r.text for r in ranked] == ["a", "b"]
    assert all(r.scorer == reranker_module.UNCALIBRATED for r in ranked)


def test_a_benchmark_challenger_is_not_servable(monkeypatch: pytest.MonkeyPatch) -> None:
    """C2's challengers are registered for benchmarking; FlagReranker cannot serve them."""
    class MustNotLoad:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("a sequence-classification challenger was handed to FlagReranker")

    monkeypatch.setattr(reranker_module, "FlagReranker", MustNotLoad)
    _use_model(monkeypatch, "cross-encoder/ms-marco-MiniLM-L-6-v2")
    assert reranker_module._get_reranker() is None


def test_the_cache_fingerprint_carries_the_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    from mao.core.query_cache import reranker_fingerprint

    _use_model(monkeypatch, "BAAI/bge-reranker-v2-m3")
    assert reranker_fingerprint() == f"on:BAAI/bge-reranker-v2-m3@{INCUMBENT_REVISION}"


def test_the_cache_fingerprint_marks_an_unpinned_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from mao.core.query_cache import reranker_fingerprint

    _use_model(monkeypatch, "someone/else-reranker")
    assert reranker_fingerprint() == "on:someone/else-reranker@unpinned"


def test_the_run_record_carries_the_pinned_revision() -> None:
    from mao.eval.run_record import RunProvenance

    provenance = RunProvenance.from_environment(
        rrf_k=60, rrf_list_weights={"dense": 1.0, "sparse": 1.0}, seed=0, git_sha="abc",
        reranker_enabled=True, omp_num_threads="4", torch_num_threads=4,
        library_versions={"x": "1"}, device="cpu",
    )
    assert provenance.reranker_revision == pinned_revision(provenance.reranker_model_id)
