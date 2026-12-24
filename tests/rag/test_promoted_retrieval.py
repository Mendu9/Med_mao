"""P2-12 (W7): the request path executes exactly the promoted package, or refuses."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mao.rag.retrieval import hybrid as hybrid_leg
from mao.rag.retrieval import pipeline, serving
from mao.rag.retrieval_package import (
    PROMOTED_PACKAGE_PATH,
    RetrievalPackageError,
    load_package,
    parse_package,
    verify_against_shipped_manifests,
    with_digest,
)
from tests.rag.test_retrieval_package import _body


class _MissCache:
    def __init__(self) -> None:
        self.keys: list[dict[str, Any]] = []

    def make_semantic_key(self, query: str, **kwargs: Any) -> str:
        self.keys.append(kwargs)
        return "sem"

    def get(self, key: str) -> None:
        return None

    def set(self, key: str, value: Any) -> None:
        return None


def _native_body(**overrides: Any) -> dict[str, Any]:
    from mao.rag.retrieval.fusion_config import FusionConfig

    fusion = FusionConfig(method="native_dbsf", depth=100, weights={"dense": 1.0, "sparse": 1.0},
                          legs={"dense": "e" * 64, "sparse": "native"}, chunker_id="whole-document@1.0.0")
    body = _body(fusion={"config": fusion.as_dict(), "config_digest": fusion.digest()}, **overrides)
    return with_digest(body)


@pytest.fixture()
def promoted(monkeypatch: pytest.MonkeyPatch):
    package = parse_package(_native_body())
    monkeypatch.setattr(pipeline, "_package", package)
    monkeypatch.setattr(pipeline, "_cache", _MissCache())
    monkeypatch.setattr(pipeline, "_expand_query", lambda q: q + " expanded")
    calls: dict[str, Any] = {}

    def fake_search(query: str, pkg: Any, depth: int) -> list[dict[str, Any]]:
        calls["search"] = (query, pkg.label, depth)
        return [{"text": f"t{i}", "chunk_id": f"c{i}", "doc_id": f"PMC{i}", "score": 1.0 - i / 10,
                 "score_scale": "uncalibrated", "retriever_id": "fusion.native_dbsf"} for i in range(8)]

    monkeypatch.setattr(serving, "native_hybrid_search", fake_search)
    monkeypatch.setattr(pipeline, "_mmr_dedup", lambda ranked, threshold: ranked)

    def no_rerank(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the package declares no reranker; rerank() must not be called")

    monkeypatch.setattr(pipeline, "rerank", no_rerank)
    return package, calls


class TestTheRequestPathIsThePackage:
    def test_one_hybrid_query_at_the_package_depth_then_the_fallback(self, promoted) -> None:
        package, calls = promoted
        results = pipeline.retrieve("amyloid", top_k=5)
        assert calls["search"] == ("amyloid expanded", package.label, 100)
        assert [r.metadata["doc_id"] for r in results] == [f"PMC{i}" for i in range(5)]  # fusion order kept

    def test_the_stages_are_observed_fusion_then_rerank(self, promoted) -> None:
        seen: list[tuple[str, int]] = []
        previous = pipeline.set_stage_observer(lambda stage, chunks, _: seen.append((stage, len(chunks))))
        try:
            pipeline.retrieve("amyloid", top_k=3)
        finally:
            pipeline.set_stage_observer(previous)
        assert seen == [("fusion", 8), ("rerank", 3)]

    def test_the_cache_key_carries_domain_top_n_and_top_k(self, promoted) -> None:
        pipeline.retrieve("amyloid", top_n=37, top_k=7, domain="stroke")
        assert pipeline._cache.keys[-1] == {"domain": "stroke", "top_k": 7, "top_n": 37}  # type: ignore[attr-defined]


class TestFailureAndFallbackBehaviour:
    def test_an_empty_result_is_not_cached(self, promoted, monkeypatch) -> None:
        """G7-4: a transport failure degrades to []; caching it would blank evidence for the TTL."""
        stored: list[Any] = []
        pipeline._cache.set = lambda key, value: stored.append(value)  # type: ignore[method-assign]
        monkeypatch.setattr(serving, "native_hybrid_search", lambda query, pkg, depth: [])
        assert pipeline.retrieve("amyloid") == []
        assert stored == []

    def test_a_promoted_result_is_uncalibrated_so_the_literature_fallback_runs(self, promoted) -> None:
        """G7-2: with no reranker every promoted result is UNCALIBRATED. Without the query (a merged
        sub-query list) rag_is_sufficient() stays False and PubMed + web search run through their
        authorised sinks; a single-query list is judged by the calibrated W7-S1 policy
        (tests/agents/test_sufficiency.py)."""
        from mao.agents.graphrag_agent import rag_is_sufficient
        from mao.rag.reranker import UNCALIBRATED

        results = pipeline.retrieve("amyloid", top_k=5)
        assert results and {r.scorer for r in results} == {UNCALIBRATED}
        assert rag_is_sufficient(results) is False


class TestThePackageMustBeExecutable:
    @pytest.mark.parametrize("override, reason", [
        ({"graph": {"manifest_id": "mao-graph-v1", "sha256": "4" * 64}}, "graph"),
        ({"reranker": {"spec_id": "x", "model_id": "org/other", "revision": "a" * 40, "weights_sha256": "5" * 64}},
         "reranker"),
    ])
    def test_an_unsupported_package_is_refused(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               override: dict[str, Any], reason: str) -> None:
        path = tmp_path / "package.json"
        path.write_text(json.dumps(_native_body(**override)), encoding="utf-8")
        monkeypatch.setattr(pipeline, "PROMOTED_PACKAGE_PATH", path)
        monkeypatch.setattr(pipeline, "_package", None)
        monkeypatch.setattr(pipeline, "verify_against_shipped_manifests", lambda package: None)
        with pytest.raises(RetrievalPackageError, match=reason):
            pipeline.promoted_package()

    def test_a_client_side_fusion_package_is_refused(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "package.json"
        path.write_text(json.dumps(_body()), encoding="utf-8")
        monkeypatch.setattr(pipeline, "PROMOTED_PACKAGE_PATH", path)
        monkeypatch.setattr(pipeline, "_package", None)
        monkeypatch.setattr(pipeline, "verify_against_shipped_manifests", lambda package: None)
        with pytest.raises(RetrievalPackageError, match="native fusion"):
            pipeline.promoted_package()

    def test_a_package_contradicting_the_shipped_manifests_is_refused(self) -> None:
        with pytest.raises(RetrievalPackageError, match="contradicts the shipped C6 manifests"):
            verify_against_shipped_manifests(parse_package(_native_body()))


class _FakeClient:
    def __init__(self, target: str | None) -> None:
        self.target = target
        self.calls: list[str] = []

    def get_aliases(self) -> Any:
        self.calls.append("get_aliases")
        aliases = [] if self.target is None else [SimpleNamespace(alias_name="mao_retrieval", collection_name=self.target)]
        return SimpleNamespace(aliases=aliases)

    def query_points(self, **kwargs: Any) -> Any:
        self.calls.append(f"query_points:{kwargs['collection_name']}")
        self.kwargs = kwargs
        hits = [SimpleNamespace(id=i, score=s, payload={"row": row, "chunk_id": f"c{row}", "doc_id": f"PMC{row}",
                                                        "text": f"t{row}", "source": f"PMC{row}",
                                                        "score_scale": "cosine", "retriever_id": "spoof"})
                for i, (s, row) in enumerate([(0.5, 7), (0.9, 3), (0.5, 2)])]
        return SimpleNamespace(points=hits)


@pytest.fixture()
def leg(monkeypatch: pytest.MonkeyPatch):
    package = parse_package(_native_body())
    order: list[str] = []
    monkeypatch.setattr(hybrid_leg, "_serving_checked_for", None)
    monkeypatch.setattr(hybrid_leg, "qualify_collection", lambda base: base)  # the primary checkout
    monkeypatch.setattr(hybrid_leg, "_package_vocabulary", lambda pkg: {"amyloid": 0, "plaque": 1})
    monkeypatch.setattr(hybrid_leg, "embed_query", lambda q: [0.1, 0.2])
    monkeypatch.setattr("mao.trust.egress.sinks.authorise_vector_query", lambda texts: order.append("authorised"))
    return package, order


class TestTheHybridLeg:
    def test_it_is_authorised_before_any_client_call_and_reads_only_the_alias(self, leg, monkeypatch) -> None:
        package, order = leg
        client = _FakeClient(package.collection)
        monkeypatch.setattr(hybrid_leg, "_read_client", lambda: order.append("client") or client)
        chunks = hybrid_leg.native_hybrid_search("amyloid unknown", package, depth=100)
        assert order[:2] == ["authorised", "client"]
        assert client.calls == ["get_aliases", "query_points:mao_retrieval"]
        assert [c["doc_id"] for c in chunks] == ["PMC3", "PMC2", "PMC7"]  # score, then artifact row
        assert {c["score_scale"] for c in chunks} == {"uncalibrated"}
        assert {c["retriever_id"] for c in chunks} == {"fusion.native_dbsf"}  # the payload cannot spoof it
        dense, sparse = client.kwargs["prefetch"]
        assert dense.using == "dense" and dense.limit == 100 and dense.params.exact is True
        assert sparse.using == "bm25" and list(sparse.query.indices) == [0]

    def test_an_alias_that_left_the_package_collection_is_refused(self, leg, monkeypatch) -> None:
        package, _ = leg
        monkeypatch.setattr(hybrid_leg, "_read_client", lambda: _FakeClient("mao_knowledge__dx_decoy00000"))
        with pytest.raises(hybrid_leg.PackageServingError, match="resolves to"):
            hybrid_leg.native_hybrid_search("amyloid", package, depth=100)

    def test_a_query_with_no_known_token_sends_the_dense_prefetch_only(self, leg, monkeypatch) -> None:
        package, _ = leg
        client = _FakeClient(package.collection)
        monkeypatch.setattr(hybrid_leg, "_read_client", lambda: client)
        hybrid_leg.native_hybrid_search("nothing here", package, depth=100)
        assert [p.using for p in client.kwargs["prefetch"]] == ["dense"]

    def test_the_leg_never_uses_the_dense_legs_client(self) -> None:
        source = Path(hybrid_leg.__file__).read_text(encoding="utf-8")
        assert "_get_qdrant_client" not in source and "cfg.qdrant_collection" not in source


def test_the_shipped_package_verifies_against_the_shipped_manifests() -> None:
    if not PROMOTED_PACKAGE_PATH.exists():
        pytest.skip("no package promoted in this checkout")
    package = load_package(PROMOTED_PACKAGE_PATH)
    verify_against_shipped_manifests(package)
    assert package.reranker is None and package.graph is None
    assert package.fusion.method == "native_dbsf"
    assert package.collection.startswith("mao_knowledge__hx_") and package.alias == "mao_retrieval"
