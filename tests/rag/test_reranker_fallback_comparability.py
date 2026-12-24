"""R-15: the no-reranker fallback never orders candidates by incomparable scores.

When the cross-encoder is disabled, unavailable or fails, `rerank()` hands back
the upstream candidates without re-scoring them. It used to sort them by
`score` - a list that, on the production path, mixes raw BM25 (routinely 20-30),
cosine (<= 1), the graph leg's constant 0.5, and all of them multiplied in place by
the both-legs and domain boosts. Sorting that list is BM25 order with the rest
appended, whatever the fusion decided.

It now sorts only a list that `require_comparable_scores` accepts - one declared
scale (or one undeclared source) with every score inside that scale's range - and
otherwise keeps the fusion order it was given.
"""
from __future__ import annotations

import pytest

from mao.rag import reranker as reranker_module
from mao.rag.contracts import BM25_OKAPI, COSINE, UNCALIBRATED
from mao.rag.reranker import CROSS_ENCODER, rerank
from mao.rag.retrieval.scales import (
    BM25_RETRIEVER_ID,
    GRAPH_PAYLOAD_RETRIEVER_ID,
    QDRANT_RETRIEVER_ID,
    RETRIEVER_ID_KEY,
    SCORE_SCALE_KEY,
)


@pytest.fixture
def reranker_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAO_DISABLE_RERANKER", "1")


def _c(cid: str, score: float, scale: str | None, retriever: str | None) -> dict:
    chunk: dict = {"text": cid, "score": score, "chunk_id": cid}
    if scale is not None:
        chunk[SCORE_SCALE_KEY] = scale
    if retriever is not None:
        chunk[RETRIEVER_ID_KEY] = retriever
    return chunk


def _ids(ranked) -> list[str]:
    return [r.metadata["chunk_id"] for r in ranked]


def test_a_mixed_scale_fusion_list_keeps_the_fusion_order(reranker_off) -> None:
    fused = [
        _c("dense_first", 0.81, COSINE, QDRANT_RETRIEVER_ID),
        _c("bm25_second", 27.17, BM25_OKAPI, BM25_RETRIEVER_ID),
        _c("graph_tail", 0.5, UNCALIBRATED, GRAPH_PAYLOAD_RETRIEVER_ID),
    ]
    assert _ids(rerank("q", fused, top_k=3)) == ["dense_first", "bm25_second", "graph_tail"]


def test_a_single_declared_scale_is_sorted_best_first(reranker_off) -> None:
    leg = [_c("a", 0.52, COSINE, QDRANT_RETRIEVER_ID), _c("b", 0.91, COSINE, QDRANT_RETRIEVER_ID)]
    assert _ids(rerank("q", leg, top_k=2)) == ["b", "a"]


def test_a_boost_that_leaves_the_scale_is_not_compared(reranker_off) -> None:
    """A cosine multiplied by 1.15 * 1.2 is no longer a cosine; order is kept."""
    boosted = [_c("a", 0.70, COSINE, QDRANT_RETRIEVER_ID), _c("b", 0.9 * 1.15 * 1.2, COSINE, QDRANT_RETRIEVER_ID)]
    assert _ids(rerank("q", boosted, top_k=2)) == ["a", "b"]


def test_two_uncalibrated_legs_are_not_compared(reranker_off) -> None:
    chunks = [_c("a", 0.1, UNCALIBRATED, "leg.one"), _c("b", 0.9, UNCALIBRATED, "leg.two")]
    assert _ids(rerank("q", chunks, top_k=2)) == ["a", "b"]


def test_a_declared_and_an_undeclared_candidate_are_not_compared(reranker_off) -> None:
    chunks = [_c("a", 0.1, COSINE, QDRANT_RETRIEVER_ID), _c("b", 0.9, None, None)]
    assert _ids(rerank("q", chunks, top_k=2)) == ["a", "b"]


def test_one_undeclared_source_is_still_sorted(reranker_off) -> None:
    """Legacy tolerance: one code path emits one scale even when it has no name."""
    chunks = [_c("a", 24.28, None, None), _c("b", 27.17, None, None)]
    assert _ids(rerank("q", chunks, top_k=2)) == ["b", "a"]


def test_a_missing_score_keeps_the_order(reranker_off) -> None:
    chunks = [{"text": "a", "chunk_id": "a"}, _c("b", 0.9, COSINE, QDRANT_RETRIEVER_ID)]
    assert _ids(rerank("q", chunks, top_k=2)) == ["a", "b"]


def test_the_fallback_truncates_to_top_k_and_is_uncalibrated(reranker_off) -> None:
    fused = [_c(f"c{i}", float(i), BM25_OKAPI if i % 2 else COSINE, "x") for i in range(5)]
    ranked = rerank("q", fused, top_k=3)
    assert _ids(ranked) == ["c0", "c1", "c2"]
    assert {r.scorer for r in ranked} == {reranker_module.UNCALIBRATED}


def test_an_inference_failure_uses_the_same_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    class Failing:
        def compute_score(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(reranker_module, "_get_reranker", lambda: Failing())
    fused = [_c("dense_first", 0.81, COSINE, QDRANT_RETRIEVER_ID), _c("bm25_second", 27.17, BM25_OKAPI, BM25_RETRIEVER_ID)]
    assert _ids(rerank("q", fused, top_k=2)) == ["dense_first", "bm25_second"]


def test_the_cross_encoder_path_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    class Scorer:
        def compute_score(self, pairs, normalize=True):
            return [0.2, 0.9, 0.5][: len(pairs)]

    monkeypatch.setattr(reranker_module, "_get_reranker", lambda: Scorer())
    fused = [
        _c("a", 27.0, BM25_OKAPI, BM25_RETRIEVER_ID),
        _c("b", 0.5, COSINE, QDRANT_RETRIEVER_ID),
        _c("c", 0.5, UNCALIBRATED, GRAPH_PAYLOAD_RETRIEVER_ID),
    ]
    ranked = rerank("q", fused, top_k=3)
    assert _ids(ranked) == ["b", "c", "a"]
    assert {r.scorer for r in ranked} == {CROSS_ENCODER}


def test_require_comparable_scores_has_a_production_caller() -> None:
    import inspect

    assert "require_comparable_scores" in inspect.getsource(reranker_module)
