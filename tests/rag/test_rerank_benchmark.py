"""C2 harness (scripts/run_rerank_benchmark.py) and the reranker registry's challenger set."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mao.rag.contracts import CROSS_ENCODER, RRF, RetrievalResult
from mao.rag.reranker_registry import (
    DECLINED,
    INCUMBENT_SPEC_ID,
    LOADER_FLAG_RERANKER,
    LOADER_SEQUENCE_CLASSIFICATION,
    LOADER_ST_CROSS_ENCODER,
    REGISTRY,
    RerankerRegistryError,
    get_spec,
    verified_reranker_snapshot,
)
from scripts.run_rerank_benchmark import fallback, plan, read_scores, reranked, select


def _cid(n: int) -> str:
    return "c2_" + f"{n:064x}"


CANDIDATES = tuple(
    RetrievalResult(chunk_id=_cid(n), doc_id=f"PMC{n}", score=1.0 / (60 + r), score_scale=RRF,
                    retriever_id="fusion.rrf", rank=r)
    for r, n in enumerate([5, 6, 7, 8], start=1)
)


class TestTheChallengerSet:
    def test_the_w6_set_plus_one_w7_freshness_challenger(self) -> None:
        assert set(REGISTRY) == {INCUMBENT_SPEC_ID, "medcpt-cross-encoder", "minilm-l6-msmarco", "ettin-reranker-32m"}
        assert get_spec("ettin-reranker-32m").loader == LOADER_ST_CROSS_ENCODER
        for spec in REGISTRY.values():
            assert len(spec.pin.revision) == 40 and len(spec.pin.weights_sha256) == 64
            assert spec.score_scale == CROSS_ENCODER
        assert get_spec(INCUMBENT_SPEC_ID).loader == LOADER_FLAG_RERANKER
        assert {get_spec(s).loader for s in ("medcpt-cross-encoder", "minilm-l6-msmarco")} == {LOADER_SEQUENCE_CLASSIFICATION}

    def test_declined_classes_carry_reasons(self) -> None:
        assert {d["candidate_class"] for d in DECLINED} >= {"llm-reranking", "llm-based cross-encoder", "late-interaction"}
        assert all(d["reason"] for d in DECLINED)

    def test_weights_that_are_not_the_pinned_bytes_are_refused(self, tmp_path: Path) -> None:
        weights = tmp_path / "model.safetensors"
        weights.write_bytes(b"not the pinned weights")
        with pytest.raises(RerankerRegistryError, match="Refusing to score"):
            verified_reranker_snapshot(get_spec("minilm-l6-msmarco"), lambda repo, name, rev: weights)


class TestRerankingOneCandidateSet:
    def test_the_reranker_reorders_and_declares_its_scale(self) -> None:
        scores = {("q", r.chunk_id, r.doc_id): s for r, s in zip(CANDIDATES, (0.1, 0.9, 0.5, 0.7), strict=True)}
        out = reranked("q", CANDIDATES, scores, "x", top_n=4)
        assert [r.doc_id for r in out] == ["PMC6", "PMC8", "PMC7", "PMC5"]
        assert {r.score_scale for r in out} == {CROSS_ENCODER} and [r.rank for r in out] == [1, 2, 3, 4]

    def test_top_n_bounds_the_pool_so_no_recall_is_created(self) -> None:
        scores = {("q", r.chunk_id, r.doc_id): s for r, s in zip(CANDIDATES, (0.1, 0.2, 0.3, 0.99), strict=True)}
        assert {r.doc_id for r in reranked("q", CANDIDATES, scores, "x", top_n=2)} == {"PMC5", "PMC6"}

    def test_ties_keep_the_fusion_order(self) -> None:
        scores = {("q", r.chunk_id, r.doc_id): 0.5 for r in CANDIDATES}
        assert [r.doc_id for r in reranked("q", CANDIDATES, scores, "x", top_n=4)] == ["PMC5", "PMC6", "PMC7", "PMC8"]

    def test_an_unscored_candidate_is_an_error_not_a_zero(self) -> None:
        with pytest.raises(KeyError):
            reranked("q", CANDIDATES, {}, "x", top_n=2)

    def test_the_fallback_is_the_fusion_order_cut_to_top_n(self) -> None:
        assert fallback(CANDIDATES, 3) == CANDIDATES[:3]


def test_scores_checkpoint_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text(json.dumps({"query_id": "q", "chunk_id": "c", "doc_id": "d", "fusion_rank": 1, "score": 0.25}) + "\n",
                    encoding="utf-8")
    assert read_scores(path) == {("q", "c", "d"): 0.25}
    assert read_scores(tmp_path / "absent.jsonl") == {}


def test_plan_scores_the_subset_deeper_than_the_full_set() -> None:
    class Q:
        def __init__(self, qid: str) -> None:
            self.query_id = qid

    class B:
        def __init__(self, ids: list[str]) -> None:
            self.queries = [Q(i) for i in ids]

    subset, whole = B(["a"]), B(["a", "b"])
    assert plan(subset, whole, full=False) == {"a": 50}  # type: ignore[arg-type]
    assert plan(subset, whole, full=True) == {"a": 50, "b": 20}  # type: ignore[arg-type]


class TestSelection:
    def test_within_the_band_the_cheapest_wins(self) -> None:
        tuning = {"fallback@10": 0.60, "big@20": 0.615, "small@20": 0.612, "big@50": 0.62}
        latency = {"fallback@10": 0.0, "big@20": 9000.0, "small@20": 80.0, "big@50": 20000.0}
        record = select(tuning, latency)
        assert record["selected"] == "small@20"  # in band (>= 0.61) and cheapest; the fallback is out of band

    def test_the_fallback_wins_when_no_reranker_clears_the_band(self) -> None:
        tuning = {"fallback@10": 0.60, "big@20": 0.605}
        assert select(tuning, {"fallback@10": 0.0, "big@20": 9000.0})["selected"] == "fallback@10"

    def test_ties_on_latency_prefer_the_smaller_top_n(self) -> None:
        tuning = {"fallback@10": 0.6, "fallback@50": 0.6}
        assert select(tuning, {"fallback@10": 0.0, "fallback@50": 0.0})["selected"] == "fallback@10"
