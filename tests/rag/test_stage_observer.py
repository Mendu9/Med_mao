"""The per-stage observer §5.3's fusion-vs-rerank numbers are taken through.

Audit §5.3 requires Recall@k at the FUSION stage reported separately from the
RERANK stage. ``retrieve()`` returns only the final top-K, so the benchmark
harness either observes the production path or re-implements it — and a
re-implementation that drifts is how a baseline comes to describe a pipeline that
no longer exists.

These tests pin three things about that observer:

1. it is ``None`` in production, so installing the hook did not change what a
   normal query does;
2. ``retrieve()`` calls it for BOTH stages, in order, with the fusion list being
   the one handed to the reranker rather than the reranker's own output;
3. a failing observer FAILS THE RUN. A measurement harness that swallows a
   dropped stage produces a number with an unrecorded hole in it.

They drive the real ``retrieve()`` with the heavy legs stubbed, using the same
shape ``tests/rag/test_query_path_cannot_fetch.py`` established, so the code
under test is the production function and not a copy of it.
"""
from __future__ import annotations

import pytest

from mao.rag.reranker import RankedChunk


class _AlwaysMissCache:
    """A cache that never hits, so `retrieve()` always runs the whole pipeline."""

    def make_key(self, *args: object, **kwargs: object) -> str:
        return "vector-key"

    def make_semantic_key(self, *args: object, **kwargs: object) -> str:
        return "semantic-key"

    def get(self, key: str) -> None:
        return None

    def set(self, key: str, value: object) -> None:
        return None


class _EmptyGraph:
    def number_of_nodes(self) -> int:
        return 0


@pytest.fixture()
def observable_pipeline(monkeypatch):
    """A real `retrieve()` whose legs return known chunks and a known top-K."""
    import mao.rag.retrieval.pipeline as pipeline

    dense_chunks = [
        {"chunk_id": "c1", "doc_id": "PMC0000001", "text": "alpha", "score": 0.9},
        {"chunk_id": "c2", "doc_id": "PMC0000002", "text": "beta", "score": 0.8},
        {"chunk_id": "c3", "doc_id": "PMC0000003", "text": "gamma", "score": 0.7},
    ]

    monkeypatch.setattr(pipeline, "_cache", _AlwaysMissCache())
    monkeypatch.setattr(pipeline, "embed_query", lambda query: [0.1, 0.2, 0.3])
    monkeypatch.setattr(pipeline, "_vector_search", lambda query, n: list(dense_chunks))
    monkeypatch.setattr(pipeline, "_bm25_search", lambda query, n: [])
    monkeypatch.setattr(pipeline, "extract_entities", lambda text: [])
    monkeypatch.setattr(pipeline, "load_graph", _EmptyGraph)
    monkeypatch.setattr(
        pipeline,
        "rerank",
        lambda query, chunks, top_k: [
            RankedChunk(text=chunks[0].get("text", ""), score=1.0, metadata=chunks[0])
        ],
    )
    monkeypatch.setattr(pipeline, "_mmr_dedup", lambda ranked, threshold: ranked)
    monkeypatch.setattr(pipeline, "_stage_observer", None, raising=False)
    return pipeline


class TestTheObserverIsOffInProduction:
    def test_the_module_ships_with_no_observer_installed(self) -> None:
        """A hook that defaulted to on would be a behaviour change, not a probe."""
        import mao.rag.retrieval.pipeline as pipeline

        assert pipeline._stage_observer is None

    def test_a_query_with_no_observer_returns_normally(self, observable_pipeline) -> None:
        results = observable_pipeline.retrieve_incumbent("what causes amyloid plaques")
        assert [chunk.text for chunk in results] == ["alpha"]

    def test_set_stage_observer_returns_the_previous_one_and_restores(
        self, observable_pipeline
    ) -> None:
        def first(stage, chunks, elapsed):  # pragma: no cover - never called
            raise AssertionError

        previous = observable_pipeline.set_stage_observer(first)
        assert previous is None
        assert observable_pipeline.set_stage_observer(None) is first
        assert observable_pipeline._stage_observer is None


class TestBothStagesAreObservedAndAreDifferent:
    def test_retrieve_reports_fusion_then_rerank(self, observable_pipeline) -> None:
        seen: list[tuple[str, list[str], float]] = []

        def observer(stage, chunks, elapsed):
            texts = [
                chunk.text if isinstance(chunk, RankedChunk) else chunk.get("text", "")
                for chunk in chunks
            ]
            seen.append((stage, texts, elapsed))

        observable_pipeline.set_stage_observer(observer)
        try:
            observable_pipeline.retrieve_incumbent("what causes amyloid plaques")
        finally:
            observable_pipeline.set_stage_observer(None)

        assert [stage for stage, _, _ in seen] == ["fusion", "rerank"]
        fusion_texts = seen[0][1]
        rerank_texts = seen[1][1]
        # The point of §5.3: fusion is the candidate list the reranker was GIVEN,
        # so it is strictly larger than what the reranker returned. If the fusion
        # slot were observed after the rerank these two would be equal, and the
        # reranker would be credited with recall it cannot create.
        assert fusion_texts == ["alpha", "beta", "gamma"]
        assert rerank_texts == ["alpha"]
        assert len(fusion_texts) > len(rerank_texts)

    def test_the_elapsed_times_are_monotonic_from_one_start(
        self, observable_pipeline
    ) -> None:
        """Both stages time from the same query start, so rerank >= fusion."""
        elapsed: list[float] = []

        observable_pipeline.set_stage_observer(
            lambda stage, chunks, seconds: elapsed.append(seconds)
        )
        try:
            observable_pipeline.retrieve_incumbent("what causes amyloid plaques")
        finally:
            observable_pipeline.set_stage_observer(None)

        assert len(elapsed) == 2
        assert elapsed[0] >= 0.0
        assert elapsed[1] >= elapsed[0]


class TestAFailingObserverFailsTheRun:
    def test_an_observer_that_raises_is_not_swallowed(self, observable_pipeline) -> None:
        """00_RULES: never hide failures. A dropped stage must not be silent."""

        def exploding(stage, chunks, elapsed):
            raise RuntimeError("the harness lost a stage")

        observable_pipeline.set_stage_observer(exploding)
        try:
            with pytest.raises(RuntimeError, match="lost a stage"):
                observable_pipeline.retrieve_incumbent("what causes amyloid plaques")
        finally:
            observable_pipeline.set_stage_observer(None)
