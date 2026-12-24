"""O1A: request-path emission - a failing sink never changes a request; retrieval stays bit-identical;
request runs carry no content."""
from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any, ClassVar

import pytest

from mao.observability import environment as env_module
from mao.observability import recorder as rec
from mao.observability import retrieval_observer
from mao.observability.reader import load_runs
from mao.observability.sink import RunSink, emit_trace_run
from mao.rag.retrieval import pipeline, serving
from mao.schemas.trace import RetrievalTrace, ToolCallTrace, TraceSchema
from tests.observability.factories import GIT_SHA, PACKAGE
from tests.rag.test_promoted_retrieval import promoted  # noqa: F401  (fixture)

PATIENT_QUERY = "Patient John Smith DOB 1950-01-01 MRN 4471 chest pain donepezil dose"


@pytest.fixture(autouse=True)
def _code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAO_GIT_SHA", GIT_SHA)
    monkeypatch.setenv("MAO_GIT_DIRTY", "0")
    monkeypatch.delenv("MAO_RUN_EVENTS", raising=False)
    env_module.code_identity.cache_clear()
    yield
    env_module.code_identity.cache_clear()


def _trace(**overrides: Any) -> TraceSchema:
    data: dict[str, Any] = {
        "trace_id": "fedcba9876543210fedcba9876543210", "workflow": "graphrag", "risk_level": "low",
        "provider": "groq", "model_id": "m", "model_role": "GENERAL_SYNTHESIS", "prompt_ref": "", "policy_version": "p",
        "latency_ms": 10.0, "tool_calls": [ToolCallTrace("pubmed_search", 3.0, True)],
        "retrieval": RetrievalTrace(index_version="v", k=5, hits=5), "safety_flags": [],
    }
    data.update(overrides)
    return TraceSchema(**data)


def _request(result: dict[str, Any], sink: RunSink, trace: TraceSchema | None = None) -> dict[str, Any]:
    """What the Join's call site does beside emit_trace: emit, then return the result untouched."""
    emit_trace_run(trace or _trace(), identities={"package": PACKAGE}, sink=sink)
    return result


class TestASinkFailureNeverChangesTheRequest:
    RESULT: ClassVar[dict[str, Any]] = {"answer": "text", "status": 200, "metadata": {"chunks_retrieved": 5}}

    def test_a_writer_that_raises(self, tmp_path: Path) -> None:
        def broken(directory: Path, run: Any) -> None:
            raise OSError("disk full")

        sink = RunSink(tmp_path, writer=broken)
        result = copy.deepcopy(self.RESULT)
        assert _request(result, sink) == self.RESULT
        sink.flush()
        assert sink.stats.failed_write == 1 and sink.stats.written == 0

    def test_a_full_queue(self, tmp_path: Path) -> None:
        gate = threading.Event()

        def slow(directory: Path, run: Any) -> None:
            gate.wait(5)

        sink = RunSink(tmp_path, max_pending=1, writer=slow)
        results = [_request(copy.deepcopy(self.RESULT), sink) for _ in range(5)]
        gate.set()
        sink.flush()
        assert results == [self.RESULT] * 5
        assert sink.stats.dropped_full >= 1

    def test_submit_itself_raising(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        sink = RunSink(tmp_path)
        monkeypatch.setattr(sink._queue, "put_nowait", lambda run: (_ for _ in ()).throw(RuntimeError("boom")))
        assert _request(copy.deepcopy(self.RESULT), sink) == self.RESULT
        assert sink.stats.failed_write == 1

    def test_no_code_identity(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("mao.observability.sink.code_identity", lambda: None)
        sink = RunSink(tmp_path)
        assert _request(copy.deepcopy(self.RESULT), sink) == self.RESULT
        assert sink.stats.failed_build == 1

    def test_a_trace_carrying_content(self, tmp_path: Path) -> None:
        sink = RunSink(tmp_path)
        trace = _trace(tool_calls=[ToolCallTrace(PATIENT_QUERY, 1.0, True)])
        assert _request(copy.deepcopy(self.RESULT), sink, trace) == self.RESULT
        sink.flush()
        assert sink.stats.failed_build == 1 and not list(tmp_path.glob("*.jsonl"))

    def test_disabled_by_env(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MAO_RUN_EVENTS", "0")
        sink = RunSink(tmp_path)
        assert _request(copy.deepcopy(self.RESULT), sink) == self.RESULT
        assert sink.stats.disabled == 1 and not list(tmp_path.glob("*"))

    def test_a_healthy_sink_writes_one_valid_run(self, tmp_path: Path) -> None:
        sink = RunSink(tmp_path)
        _request(copy.deepcopy(self.RESULT), sink)
        sink.flush()
        runs, refused = load_runs(tmp_path)
        assert refused == [] and len(runs) == 1
        header = runs[0].header
        assert header.kind == "request" and header.code == {"git_sha": GIT_SHA, "dirty": False}
        assert "omp_num_threads" in header.environment and "torch_num_threads" in header.environment


def _ranked_snapshot(results: list[Any]) -> list[tuple[Any, ...]]:
    return [(r.text, r.score, r.scorer, copy.deepcopy(r.metadata)) for r in results]


class TestRetrievalIsBitIdentical:
    def test_ranked_lists_identical_with_and_without_the_observer(self, promoted: Any) -> None:  # noqa: F811
        without = _ranked_snapshot(pipeline.retrieve("amyloid", top_k=5))
        uninstall = retrieval_observer.install()
        try:
            recorder = rec.RunRecorder()
            with rec.bind(recorder):
                observed = pipeline.retrieve("amyloid", top_k=5)
            assert _ranked_snapshot(observed) == without
            types = [e.type for e in recorder.events]
            assert types == ["retrieval.completed", "rerank.completed", "evidence.selected"]
            fused = recorder.events[0].attrs
            assert [r["doc_id"] for r in fused["results"]] == [f"PMC{i}" for i in range(8)]
            assert [r["rank"] for r in fused["results"]] == list(range(1, 9))
            assert fused["results"][0]["raw_score"] == 1.0 and fused["results"][0]["score_scale"] == "uncalibrated"
            assert fused["retriever_id"] == "fusion.native_dbsf"
        finally:
            uninstall()
        assert pipeline._stage_observer is None

    def test_identical_even_when_recording_fails(self, promoted: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
        without = _ranked_snapshot(pipeline.retrieve("amyloid", top_k=5))
        monkeypatch.setattr(retrieval_observer, "stage_events", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
        uninstall = retrieval_observer.install()
        try:
            with rec.bind(rec.RunRecorder()):
                assert _ranked_snapshot(pipeline.retrieve("amyloid", top_k=5)) == without
        finally:
            uninstall()

    def test_the_observer_chains_the_previous_one_and_restores_it(self, promoted: Any) -> None:  # noqa: F811
        seen: list[tuple[str, int]] = []

        def benchmark_observer(stage: str, chunks: Any, elapsed: float) -> None:
            seen.append((stage, len(chunks)))

        previous = pipeline.set_stage_observer(benchmark_observer)
        try:
            uninstall = retrieval_observer.install()
            pipeline.retrieve("amyloid", top_k=3)
            uninstall()
            assert pipeline._stage_observer is benchmark_observer
        finally:
            pipeline.set_stage_observer(previous)
        assert seen == [("fusion", 8), ("rerank", 3)]

    def test_the_observer_does_not_mutate_what_it_reads(self) -> None:
        chunks = [{"doc_id": "PMC1", "chunk_id": "c2_" + "a" * 64, "score": 0.5, "score_scale": "cosine",
                   "retriever_id": "graph.entity_payload", "text": "t"}]
        before = copy.deepcopy(chunks)
        retrieval_observer.stage_events("fusion", chunks, 0.1)
        assert chunks == before


class TestNoContentInRequestRuns:
    def test_a_patient_query_never_reaches_the_run_file(self, promoted: Any, tmp_path: Path,  # noqa: F811
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
        def contaminated(query: str, pkg: Any, depth: int) -> list[dict[str, Any]]:
            # a leg that (wrongly) echoes the query into identifier and scale fields
            return [{"text": query, "chunk_id": query, "doc_id": query, "source": query, "score": 0.9,
                     "score_scale": query, "retriever_id": query},
                    {"text": query, "chunk_id": "c2_" + "b" * 64, "doc_id": "PMC7", "source": "PMC7", "score": 0.5,
                     "score_scale": "uncalibrated", "retriever_id": "fusion.native_dbsf"}]

        monkeypatch.setattr(serving, "native_hybrid_search", contaminated)
        uninstall = retrieval_observer.install()
        recorder = rec.RunRecorder()
        try:
            with rec.bind(recorder):
                pipeline.retrieve(PATIENT_QUERY, top_k=5)
        finally:
            uninstall()
        assert recorder.events  # the valid candidate was recorded; the echoed query was not
        sink = RunSink(tmp_path)
        assert emit_trace_run(_trace(), recorder=recorder, identities={"package": PACKAGE}, sink=sink)
        sink.flush()
        text = next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8")
        for fragment in ("Patient", "John", "Smith", "1950", "4471", "chest", "donepezil"):
            assert fragment not in text
        assert "PMC7" in text  # the identifier that IS a token is kept

    @pytest.mark.parametrize("attrs", [
        {"tool_id": PATIENT_QUERY, "ok": True},
        {"tool_id": "pubmed", "ok": True, "query": "x"},
        {"tool_id": "pubmed", "ok": True, "question_id": "c5_abc"},
    ])
    def test_the_recorder_refuses_and_counts(self, attrs: dict[str, Any]) -> None:
        recorder = rec.RunRecorder()
        assert recorder.record("tool.called", attrs) is False
        assert recorder.refused == 1 and recorder.events == ()

    def test_record_event_without_a_bound_recorder_is_a_no_op(self) -> None:
        assert rec.current_recorder() is None
        rec.record_event("cache.hit")  # nothing to record into; must not raise

    def test_recorders_are_isolated_between_threads(self) -> None:
        a, b = rec.RunRecorder(), rec.RunRecorder()

        def work(recorder: rec.RunRecorder, tool: str) -> None:
            with rec.bind(recorder):
                for _ in range(50):
                    rec.record_event("tool.called", {"tool_id": tool, "ok": True})

        threads = [threading.Thread(target=work, args=(a, "a")), threading.Thread(target=work, args=(b, "b"))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert {e.attrs["tool_id"] for e in a.events} == {"a"} and len(a.events) == 50
        assert {e.attrs["tool_id"] for e in b.events} == {"b"} and len(b.events) == 50

    def test_the_recorder_is_bounded(self) -> None:
        recorder = rec.RunRecorder(max_events=3)
        for _ in range(5):
            recorder.record("cache.miss")
        assert len(recorder.events) == 3 and recorder.dropped == 2
