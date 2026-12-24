"""O1A: TraceSchema, StagedRunRecord (+checkpoint) and StageObservation project into RE-1 losslessly."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from mao.observability import adapters
from mao.observability.recorder import RecordedEvent
from mao.observability.run_event import RunEventError
from mao.observability.validate import validate_run
from mao.observability.writer import render_lines
from mao.schemas.trace import RetrievalTrace, ToolCallTrace, TraceSchema
from tests.observability.factories import GIT_SHA, PACKAGE, environment

REPO = Path(__file__).resolve().parents[2]
TS0 = "2026-09-27T10:00:00.000000Z"
TS1 = "2026-09-27T10:00:01.500000Z"


def _trace(**overrides: Any) -> TraceSchema:
    data: dict[str, Any] = {
        "trace_id": "0123456789abcdef0123456789abcdef", "workflow": "graphrag", "risk_level": "low",
        "provider": "groq", "model_id": "llama-3.3-70b-versatile", "model_role": "GENERAL_SYNTHESIS",
        "prompt_ref": "synthesis@3", "policy_version": "2026.09", "latency_ms": 1234.5,
        "tool_calls": [ToolCallTrace("pubmed_search", 210.0, True), ToolCallTrace("web_search", 90.5, False, "timeout")],
        "retrieval": RetrievalTrace(index_version="v1", k=5, hits=5, reranker_id="", top_score=0.8, scorer="cosine"),
        "input_tokens": 900, "output_tokens": 120, "estimated_cost_usd": 0.0021,
        "quality_scores": {"faithfulness": 0.9}, "safety_flags": ["nli_unentailed", "ungrounded_claims"],
    }
    data.update(overrides)
    return TraceSchema(**data)


def _to_run(trace: TraceSchema, recorded: tuple[RecordedEvent, ...] = ()) -> Any:
    return adapters.trace_to_run(trace, started_at=TS0, finished_at=TS1, code={"git_sha": GIT_SHA, "dirty": False},
                                 environment=environment(torch_num_threads=0), identities={"package": PACKAGE},
                                 recorded=recorded)


class TestTraceSchemaToRequestRun:
    def test_every_mapped_field_is_preserved(self) -> None:
        trace = _trace()
        run = _to_run(trace)
        assert adapters.run_to_trace_fields(run) == adapters.trace_mapped_fields(trace)
        assert run.header.kind == "request" and run.run_id == "run_" + trace.trace_id

    @pytest.mark.parametrize("overrides", [
        {"tool_calls": [], "safety_flags": [], "retrieval": None},
        {"input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0, "workflow": "clinical"},
    ])
    def test_lossless_on_sparse_traces(self, overrides: dict[str, Any]) -> None:
        trace = _trace(**overrides)
        assert adapters.run_to_trace_fields(_to_run(trace)) == adapters.trace_mapped_fields(trace)

    def test_the_trace_is_not_changed(self) -> None:
        trace = _trace()
        before = copy.deepcopy(trace.to_dict())
        _to_run(trace)
        assert trace.to_dict() == before

    def test_the_run_validates_and_carries_no_content(self) -> None:
        run = _to_run(_trace())
        lines = render_lines(run.header, [e.as_dict() for e in run.events])
        validate_run([json.loads(line) for line in lines])
        text = "\n".join(lines)
        for unmapped in ("timeout", "synthesis@3", "faithfulness", "llama-3.3-70b-versatile", "GENERAL_SYNTHESIS"):
            assert unmapped not in text  # the error text is content; the rest have no RE-1 slot

    def test_recorded_retrieval_supersedes_the_trace_summary(self) -> None:
        recorded = (RecordedEvent("retrieval.completed", {"retriever_id": "fusion.native_dbsf", "n_results": 5},
                                  stage_id="retrieve.fusion", ts=TS0),)
        run = _to_run(_trace(), recorded)
        retrievals = [e for e in run.events if e.type == "retrieval.completed"]
        assert [e.attrs["retriever_id"] for e in retrievals] == ["fusion.native_dbsf"]

    @pytest.mark.parametrize("overrides", [
        {"tool_calls": [ToolCallTrace("Patient John Smith DOB 1950", 1.0, True)]},
        {"workflow": "what dose for my father"},
        {"safety_flags": ["the answer said X"]},
        {"trace_id": "not-a-hex-id"},
    ])
    def test_content_or_a_malformed_id_is_refused(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(RunEventError):
            _to_run(_trace(**overrides))

    def test_the_mapping_tables_cover_every_trace_field(self) -> None:
        fields = set(_trace().to_dict())
        described = " ".join([*adapters.TRACE_MAPPED, *adapters.TRACE_UNMAPPED])
        assert all(name in described for name in fields), sorted(f for f in fields if f not in described)


def _checkpoint(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (REPO / path).read_text(encoding="utf-8").splitlines() if line.strip()]


class TestStagedRunRecordToBenchmarkRun:
    @pytest.fixture(scope="class")
    def baseline(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        record = json.loads((REPO / "reports/baseline.json").read_text(encoding="utf-8"))
        return record, _checkpoint("reports/baseline.checkpoint.jsonl")

    def test_every_mapped_checkpoint_field_is_preserved(self, baseline: Any) -> None:
        record, lines = baseline
        run = adapters.staged_record_to_run(record, lines, started_at=TS0)
        assert adapters.run_to_checkpoint_fields(run) == adapters.checkpoint_mapped_fields(lines)

    def test_header_carries_the_record_provenance(self, baseline: Any) -> None:
        record, lines = baseline
        run = adapters.staged_record_to_run(record, lines, started_at=TS0)
        prov = record["provenance"]
        assert run.header.kind == "benchmark"
        assert run.header.code == adapters.split_git_sha(prov["git_sha"])
        assert run.header.code["dirty"] is prov["git_sha"].endswith("-dirty")
        env = run.header.environment
        assert env["omp_num_threads"] == prov["threads"]["OMP_NUM_THREADS"]
        assert env["torch_num_threads"] == prov["threads"]["torch_num_threads"]
        assert run.header.identities["benchmark"].endswith(record["benchmark_fingerprint"])
        assert "models" not in run.header.identities  # both revisions are 'unpinned': IDENT-1 refuses them

    def test_a_complete_checkpoint_ends_in_run_completed_a_partial_one_does_not(self, baseline: Any) -> None:
        record, lines = baseline
        assert adapters.staged_record_to_run(record, lines, started_at=TS0).events[-1].type == "run.completed"
        partial = adapters.staged_record_to_run(record, lines[:10], started_at=TS0)
        assert partial.events[-1].type == "checkpoint.written"

    def test_replay_keys_equal_the_control_layer_definition(self, baseline: Any) -> None:
        from mao.control.trace import replay_key

        record, lines = baseline
        run = adapters.staged_record_to_run(record, lines[:3], started_at=TS0)
        keys = [e.attrs["replay_key"] for e in run.events if e.type == "checkpoint.written"]
        assert keys == [replay_key(record["provenance"], line["query_id"]) for line in lines[:3]]

    def test_the_record_and_checkpoint_are_not_changed(self, baseline: Any) -> None:
        record, lines = baseline
        before = (copy.deepcopy(record), copy.deepcopy(lines))
        adapters.staged_record_to_run(record, lines, started_at=TS0)
        assert (record, lines) == before

    def test_the_run_id_is_deterministic(self, baseline: Any) -> None:
        record, lines = baseline
        first = adapters.staged_record_to_run(record, lines, started_at=TS0)
        assert first.run_id == adapters.staged_record_to_run(record, lines, started_at=TS0).run_id

    def test_a_record_through_the_frozen_type_projects_too(self) -> None:
        """The adapter reads StagedRunRecord.as_dict(): the frozen type's own serialisation."""
        from mao.eval.run_record import RUN_RECORD_SCHEMA

        record = json.loads((REPO / "reports/baseline.json").read_text(encoding="utf-8"))
        assert record["schema"] == RUN_RECORD_SCHEMA


class TestStageObservations:
    def test_observations_project_and_invert(self) -> None:
        from mao.control.trace import StageObservation

        observations = [StageObservation("O1A", "fusion", 55, 812.5), StageObservation("O1A", "rerank", 5, 1900.0),
                        StageObservation("O1A", "fusion", 40, 700.0)]
        events = adapters.stage_observations_to_events(observations, ts=TS0)
        assert adapters.events_to_stage_observations(events) == [
            (o.task_id, o.stage, o.n_items, o.elapsed_ms) for o in observations
        ]
        assert len({e.stage_id for e in events}) == 3  # stage ids stay unique within the run

    def test_observations_from_the_live_seam(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from mao.control.trace import observe_stages
        from mao.rag.retrieval import pipeline

        collected: list[Any] = []
        with observe_stages("O1A", collected.append):
            pipeline._observe("fusion", [{"doc_id": "PMC1"}] * 3, 0.0)
            pipeline._observe("rerank", [{"doc_id": "PMC1"}], 0.0)
        events = adapters.stage_observations_to_events(collected, ts=TS0)
        assert [(t, s, n) for t, s, n, _ in adapters.events_to_stage_observations(events)] == [
            ("O1A", "fusion", 3), ("O1A", "rerank", 1)
        ]
