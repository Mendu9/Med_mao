"""O10: RE-1 exactly as frozen; the writer refuses content; write -> read -> validate round-trips."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from mao.observability import run_event as re1
from mao.observability.reader import find_run, load_runs, parse_lines, read_run
from mao.observability.run_event import Run, RunEventError, is_ident1, is_token
from mao.observability.validate import validate_header, validate_run
from mao.observability.writer import RunWriter, canonical_json, render_lines, write_run
from tests.observability.factories import BENCHMARK, MODEL, PACKAGE, RERANKER, Clock, header, header_dict

SPEC = json.loads((Path(__file__).parent / "re1_frozen_spec.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# o10_schema_exactly_as_frozen
# ---------------------------------------------------------------------------


class TestTheSchemaIsExactlyAsFrozen:
    def test_schema_id_kinds_and_header_fields(self) -> None:
        assert re1.SCHEMA_ID == SPEC["schema_id"]
        assert sorted(re1.RUN_KINDS) == sorted(SPEC["kinds"])
        assert list(re1.HEADER_REQUIRED) == SPEC["header_required"]
        assert list(re1.HEADER_OPTIONAL) == SPEC["header_optional"]
        assert list(re1.CODE_FIELDS) == SPEC["code_fields"]
        assert list(re1.ENVIRONMENT_FIELDS) == SPEC["environment_fields"]
        assert sorted(re1.DEVICES) == SPEC["devices"]

    def test_event_fields(self) -> None:
        assert list(re1.EVENT_REQUIRED) == SPEC["event_required"]
        assert list(re1.EVENT_OPTIONAL) == SPEC["event_optional"]

    def test_the_vocabulary_is_closed_and_in_the_frozen_order(self) -> None:
        assert list(re1.EVENT_TYPES) == list(SPEC["vocabulary"])

    @pytest.mark.parametrize("event_type", list(SPEC["vocabulary"]))
    def test_each_event_carries_exactly_the_frozen_attribute_keys(self, event_type: str) -> None:
        frozen = [k for k in SPEC["vocabulary"][event_type] if not k.startswith("<")]
        assert list(re1.EVENT_ATTRS[event_type]) == [k.rstrip("?") for k in frozen]
        assert sorted(re1.OPTIONAL_MARKED_ATTRS.get(event_type, frozenset())) == sorted(
            k.rstrip("?") for k in frozen if k.endswith("?")
        )
        assert (event_type in re1.COUNT_KEY_PATTERN_TYPES) == ("<contribution counts>" in SPEC["vocabulary"][event_type])

    @pytest.mark.parametrize("event_type", list(SPEC["results"]))
    def test_result_records_carry_exactly_the_frozen_keys(self, event_type: str) -> None:
        frozen = SPEC["results"][event_type]
        assert list(re1.RESULT_FIELDS[event_type]) == [k.rstrip("?") for k in frozen]
        assert sorted(re1.RESULT_OPTIONAL_MARKED.get(event_type, frozenset())) == sorted(
            k.rstrip("?") for k in frozen if k.endswith("?")
        )

    def test_required_core_is_a_subset_of_the_frozen_keys(self) -> None:
        """W10-D2: the listed keys are the closed permitted set; the required core never adds a key."""
        for event_type, core in re1.REQUIRED_CORE_ATTRS.items():
            assert set(core) <= set(re1.EVENT_ATTRS[event_type]), event_type
            assert not set(core) & set(re1.OPTIONAL_MARKED_ATTRS.get(event_type, ())), event_type
        for event_type, core in re1.RESULT_REQUIRED_CORE.items():
            assert set(core) <= set(re1.RESULT_FIELDS[event_type]), event_type

    def test_token_regex_and_terminal_states(self) -> None:
        assert re1.TOKEN_PATTERN == SPEC["token_regex"]
        assert sorted(re1.TERMINAL_STATES) == sorted(SPEC["terminal_states"])
        assert sorted(re1.EXPANSION_KINDS) == sorted(SPEC["expansion_kinds"])


class TestIdentityAndTokenRecognition:
    @pytest.mark.parametrize("value", [
        PACKAGE, MODEL, RERANKER, BENCHMARK,
        "dataset:w7s1-evalset@1.0.0#" + "4" * 64 + "/held_out",
        "exp:retrieval/rerank-bakeoff@2", "run:run_" + "b" * 32, "decision:w7s1/S1-E1",
        "component:fusion/native-dbsf@1.0.0#0123456789ab",
    ])
    def test_ident1_strings_are_recognised(self, value: str) -> None:
        assert is_ident1(value)

    @pytest.mark.parametrize("value", [
        "model:groq/llama-3.3-70b-versatile",  # floating: no revision
        "model:hf/BAAI/bge-reranker-v2-m3@main",
        "component:package/mao-retrieval@1.0.0",  # no digest
        "component:widget/x@1.0.0#0123456789ab",  # unknown kind
        "dataset:x@1#abc",
        "benchmark:x",
    ])
    def test_floating_or_malformed_identities_are_refused(self, value: str) -> None:
        assert not is_ident1(value)

    def test_tokens(self) -> None:
        assert is_token("retrieve.dense") and is_token("PMC123") and is_token("c2_" + "a" * 64)
        assert not is_token("two words") and not is_token("") and not is_token("x" * 201)


# ---------------------------------------------------------------------------
# o10_writer_refuses_content (mutation controls)
# ---------------------------------------------------------------------------


def _writer(kind: str = "request", lines: list[str] | None = None) -> RunWriter:
    out = lines if lines is not None else []
    return RunWriter(header(kind=kind), out.append, clock=Clock())


class TestTheWriterRefusesContent:
    def test_a_free_text_attr_is_refused_and_nothing_is_written(self) -> None:
        lines: list[str] = []
        writer = _writer(lines=lines)
        writer.emit("run.started")
        with pytest.raises(RunEventError, match="neither a token nor an IDENT-1"):
            writer.emit("route.selected", {"route": "what is the dose of donepezil for my father"})
        assert len(lines) == 2  # header + run.started only
        assert writer.emit("route.selected", {"route": "clinical"}).seq == 2  # no seq consumed by the refusal

    @pytest.mark.parametrize("value", [
        "Patient John Smith, DOB 1950-01-01",
        "amyloid plaques in the hippocampus",
        "MRN 12345 / Ward 4",
        "a\nb",
    ])
    def test_patient_like_and_query_strings_are_refused_anywhere(self, value: str) -> None:
        writer = _writer()
        writer.emit("run.started")
        with pytest.raises(RunEventError):
            writer.emit("tool.called", {"tool_id": value, "ok": True})
        with pytest.raises(RunEventError):
            writer.emit("evidence.selected", {"n_items": 1, "sources": [value]})
        with pytest.raises(RunEventError):
            writer.emit("retrieval.completed", {"retriever_id": "dense", "n_results": 1,
                                                "results": [{"doc_id": value, "rank": 1}]})

    @pytest.mark.parametrize("key", ["query", "text", "answer", "rewrite_text", "passage", "prompt"])
    def test_a_content_key_is_refused_whatever_its_value(self, key: str) -> None:
        writer = _writer(kind="benchmark")
        writer.emit("run.started")
        with pytest.raises(RunEventError):
            writer.emit("rewrite.produced", {"rewrite_kind": "hyde", "n_variants": 1, key: "x"})

    def test_a_hash_of_content_is_refused_on_request_runs(self) -> None:
        digest = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
        writer = _writer()
        writer.emit("run.started")
        with pytest.raises(RunEventError, match="bare hex digest"):
            writer.emit("checkpoint.written", {"unit_id": digest})
        with pytest.raises(RunEventError, match="benchmark/evaluation identifier"):
            writer.emit("tool.called", {"tool_id": "pubmed", "ok": True, "query_id": "c5_" + digest})

    def test_benchmark_runs_may_carry_question_ids_and_replay_keys(self) -> None:
        writer = _writer(kind="benchmark")
        writer.emit("run.started")
        writer.emit("checkpoint.written", {"unit_id": "c5_" + "a" * 64, "replay_key": "rk_" + "b" * 64})

    def test_an_unknown_event_type_is_refused(self) -> None:
        writer = _writer()
        writer.emit("run.started")
        with pytest.raises(RunEventError, match="not in the RE-1 vocabulary"):
            writer.emit("answer.ready", {})

    def test_an_attribute_the_contract_does_not_list_is_refused(self) -> None:
        writer = _writer()
        writer.emit("run.started")
        with pytest.raises(RunEventError, match="not an RE-1 attribute"):
            writer.emit("tool.called", {"tool_id": "pubmed", "ok": True, "risk_level": "high"})

    def test_a_floating_model_name_is_refused(self) -> None:
        writer = _writer()
        writer.emit("run.started")
        with pytest.raises(RunEventError, match="IDENT-1"):
            writer.emit("model.called", {"role": "synthesis", "model": "llama-3.3-70b-versatile"})

    def test_contribution_counts_are_admitted_on_expansion_only(self) -> None:
        writer = _writer()
        writer.emit("run.started")
        writer.emit("expansion.applied", {"kind": "graph", "n_nodes": 3, "n_results_contributed": 2})
        with pytest.raises(RunEventError):
            writer.emit("tool.called", {"tool_id": "x", "ok": True, "n_extra": 1})

    def test_nothing_follows_a_terminal_event(self) -> None:
        writer = _writer()
        writer.emit("run.started")
        writer.emit("run.completed", {"terminal_state": "SUCCEEDED", "latency_ms": 12.5})
        with pytest.raises(RunEventError, match="terminal"):
            writer.emit("cost.updated", {"cost_usd_total": 0.0, "input_tokens_total": 0, "output_tokens_total": 0})

    def test_the_first_event_is_run_started(self) -> None:
        with pytest.raises(RunEventError, match="run.started"):
            _writer().emit("cache.hit")


class TestTheValidatorRefusesMalformedRuns:
    def _lines(self) -> list[dict[str, Any]]:
        return [
            header_dict(),
            {"run_id": "run_" + "a" * 32, "seq": 1, "ts": "2026-09-27T10:00:00.001000Z", "type": "run.started"},
            {"run_id": "run_" + "a" * 32, "seq": 2, "ts": "2026-09-27T10:00:00.002000Z", "type": "cache.miss"},
        ]

    def test_the_fixture_is_valid(self) -> None:
        assert len(validate_run(self._lines()).events) == 2

    def test_a_seq_gap_is_refused(self) -> None:
        lines = self._lines()
        lines[2]["seq"] = 3
        with pytest.raises(RunEventError, match="no gaps"):
            validate_run(lines)

    def test_a_reordered_seq_is_refused(self) -> None:
        lines = self._lines()
        lines[1], lines[2] = lines[2], lines[1]
        with pytest.raises(RunEventError):
            validate_run(lines)

    def test_an_unknown_event_type_is_refused(self) -> None:
        lines = self._lines()
        lines[2]["type"] = "research.started"
        with pytest.raises(RunEventError, match="vocabulary"):
            validate_run(lines)

    def test_an_event_of_another_run_is_refused(self) -> None:
        lines = self._lines()
        lines[2]["run_id"] = "run_" + "b" * 32
        with pytest.raises(RunEventError, match="belongs to"):
            validate_run(lines)

    @pytest.mark.parametrize("field", re1.HEADER_REQUIRED)
    def test_a_header_missing_a_required_field_is_refused(self, field: str) -> None:
        data = header_dict()
        del data[field]
        with pytest.raises(RunEventError, match="missing"):
            validate_header(data)

    def test_a_header_field_the_contract_does_not_define_is_refused(self) -> None:
        with pytest.raises(RunEventError, match="does not define"):
            validate_header(header_dict(risk_level="high"))

    @pytest.mark.parametrize("bad", [
        {"run_id": "run_123"}, {"run_id": "run_" + "A" * 32}, {"kind": "chat"}, {"workflow": "two words"},
        {"started_at": "2026-09-27 10:00"}, {"code": {"git_sha": "abc", "dirty": False}},
        {"code": {"git_sha": "a" * 40}}, {"identities": {"models": ["model:groq/llama"]}},
        {"schema": "mao.observability.run_event/2.0.0"}, {"experiment_id": "EXP-1"},
    ])
    def test_malformed_header_values_are_refused(self, bad: dict[str, Any]) -> None:
        with pytest.raises(RunEventError):
            validate_header(header_dict(**bad))


# ---------------------------------------------------------------------------
# o10_reader_validator_roundtrip
# ---------------------------------------------------------------------------


def _full_run() -> RunWriter:
    writer = RunWriter(header(), lambda line: None, clock=Clock())
    writer.emit("run.started")
    writer.emit("route.selected", {"route": "graphrag", "deterministic": True, "escalated": False}, stage_id="route")
    writer.emit("retrieval.started", {"package": PACKAGE, "retriever_id": "fusion.native_dbsf", "k": 5},
                stage_id="retrieve")
    writer.emit("retrieval.completed", {
        "retriever_id": "fusion.native_dbsf", "n_results": 2, "latency_ms": 41.5,
        "results": [{"doc_id": "PMC1", "chunk_id": "c2_" + "a" * 64, "rank": 1, "raw_score": 0.91,
                     "score_scale": "uncalibrated"}, {"doc_id": "PMC2", "rank": 2, "raw_score": 0.5,
                                                      "score_scale": "uncalibrated"}]}, stage_id="retrieve")
    writer.emit("model.called", {"role": "synthesis", "model": MODEL, "input_tokens": 900, "output_tokens": 120,
                                 "latency_ms": 800.0, "cost_usd": 0.0012, "structured_ok": True, "truncated": False,
                                 "attempt": 1}, stage_id="synthesize")
    writer.emit("run.completed", {"terminal_state": "SUCCEEDED", "latency_ms": 1200.0})
    return writer


class TestRoundTrip:
    def test_write_read_validate_round_trip(self, tmp_path: Path) -> None:
        run = _full_run().run()
        path = write_run(tmp_path, run)
        loaded = read_run(path)
        assert loaded == run
        assert find_run(tmp_path, run.run_id) == run
        runs, refused = load_runs(tmp_path)
        assert runs == [run] and refused == []

    def test_canonical_json_is_stable(self, tmp_path: Path) -> None:
        run = _full_run().run()
        first = write_run(tmp_path / "a", run).read_bytes()
        again = write_run(tmp_path / "b", read_run(tmp_path / "a" / f"{run.run_id}.jsonl")).read_bytes()
        assert first == again
        for line in first.decode("utf-8").splitlines():
            assert line == canonical_json(json.loads(line))

    def test_lines_are_sorted_and_compact(self) -> None:
        run = _full_run().run()
        lines = render_lines(run.header, [e.as_dict() for e in run.events])
        for line in lines:
            assert line == json.dumps(json.loads(line), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def test_a_run_file_is_append_only(self, tmp_path: Path) -> None:
        run = _full_run().run()
        write_run(tmp_path, run)
        with pytest.raises(FileExistsError):
            write_run(tmp_path, run)

    def test_the_writer_output_equals_the_file(self) -> None:
        lines: list[str] = []
        writer = RunWriter(header(), lines.append, clock=Clock())
        writer.emit("run.started")
        writer.emit("cache.hit", stage_id="retrieve")
        assert parse_lines("\n".join(lines)) == writer.run()

    def test_a_tampered_file_is_refused_on_read(self, tmp_path: Path) -> None:
        path = write_run(tmp_path, _full_run().run())
        text = path.read_text(encoding="utf-8").replace('"route":"graphrag"', '"route":"my chest hurts"')
        path.write_text(text, encoding="utf-8")
        with pytest.raises(RunEventError):
            read_run(path)
        runs, refused = load_runs(tmp_path)
        assert runs == [] and refused and refused[0][0] == path.name

    def test_a_malformed_run_id_never_builds_a_path(self, tmp_path: Path) -> None:
        with pytest.raises(RunEventError):
            find_run(tmp_path, "../../etc/passwd")

    def test_run_type(self) -> None:
        assert isinstance(_full_run().run(), Run)
        assert re.match(r"\Arun_[0-9a-f]{32}\Z", _full_run().run().run_id)
