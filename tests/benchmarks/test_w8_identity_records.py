"""W8 / M80: IDENT-1 identities and the RE-1 / EXP-1 data-level conformance (MAO-P2-GD@1.0.0)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mao.benchmarks.static_router import records
from mao.benchmarks.static_router.identity import (
    IdentityError,
    format_component,
    format_dataset,
    format_experiment,
    format_model,
    format_run,
    is_identity,
    kind_of,
    parse_model,
)

HEX40 = "87179e5c1f455ef22e6223592d2d61351b525bfc"
SHA64 = "435b668f634a27e2e23facb957a560d4ad957c79eaf54aeafacfa9063a770811"


class TestIdent1:
    @pytest.mark.parametrize("provider,model_id,revision", [
        ("hf-local", "openbmb/MiniCPM5-1B", HEX40),
        ("groq", "openai/gpt-oss-120b", "groq-live:verified=2026-09-27"),
        ("groq", "qwen/qwen3.8-27b", "groq-live:verified=2026-09-27"),
    ])
    def test_model_round_trip(self, provider: str, model_id: str, revision: str) -> None:
        text = format_model(provider, model_id, revision)
        parsed = parse_model(text)
        assert (parsed.provider, parsed.model_id, parsed.revision) == (provider, model_id, revision)
        assert parsed.format() == text
        assert kind_of(text) == "model"

    @pytest.mark.parametrize("revision", ["", "main", "latest", "v1", HEX40[:12], "groq-live"])
    def test_a_floating_model_name_is_refused(self, revision: str) -> None:
        with pytest.raises(IdentityError, match="floating"):
            format_model("hf-local", "openbmb/MiniCPM5-1B", revision)

    @pytest.mark.parametrize("text", [
        "model:groq/openai/gpt-oss-120b",
        "model:hf-local/openbmb/MiniCPM5-1B@main",
        "openbmb/MiniCPM5-1B",
    ])
    def test_a_floating_string_is_not_an_identity(self, text: str) -> None:
        assert not is_identity(text)
        with pytest.raises(IdentityError):
            parse_model(text)

    def test_other_kinds(self) -> None:
        assert kind_of(format_component("router", "w8-route-rule", "1.0.0", SHA64)) == "component"
        assert kind_of(format_dataset("w7s1-evalset", "1.0.0", SHA64, "held_out")) == "dataset"
        assert kind_of(format_experiment("static_router", "w8-route", 1)) == "experiment"
        assert kind_of(format_run("run_" + "a" * 32)) == "run"
        assert format_component("package", "mao-retrieval", "1.0.0", "b00a8ef71ab0" + "0" * 52) == \
            "component:package/mao-retrieval@1.0.0#b00a8ef71ab0"

    def test_a_dataset_without_its_full_digest_is_refused(self) -> None:
        with pytest.raises(IdentityError):
            format_dataset("w7s1-evalset", "1.0.0", SHA64[:12])


def _header(**overrides: object) -> dict:
    header = {
        "schema": records.RE1_SCHEMA, "run_id": "run_" + "0" * 32, "kind": "benchmark", "workflow": "router_bench",
        "started_at": "2026-09-27T00:00:00Z", "code": {"git_sha": "e" * 40, "dirty": False},
        "environment": {"device": "cpu", "omp_num_threads": "unset", "torch_num_threads": 6, "python": "3.10.0",
                        "platform": "win32", "host_class": "dev"},
        "identities": {"model": format_model("hf-local", "openbmb/MiniCPM5-1B", HEX40)},
    }
    header.update(overrides)
    return header


class TestRe1Writer:
    def test_the_writer_refuses_free_text(self, tmp_path: Path) -> None:
        writer = records.RunWriter(tmp_path / "r.jsonl", _header())
        with pytest.raises(records.FreeTextRefused):
            writer.emit("route.selected", {"route": "What does APOE4 do in the brain?"})
        with pytest.raises(records.FreeTextRefused):
            writer.emit("rewrite.produced", {"rewrite_kind": "slm", "text": "tau tangles amyloid"})
        with pytest.raises(records.FreeTextRefused):
            writer.emit("evidence.selected", {"sources": ["a passage with spaces"]})
        # nothing was written beyond the header
        assert len((tmp_path / "r.jsonl").read_text(encoding="utf-8").splitlines()) == 1

    def test_tokens_and_identities_are_written_canonically(self, tmp_path: Path) -> None:
        path = tmp_path / "r.jsonl"
        writer = records.RunWriter(path, _header())
        writer.emit("run.started", {"role": "ROUTE"})
        writer.emit("model.called", {"role": "ROUTE", "model": format_model("hf-local", "openbmb/MiniCPM5-1B", HEX40),
                                     "input_tokens": 10, "output_tokens": 2, "cost_usd": 0.0, "structured_ok": True,
                                     "truncated": False, "attempt": 1, "item_id": "RA-001"}, stage_id="route")
        writer.emit("run.completed", {"terminal_state": "SUCCEEDED"})
        header = records.validate_run_file(path)
        assert header["run_id"] == "run_" + "0" * 32
        lines = path.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["seq"] for line in lines[1:]] == [1, 2, 3]
        with pytest.raises(records.ConformanceError):
            writer.emit("run.started", {})  # terminated

    def test_closed_vocabulary_and_required_header_fields(self, tmp_path: Path) -> None:
        writer = records.RunWriter(tmp_path / "r.jsonl", _header())
        with pytest.raises(records.ConformanceError):
            writer.emit("model.invented", {})
        for field in records.HEADER_REQUIRED:
            bad = _header()
            del bad[field]
            with pytest.raises(records.ConformanceError):
                records.RunWriter(tmp_path / f"{field}.jsonl", bad)
        with pytest.raises(records.ConformanceError):
            records.RunWriter(tmp_path / "x.jsonl", _header(identities={"model": "openbmb/MiniCPM5-1B"}))

    def test_a_run_file_is_append_only(self, tmp_path: Path) -> None:
        records.RunWriter(tmp_path / "r.jsonl", _header())
        with pytest.raises(records.ConformanceError):
            records.RunWriter(tmp_path / "r.jsonl", _header())

    def test_the_frozen_field_lists(self) -> None:
        assert records.HEADER_REQUIRED == ("schema", "run_id", "kind", "workflow", "started_at", "code",
                                           "environment", "identities")
        assert records.EVENT_REQUIRED == ("run_id", "seq", "ts", "type")
        assert len(records.EVENT_TYPES) == 22


def _experiment(**overrides: object) -> dict:
    body = {
        "experiment_id": format_experiment("static_router", "w8-route", 1), "arena": "static_router",
        "question": "best static router", "dataset": format_dataset("w8-route-gold", "1.0.0", SHA64, "held_out"),
        "candidates": [format_model("groq", "qwen/qwen3.8-27b", "groq-live:verified=2026-09-27")],
        "manifests": {}, "code_sha": "e" * 40, "environment": {}, "metrics": {}, "latency_resources_cost": {},
        "decision": "HOLD", "rationale": "r", "limitations": [], "residual_destination": "join",
        "run_refs": [format_run("run_" + "0" * 32)], "selection_rule_declared_at": "e" * 40,
    }
    body.update(overrides)
    return body


class TestExp1:
    def test_a_conformant_record_is_written(self, tmp_path: Path) -> None:
        records.write_experiment(tmp_path / "e.json", _experiment())
        assert json.loads((tmp_path / "e.json").read_text(encoding="utf-8"))["schema"] == records.EXP1_SCHEMA

    @pytest.mark.parametrize("field", records.EXP1_REQUIRED)
    def test_every_required_field_is_required(self, tmp_path: Path, field: str) -> None:
        body = _experiment()
        del body[field]
        with pytest.raises(records.ConformanceError):
            records.write_experiment(tmp_path / "e.json", body)

    def test_decision_vocabulary_split_and_identities(self, tmp_path: Path) -> None:
        with pytest.raises(records.ConformanceError):
            records.write_experiment(tmp_path / "e.json", _experiment(decision="MAYBE"))
        with pytest.raises(records.ConformanceError):
            records.write_experiment(tmp_path / "e.json",
                                     _experiment(dataset=format_dataset("w8-route-gold", "1.0.0", SHA64)))
        with pytest.raises(records.ConformanceError):
            records.write_experiment(tmp_path / "e.json", _experiment(candidates=["qwen/qwen3.8-27b"]))
        with pytest.raises(records.ConformanceError):
            records.write_experiment(tmp_path / "e.json", _experiment(run_refs=["run_" + "0" * 32]))
