"""P07 Task 1: which model actually served a call, recorded per provider attempt.

The record is content-free by construction (tests/providers/test_serving_privacy.py); here it is complete and
honest: substitution is visible, an unreported model is not claimed as verified, and nothing is a fake zero.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from mao.observability.run_event import is_ident1
from mao.providers import serving_sink
from mao.providers.serving import SCHEMA_ID, ServingIdentity, ServingMetadata, ServingRefused, model_ident1
from mao.providers.serving_sink import SERVING_ENABLED_ENV, ServingSink


def _identity(metadata: ServingMetadata | None = None, **overrides: Any) -> ServingIdentity:
    fields: dict[str, Any] = {
        "role": "EXTRACTION_FAST", "provider": "groq",
        "metadata": metadata or ServingMetadata(requested_model="qwen/qwen3.8-27b", returned_model="qwen/qwen3.8-27b"),
        "latency_ms": 412.0, "input_tokens": 50, "output_tokens": 5, "attempt": 1, "truncated": False,
        "observed_date": "2026-12-08",
    }
    return ServingIdentity.build(**{**fields, **overrides})


class TestTheRecord:
    def test_a_returned_model_that_differs_from_the_requested_one_is_recorded_separately(self) -> None:
        record = _identity(ServingMetadata(
            requested_model="qwen/qwen3.8-27b", returned_model="qwen/qwen3.8-27b-0125",
            system_fingerprint="fp_abc123", request_id="req_01HZZ")).as_record()
        assert record["schema"] == SCHEMA_ID
        assert record["requested_model"] == "qwen/qwen3.8-27b"
        assert record["returned_model"] == "qwen/qwen3.8-27b-0125"
        assert record["model_substituted"] is True
        assert record["model"] == "model:groq/qwen/qwen3.8-27b-0125@fp_abc123:verified=2026-12-08"
        assert record["request_id"] == "req_01HZZ" and record["outcome"] == "ok"

    def test_an_unsubstituted_model_says_so(self) -> None:
        assert _identity().as_record()["model_substituted"] is False

    def test_an_absent_fingerprint_still_yields_a_pinned_identity(self) -> None:
        model = _identity().as_record()["model"]
        assert model.endswith("@provider-live:verified=2026-12-08") and is_ident1(model)

    def test_a_model_the_provider_did_not_report_is_not_claimed(self) -> None:
        record = _identity(ServingMetadata(requested_model="m", system_fingerprint="fp_1")).as_record()
        assert "returned_model" not in record and "model_substituted" not in record
        assert record["model"] == "model:groq/m@unreported:verified=2026-12-08"

    def test_unknown_values_are_omitted_rather_than_recorded_as_zero_or_empty(self) -> None:
        record = _identity(ServingMetadata(requested_model="m"), input_tokens=None, output_tokens=None,
                           truncated=None).as_record()
        for key in ("input_tokens", "output_tokens", "truncated", "request_id", "system_fingerprint", "created_at",
                    "error_type", "call_id", "started_at", "metadata_refused"):
            assert key not in record

    def test_the_call_fields_are_carried(self) -> None:
        record = _identity(outcome="error", error_type="RateLimitError", call_id="ab" * 16,
                           started_at="2026-12-08T00:00:00.000000Z").as_record()
        assert record["outcome"] == "error" and record["error_type"] == "RateLimitError"
        assert record["call_id"] == "ab" * 16 and record["started_at"] == "2026-12-08T00:00:00.000000Z"

    @pytest.mark.parametrize("field, value", [
        ("latency_ms", -1.0), ("latency_ms", float("nan")), ("latency_ms", float("inf")), ("input_tokens", -1),
        ("output_tokens", True), ("attempt", "1"), ("truncated", 1), ("outcome", "maybe"),
        ("observed_date", "../../evil"), ("observed_date", "2026-12-08\n"), ("role", "a role"), ("provider", ""),
    ])
    def test_a_malformed_field_is_refused(self, field: str, value: object) -> None:
        with pytest.raises(ServingRefused):
            _identity(**{field: value}).as_record()


def test_the_identity_string_refuses_a_model_that_is_not_ident1() -> None:
    with pytest.raises(ServingRefused):
        model_ident1("groq", "patient Jane Doe", fingerprint="fp", observed_date="2026-12-08")


class TestTheSink:
    def test_a_submitted_identity_is_one_json_line_in_the_file_of_its_day(self, tmp_path: Path) -> None:
        sink = ServingSink(tmp_path)
        assert sink.submit(_identity(call_id="ab" * 16)) and sink.submit(_identity(call_id="cd" * 16))
        sink.flush()
        assert [p.name for p in tmp_path.iterdir()] == ["serving-2026-12-08.jsonl"]
        lines = (tmp_path / "serving-2026-12-08.jsonl").read_bytes().decode("utf-8").splitlines()
        assert [json.loads(line)["call_id"] for line in lines] == ["ab" * 16, "cd" * 16]
        assert json.loads(lines[0]) == _identity(call_id="ab" * 16).as_record()
        assert sink.stats.submitted == sink.stats.written == 2

    def test_the_default_location_is_the_run_directory(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MAO_RUN_DIR", str(tmp_path / "runs"))
        sink = ServingSink()
        sink.submit(_identity())
        sink.flush()
        assert (tmp_path / "runs" / "serving-2026-12-08.jsonl").is_file()

    @pytest.mark.parametrize("value", ["0", "off", "FALSE", "no"])
    def test_a_disabled_sink_writes_nothing(self, value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(SERVING_ENABLED_ENV, value)
        sink = ServingSink(tmp_path)
        assert sink.submit(_identity()) is False
        sink.flush()
        assert list(tmp_path.iterdir()) == [] and sink.stats.as_dict() == {
            "submitted": 0, "written": 0, "dropped_full": 0, "disabled": 1, "failed_build": 0, "failed_write": 0}

    def test_a_full_queue_drops_without_blocking_or_raising(self, tmp_path: Path) -> None:
        busy, release = threading.Event(), threading.Event()

        def stuck(directory: Path, record: dict[str, Any]) -> None:
            busy.set()
            release.wait(10)

        sink = ServingSink(tmp_path, max_pending=1, writer=stuck)
        assert sink.submit(_identity())
        assert busy.wait(10)                      # the writer holds the first record, so the queue is empty again
        assert sink.submit(_identity())
        assert sink.submit(_identity()) is False
        release.set()
        sink.flush()
        assert sink.stats.dropped_full == 1 and sink.stats.written == 2

    def test_a_record_that_refuses_to_serialise_is_counted(self, tmp_path: Path) -> None:
        sink = ServingSink(tmp_path)
        assert sink.submit(_identity(role="free text here")) is False
        sink.flush()
        assert sink.stats.failed_build == 1 and list(tmp_path.iterdir()) == []

    def test_a_write_failure_is_counted_and_the_writer_survives_it(self, tmp_path: Path) -> None:
        blocked = tmp_path / "file"
        blocked.write_text("", encoding="utf-8")
        sink = ServingSink(blocked)
        assert sink.submit(_identity()) and sink.submit(_identity())
        sink.flush()
        assert sink.stats.failed_write == 2

    def test_a_collector_sees_only_the_records_of_its_own_context(self) -> None:
        with serving_sink.collecting() as mine:
            serving_sink.record(_identity())
            other = threading.Thread(target=lambda: serving_sink.record(_identity(attempt=2)))
            other.start()
            other.join()
        serving_sink.record(_identity(attempt=3))
        assert [identity.attempt for identity in mine] == [1]

    def test_recording_never_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom() -> ServingSink:
            raise RuntimeError("no sink")

        monkeypatch.setattr(serving_sink, "default_sink", boom)
        assert serving_sink.record(_identity()) is False
