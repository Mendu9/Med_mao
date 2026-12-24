"""Hosted capture at the transport (protocol 1.2.8: Usage capture, Durable capture; tests (b), (g))."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import groq
import httpx
import pytest

from scripts.w8_repro.capture import (
    CaptureContext,
    CapturingTransport,
    DurableLog,
    FailureSink,
    failure_capturing_caller,
    install_capturing_client,
)
from scripts.w8_repro.failures import CaptureClosed, CaptureUnflushable, CeilingRefused, FailureKind, classify_hosted

SECRET_PROMPT = "patient Jane Doe has chest pain"
_OK = {"id": "chatcmpl-1", "model": "openai/gpt-oss-20b", "system_fingerprint": "fp_a",
       "choices": [{"index": 0, "message": {"role": "assistant", "content": "clinical"}, "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107}, "object": "chat.completion",
       "created": 1}


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def _client(transport: httpx.BaseTransport, max_retries: int = 2) -> groq.Groq:
    return groq.Groq(api_key="test-key", max_retries=max_retries, http_client=httpx.Client(transport=transport))


def _call(client: groq.Groq) -> Any:
    return client.chat.completions.create(model="openai/gpt-oss-20b", max_tokens=800,
                                          messages=[{"role": "user", "content": SECRET_PROMPT}])


class TestDurability:
    def test_attempt_flushed_before_send_and_outcome_before_return(self, tmp_path: Path) -> None:
        log_path = tmp_path / "capture.jsonl"
        seen_at_send: list[list[dict[str, Any]]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_at_send.append(_rows(log_path))
            return httpx.Response(200, json=_OK)

        ctx = CaptureContext(unit="cell:ROUTE:SLM_HOSTED_OSS20B:held_out", item_id="RT-1")
        capture = CapturingTransport(httpx.MockTransport(handler), DurableLog(log_path), ctx)
        resp = _call(_client(capture))
        assert resp.choices[0].message.content == "clinical"           # pass-through
        assert [r["record"] for r in seen_at_send[0]] == ["attempt"]    # durable before the send
        rows = _rows(log_path)
        assert [r["record"] for r in rows] == ["attempt", "outcome"]
        out = rows[1]
        assert (out["id"], out["model"], out["system_fingerprint"]) == ("chatcmpl-1", "openai/gpt-oss-20b", "fp_a")
        assert out["usage"] == {"prompt_tokens": 100, "completion_tokens": 7}
        assert rows[0]["request_max_tokens"] == 800 and rows[0]["item_id"] == "RT-1"

    def test_every_sdk_retry_is_a_recorded_attempt(self, tmp_path: Path) -> None:
        calls = [0]

        def handler(request: httpx.Request) -> httpx.Response:
            calls[0] += 1
            return httpx.Response(503, json={"error": {"type": "server_error", "code": "x"}}) if calls[0] < 3 \
                else httpx.Response(200, json=_OK)

        log = tmp_path / "c.jsonl"
        capture = CapturingTransport(httpx.MockTransport(handler), DurableLog(log), CaptureContext("u", "i"))
        _call(_client(capture, max_retries=2))
        rows = _rows(log)
        assert [r["record"] for r in rows] == ["attempt", "outcome"] * 3
        assert [r.get("status") for r in rows if r["record"] == "outcome"] == [503, 503, 200]

    def test_an_exception_outcome_is_flushed_before_it_propagates(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down", request=request)

        log = tmp_path / "c.jsonl"
        capture = CapturingTransport(httpx.MockTransport(handler), DurableLog(log), CaptureContext("u", "i"))
        with pytest.raises(groq.APIConnectionError) as info:
            _call(_client(capture, max_retries=0))
        rows = _rows(log)
        assert rows[-1]["record"] == "outcome" and rows[-1]["exception"]["class"].endswith("ConnectError")
        assert classify_hosted(info.value) is FailureKind.TRANSPORT

    def test_unflushable_attempt_record_means_nothing_is_sent(self, tmp_path: Path, monkeypatch) -> None:
        sent = [0]

        def handler(request: httpx.Request) -> httpx.Response:
            sent[0] += 1
            return httpx.Response(200, json=_OK)

        log = DurableLog(tmp_path / "c.jsonl")
        monkeypatch.setattr(log, "append", lambda record: (_ for _ in ()).throw(CaptureUnflushable("disk")))
        capture = CapturingTransport(httpx.MockTransport(handler), log, CaptureContext("u", "i"))
        with pytest.raises(groq.APIConnectionError) as info:
            _call(_client(capture, max_retries=2))
        assert sent[0] == 0
        assert classify_hosted(info.value) is FailureKind.LEDGER_DISCREPANCY

    def test_unflushable_outcome_returns_the_response_and_closes_the_capture(self, tmp_path: Path) -> None:
        sent = [0]

        def handler(request: httpx.Request) -> httpx.Response:
            sent[0] += 1
            return httpx.Response(200, json=_OK)

        class FlakyLog(DurableLog):
            def append(self, record: dict[str, Any]) -> None:
                if record["record"] == "outcome":
                    raise CaptureUnflushable("disk full")
                super().append(record)

        capture = CapturingTransport(httpx.MockTransport(handler), FlakyLog(tmp_path / "c.jsonl"),
                                     CaptureContext("u", "i"))
        client = _client(capture, max_retries=2)
        assert _call(client).choices[0].message.content == "clinical"  # returned unchanged
        assert capture.closed
        with pytest.raises(groq.APIConnectionError) as info:
            _call(client)                                           # every later attempt is refused
        assert sent[0] == 1
        assert isinstance(info.value.__cause__, CaptureClosed)


class TestCeilingRefusal:
    def test_a_refusal_sends_and_charges_nothing(self, tmp_path: Path) -> None:
        sent = [0]

        def handler(request: httpx.Request) -> httpx.Response:
            sent[0] += 1
            return httpx.Response(200, json=_OK)

        def ceiling(ctx: CaptureContext, max_tokens: int | None) -> None:
            raise CeilingRefused("would exceed")

        log = tmp_path / "c.jsonl"
        capture = CapturingTransport(httpx.MockTransport(handler), DurableLog(log), CaptureContext("u", "i"),
                                     ceiling)
        with pytest.raises(groq.APIConnectionError) as info:
            _call(_client(capture))
        assert sent[0] == 0 and not log.exists()
        assert classify_hosted(info.value) is FailureKind.CEILING


class TestContentFree:
    def test_no_prompt_header_or_body_is_persisted(self, tmp_path: Path) -> None:
        log = tmp_path / "c.jsonl"
        body = dict(_OK, choices=[{"index": 0, "message": {"role": "assistant", "content": "secret answer text"},
                                   "finish_reason": "stop"}])
        capture = CapturingTransport(httpx.MockTransport(lambda r: httpx.Response(200, json=body)),
                                     DurableLog(log), CaptureContext("u", "i"))
        _call(_client(capture))
        text = log.read_text(encoding="utf-8")
        for forbidden in ("Jane", "chest pain", "test-key", "Bearer", "authorization", "secret answer text"):
            assert forbidden.lower() not in text.lower()


class TestInstallation:
    def test_capturing_client_keeps_reference_settings_and_is_restored(self, tmp_path: Path, monkeypatch) -> None:
        import mao.core.llm as llm

        reference = groq.Groq(api_key="test-key")
        monkeypatch.setattr(llm, "_groq_client", reference)
        with install_capturing_client(lambda inner: CapturingTransport(inner, DurableLog(tmp_path / "c.jsonl"),
                                                                       CaptureContext())) as (capture, settings):
            installed = llm._groq_client
            assert installed is not reference
            assert (installed.timeout, installed.max_retries, str(installed.base_url)) == (
                reference.timeout, reference.max_retries, str(reference.base_url))
            assert settings.max_retries == reference.max_retries
        assert llm._groq_client is reference


class TestFailureCapturingCaller:
    def test_pass_through_and_same_exception_object(self) -> None:
        sink = FailureSink()
        good = failure_capturing_caller(lambda m, t: ("x", 1, 2, False, 0.0, 1), sink, lambda: "i1")
        assert good([], 5) == ("x", 1, 2, False, 0.0, 1) and sink.records == []
        error = groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))

        def bad(messages: list[dict], max_tokens: int) -> Any:
            raise error

        wrapped = failure_capturing_caller(bad, sink, lambda: "i2")
        with pytest.raises(groq.APIConnectionError) as info:
            wrapped([], 5)
        assert info.value is error
        assert sink.records[0]["item_id"] == "i2" and "message_sha256" in sink.records[0]["exception"]


def test_an_unflushable_attempt_record_closes_the_capture_so_no_sdk_retry_slips_through(tmp_path: Path) -> None:
    sent = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        sent[0] += 1
        return httpx.Response(200, json=_OK)

    fail_once = [True]

    class OnceUnflushable(DurableLog):
        def append(self, record: dict[str, Any]) -> None:
            if fail_once[0]:
                fail_once[0] = False
                raise CaptureUnflushable("disk")
            super().append(record)

    capture = CapturingTransport(httpx.MockTransport(handler), OnceUnflushable(tmp_path / "c.jsonl"),
                                 CaptureContext("u", "i"))
    with pytest.raises(groq.APIConnectionError) as info:
        _call(_client(capture, max_retries=2))
    assert sent[0] == 0 and capture.closed
    assert classify_hosted(info.value) is FailureKind.LEDGER_DISCREPANCY


def test_outcomes_reach_the_accounting_callback_as_they_happen(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    capture = CapturingTransport(httpx.MockTransport(lambda r: httpx.Response(200, json=_OK)),
                                 DurableLog(tmp_path / "c.jsonl"), CaptureContext("u", "i"), on_outcome=seen.append)
    _call(_client(capture))
    assert seen and seen[0]["usage"] == {"prompt_tokens": 100, "completion_tokens": 7}
