"""P07 Task 1: every gateway call records who served it, and recording can never change or fail the call."""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import groq
import httpx
import pytest

from mao.core import llm
from mao.observability.recorder import RunRecorder, bind
from mao.observability.run_event import is_ident1
from mao.providers import gateway, serving_sink
from mao.providers.llm.base import ProviderResponse
from mao.providers.llm.groq_provider import GroqChatProvider
from mao.providers.registry import ModelRole
from mao.providers.serving import ServingMetadata
from mao.trust.classes import SafeSynthesisContext, TrustClass
from mao.trust.egress.gateway import EgressRefused
from mao.trust.egress.policy import EgressPurpose

TEXT = "SENTINEL_PATIENT_TEXT about Jane Doe"
MESSAGES = [{"role": "user", "content": TEXT}]


def _served(text: str = "SENTINEL_ANSWER", *, truncated: bool = False, **metadata: Any) -> ProviderResponse:
    fields = {"requested_model": "ignored", "returned_model": "served-model", "system_fingerprint": "fp_1",
              "request_id": "req_1", **metadata}
    return ProviderResponse(text=text, input_tokens=11, output_tokens=7, truncated=truncated,
                            serving=ServingMetadata(**fields))


class Scripted:
    """Answers each call with the next reply; an exception instance is raised."""

    name = "fake"

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)

    def complete(self, **kwargs: Any) -> ProviderResponse:
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def stream(self, **kwargs: Any) -> Iterator[str]:
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


class FakeStream:
    """What a provider stream looks like to the gateway: deltas, a late `.serving`, and a close."""

    def __init__(self, *deltas: Any, metadata: ServingMetadata | None = None) -> None:
        self.deltas, self.metadata, self.closed = list(deltas), metadata, 0
        self.serving: ServingMetadata | None = None

    def __iter__(self) -> FakeStream:
        return self

    def __next__(self) -> str:
        self.serving = self.metadata
        if not self.deltas:
            raise StopIteration
        delta = self.deltas.pop(0)
        if isinstance(delta, BaseException):
            raise delta
        return delta

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], list[dict[str, Any]]]]:
    monkeypatch.setenv("MAO_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("MAO_SERVING_RECORDS", raising=False)
    monkeypatch.setattr(serving_sink, "_default_sink", None)

    def read() -> list[dict[str, Any]]:
        serving_sink.default_sink().flush()
        return [json.loads(line) for path in sorted(tmp_path.glob("serving-*.jsonl"))
                for line in path.read_text(encoding="utf-8").splitlines()]

    yield read
    serving_sink.default_sink().flush()
    gateway.reset_provider()


def _complete(*replies: Any) -> gateway.Completion:
    gateway.set_provider(Scripted(*replies))
    return gateway.complete(role=ModelRole.EXTRACTION_FAST, messages=MESSAGES,
                            purpose=EgressPurpose.GENERAL_SYNTHESIS, trust_class=TrustClass.SAFE_DERIVED_TEXT)


def _stream(reply: Any) -> Iterator[str]:
    gateway.set_provider(Scripted(reply))
    return gateway.stream(role=ModelRole.EXTRACTION_FAST, messages=MESSAGES,
                          purpose=EgressPurpose.GENERAL_SYNTHESIS, trust_class=TrustClass.SAFE_DERIVED_TEXT)


class TestComplete:
    def test_one_call_is_one_record_and_one_event(self, records) -> None:
        with bind(RunRecorder()) as recorder:
            done = _complete(_served())
        (event,), (record,) = recorder.events, records()
        assert event.type == "model.called" and recorder.refused == 0
        assert event.attrs["role"] == record["role"] == "EXTRACTION_FAST"
        assert event.attrs["attempt"] == 1 and event.attrs["truncated"] is False
        assert (event.attrs["input_tokens"], event.attrs["output_tokens"]) == (11, 7)
        assert event.attrs["cost_usd"] == pytest.approx(done.estimated_cost_usd)
        assert is_ident1(event.attrs["model"]) and event.attrs["model"] == record["model"]
        assert event.attrs["model"].startswith("model:fake/served-model@fp_1:verified=")
        assert event.stage_id == "model.extraction_fast"           # one latency family per role, not per call
        for key in ("role", "model", "attempt", "latency_ms"):     # the run <-> sidecar join, latency unrounded
            assert event.attrs[key] == record[key]
        assert len(record["call_id"]) == 32
        assert record["outcome"] == "ok" and record["latency_ms"] >= 0 and record["started_at"].endswith("Z")
        # The gateway knows what it asked for; it does not take the provider's word for it.
        assert record["requested_model"] == gateway.model_id_for(ModelRole.EXTRACTION_FAST)
        assert record["model_substituted"] is True

    def test_a_provider_that_reports_nothing_is_recorded_as_unreported(self, records) -> None:
        _complete(ProviderResponse(text="x"))
        (record,) = records()
        assert "returned_model" not in record and "@unreported:" in record["model"]

    def test_the_truncation_retry_records_a_second_call_at_attempt_two(self, records) -> None:
        with bind(RunRecorder()) as recorder:
            _complete(_served("", truncated=True), _served("answer"))
        assert [e.attrs["attempt"] for e in recorder.events] == [1, 2]
        assert [(r["attempt"], r["truncated"]) for r in records()] == [(1, True), (2, False)]
        assert len({r["call_id"] for r in records()}) == 2
        join = [(e.attrs["role"], e.attrs["model"], e.attrs["attempt"], e.attrs["latency_ms"])
                for e in recorder.events]
        assert join == [(r["role"], r["model"], r["attempt"], r["latency_ms"]) for r in records()]
        assert {e.stage_id for e in recorder.events} == {"model.extraction_fast"}

    @pytest.mark.parametrize("fails", [False, True])
    @pytest.mark.parametrize("model_id, recorded_id, recorded_model", [
        ("qwen3:8b", "qwen3:8b", "model:fake/qwen3-8b@unreported:verified="),
        ("local//qwen", "local//qwen", None),            # a token, but no IDENT-1 identity
        ("patient Jane Doe", None, None),                # not even a token
        ("gsk_SENTINEL", None, None),
    ])
    def test_a_requested_id_that_is_not_ident1_never_loses_the_call(
            self, model_id: str, recorded_id: str | None, recorded_model: str | None, fails: bool, records,
            tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        model = dataclasses.replace(gateway.resolve(ModelRole.EXTRACTION_FAST), model_id=model_id)
        monkeypatch.setattr(gateway, "resolve", lambda role: model)
        error = RuntimeError("down")
        with bind(RunRecorder()) as recorder:
            if fails:
                with pytest.raises(RuntimeError) as info:
                    _complete(error)
                assert info.value is error and recorder.events == ()
            else:
                assert _complete(ProviderResponse(text="x", input_tokens=3, output_tokens=2)).text == "x"
                (event,) = recorder.events
                assert recorder.refused == 0 and event.attrs["input_tokens"] == 3
                assert ("model" in event.attrs) is (recorded_model is not None)
        (record,) = records()
        assert record.get("requested_model") == recorded_id
        assert ("model" in record) is (recorded_model is not None)
        assert record["outcome"] == ("error" if fails else "ok")
        assert record.get("error_type") == ("RuntimeError" if fails else None)
        if recorded_model is not None:
            assert record["model"].startswith(recorded_model) and "model_refused" not in record
        else:
            assert record["model_refused"] is True
        if recorded_id is None:
            assert model_id not in "".join(p.read_text(encoding="utf-8") for p in tmp_path.iterdir())

    def test_the_colon_id_is_recorded_through_the_real_role_binding(self, records,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MAO_MODEL_EXTRACTION_FAST", "qwen3:8b")
        gateway.reset_registry()
        try:
            _complete(ProviderResponse(text="x"))
        finally:
            gateway.reset_registry()
        assert records()[0]["model"].startswith("model:fake/qwen3-8b@")

    def test_a_provider_with_an_unrecordable_name_does_not_lose_the_call(self, records,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(Scripted, "name", "a provider")
        _complete(_served())
        assert records()[0]["provider"] == "unknown"

    def test_usage_the_provider_did_not_report_is_omitted_not_zero(self, records) -> None:
        with bind(RunRecorder()) as recorder:
            done = _complete(ProviderResponse(text="x", serving=ServingMetadata("m", usage_reported=False)))
        assert (done.input_tokens, done.output_tokens) == (0, 0)   # the caller's view is unchanged
        (event,), (record,) = recorder.events, records()
        for key in ("input_tokens", "output_tokens", "cost_usd"):
            assert key not in event.attrs and key not in record

    def test_a_failed_call_is_recorded_and_its_exception_is_unchanged(self, records) -> None:
        error = RuntimeError(TEXT)
        with bind(RunRecorder()) as recorder, pytest.raises(RuntimeError) as info:
            _complete(error)
        assert info.value is error and recorder.events == ()
        (record,) = records()
        assert record["outcome"] == "error" and record["error_type"] == "RuntimeError"
        assert "input_tokens" not in record and "truncated" not in record

    def test_a_refused_flow_records_nothing(self, records) -> None:
        gateway.set_provider(Scripted(_served()))
        with bind(RunRecorder()) as recorder, pytest.raises(EgressRefused):
            gateway.complete(role=ModelRole.EXTRACTION_FAST, messages=MESSAGES,
                             purpose=EgressPurpose.GENERAL_SYNTHESIS, trust_class=None)
        assert recorder.events == () and records() == []

    def test_a_refused_value_does_not_lose_the_call(self, records) -> None:
        with bind(RunRecorder()) as recorder:
            done = _complete(_served(request_id="patient Jane Doe", returned_model="gsk_abc"))
        assert done.text == "SENTINEL_ANSWER"
        (record,) = records()
        assert record["metadata_refused"] is True and "request_id" not in record and "returned_model" not in record
        assert record["input_tokens"] == 11 and "@unreported:" in record["model"]
        assert [e.attrs["model"] for e in recorder.events] == [record["model"]]

    @pytest.mark.parametrize("reply", [
        ProviderResponse(text="x", serving="not metadata"),  # type: ignore[arg-type]
        ProviderResponse(text="x", serving=ServingMetadata("m", headers=None)),  # type: ignore[arg-type]
        ProviderResponse(text="x", input_tokens=-1),
    ])
    def test_a_malformed_provider_report_is_still_one_record(self, reply: ProviderResponse, records) -> None:
        assert _complete(reply).text == "x"
        assert len(records()) == 1

    @pytest.mark.parametrize("target", ["mao.providers.serving_sink.record", "mao.providers.gateway.record_event",
                                        "mao.providers.gateway.ServingIdentity.build"])
    def test_a_broken_recorder_cannot_fail_the_request(self, target: str, records,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("recording is broken")

        monkeypatch.setattr(target, boom)
        assert _complete(_served()).text == "SENTINEL_ANSWER"
        assert list(_stream(FakeStream("a", "b"))) == ["a", "b"]
        error = RuntimeError("provider down")
        for failing in (lambda: _complete(error), lambda: _stream(error), lambda: list(_stream(FakeStream("a", error)))):
            with pytest.raises(RuntimeError) as info:
                failing()
            assert info.value is error

    def test_a_credential_in_an_allowlisted_header_is_refused_at_the_seam(self, records, tmp_path: Path) -> None:
        _complete(_served(headers={"x-request-id": "gsk_SENTINEL_CREDENTIAL"}))
        (record,) = records()
        assert record["metadata_refused"] is True and record["headers"] == {}
        assert "gsk_" not in "".join(p.read_text(encoding="utf-8") for p in tmp_path.iterdir())

    @pytest.mark.parametrize("value", ["0", "off", "FALSE", "no"])
    @pytest.mark.parametrize("opt_out, other", [("MAO_RUN_EVENTS", "MAO_SERVING_RECORDS"),
                                                ("MAO_SERVING_RECORDS", "MAO_RUN_EVENTS")])
    def test_either_recording_opt_out_alone_stops_the_sidecar_and_not_the_call(
            self, opt_out: str, other: str, value: str, records, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(opt_out, value)
        monkeypatch.delenv(other, raising=False)
        assert _complete(_served()).text == "SENTINEL_ANSWER"
        assert records() == [] and list(tmp_path.iterdir()) == []
        stats = serving_sink.default_sink().stats
        assert (stats.submitted, stats.written, stats.disabled) == (0, 0, 1)

    def test_no_message_content_and_no_credential_reaches_any_record(self, records, tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROQ_API_KEY", "gsk_SENTINEL_CREDENTIAL")
        with bind(RunRecorder()) as recorder:
            _complete(_served(headers={"x-groq-region": "us", "authorization": "Bearer gsk_SENTINEL_CREDENTIAL"}))
            _complete(_served(system_fingerprint="gsk_SENTINEL_CREDENTIAL"))
            list(_stream(FakeStream("SENTINEL_ANSWER")))
        assert len(records()) == 3
        blob = "".join(p.read_text(encoding="utf-8") for p in tmp_path.iterdir())
        assert len(recorder.events) == 3 and recorder.refused == 0
        blob += json.dumps([dataclasses.asdict(e) for e in recorder.events])
        for fragment in ("SENTINEL", "Jane", "gsk_", "Bearer"):
            assert fragment not in blob


class TestClinicalSynthesis:
    def test_it_is_recorded_like_any_other_call(self, records, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(gateway, "authorise", lambda **kwargs: None)
        context = SafeSynthesisContext.__new__(SafeSynthesisContext)
        monkeypatch.setattr(SafeSynthesisContext, "render", lambda self: TEXT)
        for reply in (_served(), RuntimeError("down")):
            gateway.set_provider(Scripted(reply))
            with bind(RunRecorder()) as recorder:
                try:
                    gateway.synthesise_clinical(system_prompt="SENTINEL_PROMPT", context=context)
                except RuntimeError:
                    assert recorder.events == ()
        assert [(r["role"], r["outcome"]) for r in records()] == [("CLINICAL_SYNTHESIS", "ok"),
                                                                  ("CLINICAL_SYNTHESIS", "error")]
        assert "SENTINEL" not in json.dumps(records())


class TestStream:
    META = ServingMetadata("ignored", returned_model="served-model", request_id="req_s")

    def test_a_finished_stream_is_recorded_once_without_token_counts(self, records) -> None:
        with bind(RunRecorder()) as recorder:
            deltas = _stream(FakeStream("a", "b", metadata=self.META))
            assert records() == []                                    # nothing until iteration ends
            assert list(deltas) == ["a", "b"] and list(deltas) == []
        (event,), (record,) = recorder.events, records()
        assert record["outcome"] == "ok" and record["returned_model"] == "served-model"
        for key in ("input_tokens", "output_tokens", "truncated", "cost_usd"):
            assert key not in record and key not in event.attrs

    def test_a_stream_closed_early_is_recorded_once_and_closes_the_provider_stream(self, records) -> None:
        inner = FakeStream("a", "b", metadata=self.META)
        deltas = _stream(inner)
        assert next(deltas) == "a"
        deltas.close()  # type: ignore[attr-defined]
        deltas.close()  # type: ignore[attr-defined]
        assert inner.closed == 1 and [r["outcome"] for r in records()] == ["closed"]

    def test_a_stream_that_fails_is_recorded_and_raises_its_own_exception(self, records) -> None:
        error = RuntimeError(TEXT)
        with bind(RunRecorder()) as recorder, pytest.raises(RuntimeError) as info:
            list(_stream(FakeStream("a", error)))
        assert info.value is error and recorder.events == ()
        assert [(r["outcome"], r["error_type"]) for r in records()] == [("error", "RuntimeError")]

    def test_a_stream_that_cannot_start_is_recorded(self, records) -> None:
        with pytest.raises(RuntimeError):
            _stream(RuntimeError("down"))
        assert [r["outcome"] for r in records()] == ["error"]

    def test_a_plain_iterator_is_enough(self, records) -> None:
        assert list(_stream(iter(["a", "b"]))) == ["a", "b"]
        assert "@unreported:" in records()[0]["model"]

    def test_authorisation_is_eager(self, records) -> None:
        gateway.set_provider(Scripted(FakeStream("a")))
        with pytest.raises(EgressRefused):
            gateway.stream(role=ModelRole.EXTRACTION_FAST, messages=MESSAGES,
                           purpose=EgressPurpose.GENERAL_SYNTHESIS, trust_class=None)
        assert records() == []


def _completion_body(**overrides: Any) -> dict[str, Any]:
    return {"id": "chatcmpl-1", "object": "chat.completion", "created": 1765152000, "model": "served-model",
            "system_fingerprint": "fp_x", "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "hello"}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55}, **overrides}


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> Callable[[httpx.Response], None]:
    """A real Groq SDK client over an in-process transport."""

    def install(response: httpx.Response) -> None:
        client = groq.Groq(api_key="dummy-not-a-key", max_retries=0, http_client=httpx.Client(
            transport=httpx.MockTransport(lambda request: response)))
        monkeypatch.setattr(llm, "_groq_client", client)

    return install


class TestTheGroqProvider:
    ARGS: dict[str, Any] = {"model_id": "asked", "messages": MESSAGES, "temperature": 0.0, "max_tokens": 5}

    def test_the_sdk_response_is_reported_with_allowlisted_headers_only(self, sdk) -> None:
        sdk(httpx.Response(200, json=_completion_body(), headers={
            "x-request-id": "req_9", "X-Groq-Region": "us", "set-cookie": "a=b", "cf-ray": "zz"}))
        out = GroqChatProvider().complete(**self.ARGS)
        assert (out.text, out.input_tokens, out.output_tokens, out.truncated) == ("hello", 50, 5, False)
        assert out.serving == ServingMetadata(
            requested_model="asked", returned_model="served-model", system_fingerprint="fp_x",
            request_id="chatcmpl-1", headers={"x-request-id": "req_9", "x-groq-region": "us"},
            created_at="2025-12-08T00:00:00Z")

    def test_an_sdk_fake_without_raw_responses_or_serving_fields_still_answers(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = SimpleNamespace(usage=None, id=7, model=None, choices=[
            SimpleNamespace(message=SimpleNamespace(content="hi"), finish_reason="length")])
        completions = SimpleNamespace(create=lambda **kwargs: response)
        monkeypatch.setattr(llm, "_groq_client", SimpleNamespace(chat=SimpleNamespace(completions=completions)))
        out = GroqChatProvider().complete(**self.ARGS)
        assert out.text == "hi" and out.truncated is True and (out.input_tokens, out.output_tokens) == (0, 0)
        assert out.serving == ServingMetadata(requested_model="asked", usage_reported=False)

    @pytest.mark.parametrize("usage, reported", [
        (None, False), (SimpleNamespace(prompt_tokens=None, completion_tokens=5), False),
        (SimpleNamespace(prompt_tokens=3, completion_tokens=0), True)])
    def test_usage_counts_as_reported_only_when_both_counts_arrived(self, usage: Any, reported: bool,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
        response = SimpleNamespace(usage=usage, choices=[
            SimpleNamespace(message=SimpleNamespace(content="hi"), finish_reason="stop")])
        completions = SimpleNamespace(create=lambda **kwargs: response)
        monkeypatch.setattr(llm, "_groq_client", SimpleNamespace(chat=SimpleNamespace(completions=completions)))
        out = GroqChatProvider().complete(**self.ARGS)
        assert out.serving is not None and out.serving.usage_reported is reported

    def test_an_interceptor_installed_after_the_first_call_still_sees_the_next_one(
            self, sdk, monkeypatch: pytest.MonkeyPatch) -> None:
        """The SDK caches its raw wrapper, bound to the `create` of that moment. The privacy probes patch later."""
        from groq.resources.chat.completions import Completions

        sdk(httpx.Response(200, json=_completion_body()))
        llm.chat_with_usage(MESSAGES, model="asked")
        seen: list[Any] = []

        def intercept(self: Any, **kwargs: Any) -> SimpleNamespace:
            seen.append(kwargs["messages"])
            return SimpleNamespace(usage=None, choices=[
                SimpleNamespace(message=SimpleNamespace(content="intercepted"), finish_reason="stop")])

        monkeypatch.setattr(Completions, "create", intercept)
        assert llm.chat_with_usage(MESSAGES, model="asked")[0] == "intercepted" and seen == [MESSAGES]

    def test_chat_with_usage_keeps_its_four_values(self, sdk) -> None:
        sdk(httpx.Response(200, json=_completion_body()))
        assert llm.chat_with_usage(MESSAGES, model="asked") == ("hello", 50, 5, False)

    def test_a_streamed_answer_reports_who_served_it_from_its_first_chunk(self, sdk) -> None:
        chunks = [{"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1765152000,
                   "model": "served-model", "system_fingerprint": "fp_x", "x_groq": {"id": "req_s"},
                   "choices": [{"index": 0, "delta": {"content": word}, "finish_reason": None}]}
                  for word in ("", "a", "b")]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        sdk(httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"}))
        deltas = GroqChatProvider().stream(**self.ARGS)
        assert deltas.serving is None  # type: ignore[attr-defined]
        assert list(deltas) == ["a", "b"]
        assert deltas.serving == ServingMetadata(  # type: ignore[attr-defined]
            requested_model="asked", returned_model="served-model", system_fingerprint="fp_x", request_id="req_s",
            created_at="2025-12-08T00:00:00Z")

    def test_a_bare_chunk_streams_and_reports_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="a"))])
        completions = SimpleNamespace(create=lambda **kwargs: iter([chunk]))
        monkeypatch.setattr(llm, "_groq_client", SimpleNamespace(chat=SimpleNamespace(completions=completions)))
        deltas = GroqChatProvider().stream(**self.ARGS)
        assert list(deltas) == ["a"]
        assert deltas.serving == ServingMetadata(requested_model="asked")  # type: ignore[attr-defined]
        assert list(llm.chat_stream(MESSAGES, model="asked")) == ["a"]

    def test_exactly_one_langsmith_span_is_made_on_either_path(self) -> None:
        """Read from the source: tracing is bound at import, from the environment."""
        import ast
        import inspect

        functions = {node.name: node for node in ast.parse(inspect.getsource(llm)).body
                     if isinstance(node, ast.FunctionDef)}
        traced = {name for name, node in functions.items() if node.decorator_list}
        assert {"chat_with_usage", "chat_with_serving"} & traced == {"chat_with_serving"}


def test_nothing_in_the_provider_layer_imports_the_evaluation_lab() -> None:
    for path in (Path(gateway.__file__).parent).rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "import mao.evallab" not in source and "from mao.evallab" not in source
