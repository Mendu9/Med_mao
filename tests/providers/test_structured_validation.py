"""P07 Task 2: a model reply is validated against a schema, retried a bounded number of times, and fails closed."""
from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, field_validator

from mao.agents import domain_classifier as dc
from mao.domains import DOMAIN_LABELS, STROKE, UNSCOPED
from mao.observability.recorder import RunRecorder, bind
from mao.providers import gateway, serving_sink
from mao.providers.llm.base import ProviderResponse
from mao.providers.registry import ModelRole
from mao.providers.structured import (
    DEFAULT_MAX_ATTEMPTS,
    StructuredRefused,
    complete_validated,
    parse_validated,
)
from mao.trust.classes import TrustClass
from mao.trust.egress.gateway import EgressRefused
from mao.trust.egress.policy import EgressPurpose

SENTINEL = "SENTINEL_REPLY"
MESSAGES = [{"role": "user", "content": "a safe derived question"}]


class Label(BaseModel):
    label: str

    @field_validator("label")
    @classmethod
    def _known(cls, value: str) -> str:
        if value not in {"alpha", "beta"}:
            raise ValueError(f"unknown {value}")
        return value


class Pair(BaseModel):
    left: str
    right: int


class Scripted:
    name = "fake"

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls = 0

    def complete(self, **kwargs: Any) -> ProviderResponse:
        self.calls += 1
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply if isinstance(reply, ProviderResponse) else ProviderResponse(text=reply)


@pytest.fixture
def records(tmp_path: Path) -> Any:
    def read() -> list[dict[str, Any]]:
        serving_sink.default_sink().flush()
        return [json.loads(line) for path in sorted(tmp_path.glob("serving-*.jsonl"))
                for line in path.read_text(encoding="utf-8").splitlines()]

    return read


@pytest.fixture(autouse=True)
def _sink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("MAO_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("MAO_SERVING_RECORDS", raising=False)
    monkeypatch.setattr(serving_sink, "_default_sink", None)
    yield
    serving_sink.default_sink().flush()
    gateway.reset_provider()


def _provider(*replies: Any) -> Scripted:
    provider = Scripted(*replies)
    gateway.set_provider(provider)
    return provider


def _run(**overrides: Any) -> BaseModel:
    arguments: dict[str, Any] = dict(
        schema=Label, role=ModelRole.EXTRACTION_FAST, messages=MESSAGES,
        purpose=EgressPurpose.GENERAL_SYNTHESIS, trust_class=TrustClass.SAFE_DERIVED_TEXT)
    arguments.update(overrides)
    return complete_validated(**arguments)


def _called(recorder: RunRecorder) -> list[Any]:
    return [e.attrs["structured_ok"] for e in recorder.events if e.type == "model.called"]


class TestParse:
    def test_a_bare_scalar_is_admitted_for_a_one_field_schema(self) -> None:
        assert parse_validated(schema=Label, text="  alpha\n").label == "alpha"

    def test_a_json_object_and_a_fenced_object_are_parsed(self) -> None:
        assert parse_validated(schema=Label, text='{"label": "beta"}').label == "beta"
        assert parse_validated(schema=Label, text='```json\n{"label": "beta"}\n```').label == "beta"

    def test_a_scalar_is_not_admitted_for_a_multi_field_schema(self) -> None:
        with pytest.raises(StructuredRefused):
            parse_validated(schema=Pair, text="alpha")
        assert parse_validated(schema=Pair, text='{"left": "a", "right": 2}').right == 2

    @pytest.mark.parametrize("text", ["", "gamma", f'{{"label": "{SENTINEL}"}}', "[1, 2]", "null", f"{SENTINEL}",
                                      pytest.param("[" * 100_000, id="deep-array"),
                                      pytest.param('{"label":' * 100_000, id="deep-object"),
                                      pytest.param("[" * 5_000, id="array-5000"),
                                      pytest.param('"' + "[" * 100_000, id="deep-unterminated-string")])
    def test_an_unusable_reply_is_refused_without_quoting_it(self, text: str) -> None:
        with pytest.raises(StructuredRefused) as info:
            parse_validated(schema=Label, text=text)
        self._carries_nothing(info.value)

    def test_a_one_line_fence_is_content_not_a_language_tag(self) -> None:
        assert parse_validated(schema=Label, text="```alpha```").label == "alpha"
        assert parse_validated(schema=Label, text="```" + chr(10) + "beta" + chr(10) + "```").label == "beta"
        fenced = "```json" + chr(10) + '{"label": "alpha"}' + chr(10) + "```"
        assert parse_validated(schema=Label, text=fenced).label == "alpha"
        with pytest.raises(StructuredRefused):
            parse_validated(schema=Label, text='```json{"label": "alpha"}```')

    @staticmethod
    def _carries_nothing(error: BaseException) -> None:
        assert error.__cause__ is None and error.__context__ is None
        assert SENTINEL not in str(error) + repr(error) and "gamma" not in str(error)


class TestComplete:
    def test_a_valid_reply_is_returned_as_the_schema_type(self) -> None:
        provider = _provider("alpha")
        with bind(RunRecorder()) as recorder:
            result = _run()
        assert isinstance(result, Label) and result.label == "alpha" and provider.calls == 1
        assert [e.type for e in recorder.events] == ["model.called"] and _called(recorder) == [True]

    def test_an_invalid_reply_retries_once_and_then_fails_closed(self) -> None:
        provider = _provider(SENTINEL)
        with bind(RunRecorder()) as recorder, pytest.raises(StructuredRefused) as info:
            _run(max_attempts=2)
        assert provider.calls == 2 and DEFAULT_MAX_ATTEMPTS == 2
        assert [e.type for e in recorder.events] == ["model.called", "retry", "model.called"]
        assert recorder.events[1].attrs == {"failure_class": "F12", "attempt": 1, "target": "structured_output"}
        assert _called(recorder) == [False, False]
        assert [e.attrs["attempt"] for e in recorder.events if e.type == "model.called"] == [1, 2]
        TestParse._carries_nothing(info.value)
        assert "Label" in str(info.value) and "2" in str(info.value)

    def test_the_default_bound_is_two_attempts(self) -> None:
        provider = _provider(SENTINEL)
        with pytest.raises(StructuredRefused):
            _run()
        assert provider.calls == 2

    def test_a_reply_that_parses_on_the_second_attempt_records_the_retry_and_succeeds(self) -> None:
        _provider(SENTINEL, "beta")
        with bind(RunRecorder()) as recorder:
            assert _run().label == "beta"
        assert [e.type for e in recorder.events] == ["model.called", "retry", "model.called"]
        assert _called(recorder) == [False, True]

    def test_max_attempts_of_one_makes_no_retry(self) -> None:
        provider = _provider(SENTINEL)
        with bind(RunRecorder()) as recorder, pytest.raises(StructuredRefused):
            _run(max_attempts=1)
        assert provider.calls == 1 and [e.type for e in recorder.events] == ["model.called"]

    @pytest.mark.parametrize("bad", [0, -1])
    def test_a_bound_below_one_is_refused_before_any_call(self, bad: int) -> None:
        provider = _provider("alpha")
        with pytest.raises(ValueError):
            _run(max_attempts=bad)
        assert provider.calls == 0

    def test_a_provider_error_propagates_unchanged_and_is_not_retried(self) -> None:
        error = RuntimeError("down")
        provider = _provider(error)
        with pytest.raises(RuntimeError) as info:
            _run()
        assert info.value is error and provider.calls == 1

    def test_an_egress_refusal_propagates_unchanged_and_is_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider = _provider("alpha")
        refusal = EgressRefused("no")

        def refuse(**kwargs: Any) -> None:
            raise refusal

        monkeypatch.setattr(gateway, "authorise", refuse)
        with pytest.raises(EgressRefused) as info:
            _run()
        assert info.value is refusal and provider.calls == 0

    def test_the_truncation_retry_keeps_numbering_from_the_validation_attempt(self) -> None:
        _provider(ProviderResponse(text="", truncated=True), SENTINEL, "alpha")
        with bind(RunRecorder()) as recorder:
            assert _run(max_attempts=2).label == "alpha"
        assert [e.attrs["attempt"] for e in recorder.events if e.type == "model.called"] == [1, 2, 2]


    def test_a_deeply_nested_reply_is_retried_and_then_refused(self) -> None:
        provider = _provider("[" * 100_000)
        with bind(RunRecorder()) as recorder, pytest.raises(StructuredRefused) as info:
            _run()
        assert provider.calls == 2 and [e.type for e in recorder.events] == ["model.called", "retry", "model.called"]
        assert _called(recorder) == [False, False]
        TestParse._carries_nothing(info.value)


class TestGatewayValidate:
    def _complete(self, **extra: Any) -> None:
        gateway.complete(role=ModelRole.EXTRACTION_FAST, messages=MESSAGES, purpose=EgressPurpose.GENERAL_SYNTHESIS,
                         trust_class=TrustClass.SAFE_DERIVED_TEXT, **extra)

    def test_without_a_validator_the_attribute_is_absent(self) -> None:
        _provider("alpha")
        with bind(RunRecorder()) as recorder:
            self._complete()
        assert "structured_ok" not in recorder.events[0].attrs

    def test_the_validator_sees_only_the_reply_text_and_sets_the_attribute(self) -> None:
        _provider("alpha")
        seen: list[Any] = []
        with bind(RunRecorder()) as recorder:
            self._complete(validate=lambda text: seen.append(text) or True, attempt=3)
        assert seen == ["alpha"] and recorder.events[0].attrs["structured_ok"] is True
        assert recorder.events[0].attrs["attempt"] == 3

    def test_validator_time_is_not_provider_latency(self, records) -> None:
        _provider("alpha")

        def slow(text: str) -> bool:
            time.sleep(0.3)
            return True

        with bind(RunRecorder()) as recorder:
            self._complete(validate=slow)
        (record,) = records()
        assert recorder.events[0].attrs["latency_ms"] < 150
        assert recorder.events[0].attrs["latency_ms"] == record["latency_ms"]

    def test_a_validator_that_raises_counts_false_and_leaks_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        _provider("alpha")

        def boom(text: str) -> bool:
            raise ValueError(f"quoted {text} {SENTINEL}")

        with bind(RunRecorder()) as recorder, caplog.at_level("DEBUG"):
            self._complete(validate=boom)
        assert recorder.events[0].attrs["structured_ok"] is False
        assert SENTINEL not in caplog.text and "alpha" not in caplog.text
        assert SENTINEL not in json.dumps([e.attrs for e in recorder.events])


class TestDomainAdoption:
    def test_an_unusable_reply_retries_once_and_still_yields_unscoped(self) -> None:
        provider = _provider("not-a-domain")
        with bind(RunRecorder()) as recorder:
            assert dc.classify_domain("any query") == UNSCOPED
        assert provider.calls == 2 and any(e.type == "retry" for e in recorder.events)

    def test_a_valid_label_makes_exactly_one_call(self) -> None:
        provider = _provider(f"  {STROKE.upper()}\n")
        assert dc.classify_domain("any query") == STROKE and provider.calls == 1

    def test_every_declared_label_is_admitted(self) -> None:
        for label in DOMAIN_LABELS:
            _provider(label)
            assert dc.classify_domain("q") == label

    def test_a_deeply_nested_reply_is_unscoped(self) -> None:
        provider = _provider("[" * 100_000)
        assert dc.classify_domain("q") == UNSCOPED and provider.calls == 2

    def test_json_quoted_object_and_fenced_labels_are_now_accepted(self) -> None:
        for reply in (f'"{STROKE}"', f'{{"label": "{STROKE}"}}', f"```{STROKE}```"):
            _provider(reply)
            assert dc.classify_domain("q") == STROKE

    def test_a_provider_error_is_not_swallowed_into_unscoped(self) -> None:
        _provider(RuntimeError("down"))
        with pytest.raises(RuntimeError):
            dc.classify_domain("q")
