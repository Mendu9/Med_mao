"""Failure classes and the single Failure precedence (protocol 1.2.8; test (c) and (e))."""
from __future__ import annotations

import groq
import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from scripts.w8_repro.failures import (
    INFRASTRUCTURE,
    CaptureClosed,
    CaptureUnflushable,
    CeilingRefused,
    FailureKind,
    classify_hosted,
    classify_vector,
    describe,
    outcome,
)

_REQ = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _status(cls: type, code: int) -> BaseException:
    return cls("boom", response=httpx.Response(code, request=_REQ), body={"error": {"type": "x", "code": "y"}})


def _wrapped(outer: BaseException, cause: BaseException) -> BaseException:
    try:
        try:
            raise cause
        except BaseException as inner:
            raise outer from inner
    except BaseException as exc:
        return exc


class TestHostedClasses:
    @pytest.mark.parametrize(("exc", "kind"), [
        (_status(groq.RateLimitError, 429), FailureKind.RATE_LIMIT),
        (_status(groq.InternalServerError, 503), FailureKind.PROVIDER_5XX),
        (_status(groq.APIStatusError, 408), FailureKind.TIMEOUT),
        (_status(groq.APIStatusError, 502), FailureKind.PROVIDER_5XX),
        (_status(groq.NotFoundError, 404), FailureKind.MODEL_NOT_SERVED),
        (_status(groq.BadRequestError, 400), FailureKind.INVALID_REQUEST),
        (_status(groq.APIStatusError, 413), FailureKind.INVALID_REQUEST),
        (_status(groq.AuthenticationError, 401), FailureKind.AUTHENTICATION),
        (_status(groq.PermissionDeniedError, 403), FailureKind.AUTHENTICATION),
    ])
    def test_status_classes(self, exc: BaseException, kind: FailureKind) -> None:
        assert classify_hosted(exc) is kind

    def test_connection_error_is_transport_only_with_a_transport_cause(self) -> None:
        exc = _wrapped(groq.APIConnectionError(request=_REQ), httpx.ConnectError("x"))
        assert classify_hosted(exc) is FailureKind.TRANSPORT

    def test_connection_error_without_or_with_another_cause_is_unclassifiable(self) -> None:
        assert classify_hosted(groq.APIConnectionError(request=_REQ)) is FailureKind.UNCLASSIFIABLE
        exc = _wrapped(groq.APIConnectionError(request=_REQ), ValueError("defect in the capture"))
        assert classify_hosted(exc) is FailureKind.UNCLASSIFIABLE

    def test_local_httpx_defects_are_not_transport(self) -> None:
        for cause in (httpx.UnsupportedProtocol("x"), httpx.LocalProtocolError("x")):
            exc = _wrapped(groq.APIConnectionError(request=_REQ), cause)
            assert classify_hosted(exc) is FailureKind.UNCLASSIFIABLE

    def test_timeout_needs_an_httpx_timeout_cause(self) -> None:
        good = _wrapped(groq.APITimeoutError(request=_REQ), httpx.ReadTimeout("x"))
        assert classify_hosted(good) is FailureKind.TIMEOUT
        assert classify_hosted(groq.APITimeoutError(request=_REQ)) is FailureKind.UNCLASSIFIABLE

    def test_status_class_without_status_is_unclassifiable(self) -> None:
        exc = _status(groq.APIStatusError, 418)
        exc.status_code = None  # type: ignore[attr-defined]
        assert classify_hosted(exc) is FailureKind.UNCLASSIFIABLE

    def test_capture_refusals_wrapped_by_the_sdk(self) -> None:
        ceiling = _wrapped(groq.APIConnectionError(request=_REQ), CeilingRefused("ceiling"))
        assert classify_hosted(ceiling) is FailureKind.CEILING
        for inner in (CaptureUnflushable("x"), CaptureClosed("x")):
            assert classify_hosted(_wrapped(groq.APIConnectionError(request=_REQ), inner)) is \
                FailureKind.LEDGER_DISCREPANCY

    def test_egress_refusal_and_deadline(self) -> None:
        from mao.core.retry import DeadlineExceeded
        from mao.trust.egress.gateway import EgressRefused

        assert classify_hosted(EgressRefused("refused")) is FailureKind.EGRESS_REFUSED
        assert classify_hosted(DeadlineExceeded("wait")) is FailureKind.RATE_LIMIT

    def test_non_groq_exception_is_a_runtime_defect(self) -> None:
        assert classify_hosted(KeyError("k")) is FailureKind.RUNTIME_DEFECT


class TestVectorClasses:
    def test_response_handling_by_source(self) -> None:
        assert classify_vector(ResponseHandlingException(httpx.ReadTimeout("t"))) is FailureKind.TIMEOUT
        assert classify_vector(ResponseHandlingException(httpx.ConnectError("c"))) is FailureKind.TRANSPORT
        assert classify_vector(ResponseHandlingException(httpx.LocalProtocolError("l"))) is \
            FailureKind.UNCLASSIFIABLE
        assert classify_vector(ResponseHandlingException(ValueError("v"))) is FailureKind.UNCLASSIFIABLE

    @pytest.mark.parametrize(("code", "kind"), [(408, FailureKind.TIMEOUT), (503, FailureKind.PROVIDER_5XX),
                                                (429, FailureKind.UNCLASSIFIABLE),
                                                (None, FailureKind.UNCLASSIFIABLE)])
    def test_unexpected_response_by_status(self, code: int | None, kind: FailureKind) -> None:
        exc = UnexpectedResponse(code, "r", b"", httpx.Headers())
        assert classify_vector(exc) is kind


class TestPrecedence:
    def test_every_kind_has_exactly_one_level_outcome_and_charge(self) -> None:
        for kind in FailureKind:
            o = outcome(kind)
            assert o.level in (1, 2)
            if kind in INFRASTRUCTURE:
                assert (o.level, o.consumes_resumption, o.cell_not_measurable, o.stops_run) == (2, True, False, False)
                assert o.f_class == "F4"
            else:
                assert (o.level, o.consumes_resumption, o.cell_not_measurable) == (1, False, True)

    def test_run_stopping_and_f_classes(self) -> None:
        assert outcome(FailureKind.EGRESS_REFUSED).f_class == "F9" and outcome(FailureKind.EGRESS_REFUSED).stops_run
        assert outcome(FailureKind.CEILING).f_class == "F10" and outcome(FailureKind.CEILING).stops_run
        assert outcome(FailureKind.NO_DEFENSIBLE_BOUND).stops_run
        assert outcome(FailureKind.LEDGER_DISCREPANCY).stops_run
        assert not outcome(FailureKind.MODEL_NOT_SERVED).stops_run
        assert not outcome(FailureKind.ORPHAN_RAW_ROW).stops_run


class TestContentFree:
    def test_a_failure_record_keeps_no_message_text(self) -> None:
        exc = groq.BadRequestError("patient Jane Doe query text", response=httpx.Response(400, request=_REQ),
                                   body={"error": {"type": "invalid_request_error", "code": "bad",
                                                   "message": "patient Jane Doe query text"}})
        record = describe(exc).to_json()
        flat = repr(record)
        assert "Jane" not in flat and "query text" not in flat
        assert record["message_len"] > 0 and len(record["message_sha256"]) == 64
        assert record["error_type"] == "invalid_request_error" and record["status"] == 400


def test_no_defensible_bound_surfacing_through_the_sdk_stops_the_run() -> None:
    from scripts.w8_repro.failures import NoDefensibleBound

    exc = _wrapped(groq.APIConnectionError(request=_REQ), NoDefensibleBound("no evidence"))
    kind = classify_hosted(exc)
    assert kind is FailureKind.NO_DEFENSIBLE_BOUND and outcome(kind).stops_run
