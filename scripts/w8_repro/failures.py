"""Failure description, classification and the single *Failure precedence* rule (protocol 1.2.8).

Every failure is described content-free (classes, statuses and digests only - never a message, header or body),
classified into exactly one ``FailureKind``, and given exactly one outcome by :func:`outcome`.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any


class CeilingRefused(RuntimeError):
    """The capture refused to send because a resource ceiling would be exceeded (F10). Nothing was sent."""


class CaptureUnflushable(RuntimeError):
    """The capture could not append and flush a record; nothing was sent (ledger discrepancy)."""


class CaptureClosed(RuntimeError):
    """After an unflushable record the capture refuses every later attempt of the process."""


class NoDefensibleBound(RuntimeError):
    """An unknown-usage attempt has no request-specific input evidence; the run stops and escalates."""


class FailureKind(str, Enum):
    # level 2 - recoverable infrastructure
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    TRANSPORT = "transport"
    PROVIDER_5XX = "provider_5xx"
    PROCESS_CRASH = "process_crash"
    # level 1 - integrity and identity (fail closed)
    MODEL_NOT_SERVED = "model_not_served"
    INVALID_REQUEST = "invalid_request"
    AUTHENTICATION = "authentication"
    EGRESS_REFUSED = "egress_refused"
    RUNTIME_DEFECT = "runtime_defect"
    UNCLASSIFIABLE = "unclassifiable"
    CEILING = "ceiling"
    NO_DEFENSIBLE_BOUND = "no_defensible_bound"
    LEDGER_DISCREPANCY = "ledger_discrepancy"
    RECONCILIATION_FAILED = "reconciliation_failed"
    BOUNDARY_DISCREPANCY = "boundary_discrepancy"
    HISTORICAL_EVIDENCE_CHANGED = "historical_evidence_changed"
    PIN_MISMATCH = "pin_mismatch"
    WEIGHT_MISMATCH = "weight_mismatch"
    GRAPH_IDENTITY = "graph_identity"
    PACKAGE_GUARD_MISMATCH = "package_guard_mismatch"
    ORPHAN_RAW_ROW = "orphan_raw_row"
    PROVIDER_DRIFT = "provider_drift"
    PROVENANCE_MISSING = "provenance_missing"


INFRASTRUCTURE = frozenset({FailureKind.RATE_LIMIT, FailureKind.TIMEOUT, FailureKind.TRANSPORT,
                            FailureKind.PROVIDER_5XX, FailureKind.PROCESS_CRASH})

#: Level-1 kinds that stop the whole run (protocol, Failure precedence level 1).
RUN_STOPPING = frozenset({FailureKind.EGRESS_REFUSED, FailureKind.NO_DEFENSIBLE_BOUND, FailureKind.CEILING,
                          FailureKind.RECONCILIATION_FAILED, FailureKind.LEDGER_DISCREPANCY,
                          FailureKind.BOUNDARY_DISCREPANCY, FailureKind.HISTORICAL_EVIDENCE_CHANGED})

#: F-class per 00_RULES / contract `failure_classes`.
F_CLASS = {FailureKind.EGRESS_REFUSED: "F9", FailureKind.CEILING: "F10"}


@dataclass(frozen=True)
class Outcome:
    level: int                 # 1 integrity/identity, 2 recoverable infrastructure
    kind: FailureKind
    consumes_resumption: bool  # level 2: exactly one resumption of the charged cell per interrupted pass
    cell_not_measurable: bool  # level 1: the affected cells are NOT_MEASURABLE
    stops_run: bool            # level 1 run-stopping subset
    f_class: str


def outcome(kind: FailureKind) -> Outcome:
    """The single governing outcome of a failure kind (levels 1-3; level 3 is treated as level 1)."""
    if kind in INFRASTRUCTURE:
        return Outcome(2, kind, True, False, False, "F4")
    return Outcome(1, kind, False, True, kind in RUN_STOPPING, F_CLASS.get(kind, "escalate"))


# --------------------------------------------------------------------------- content-free description


@dataclass(frozen=True)
class FailureRecord:
    """What is persisted about an exception: classes, statuses and digests - never its text."""

    cls: str
    names: tuple[str, ...]
    status: int | None
    cause_cls: str | None
    cause_mro: tuple[str, ...]
    source_cls: str | None
    source_mro: tuple[str, ...]
    error_type: str | None
    error_code: str | None
    message_sha256: str
    message_len: int

    def to_json(self) -> dict[str, Any]:
        return {"class": self.cls, "status": self.status, "cause_class": self.cause_cls,
                "source_class": self.source_cls, "error_type": self.error_type, "error_code": self.error_code,
                "message_sha256": self.message_sha256, "message_len": self.message_len}


def _qualname(exc_type: type) -> str:
    return f"{exc_type.__module__}.{exc_type.__qualname__}"


def _mro(obj: BaseException | None) -> tuple[str, ...]:
    """Every class in the MRO under its full name and its public ``package.Name`` form (``httpx._exceptions.X``
    is also ``httpx.X``), so rules can name the public spelling of a class defined in a private module."""
    if obj is None:
        return ()
    names: list[str] = []
    for t in type(obj).__mro__:
        names.append(_qualname(t))
        names.append(f"{t.__module__.split('.')[0]}.{t.__qualname__}")
    return tuple(dict.fromkeys(names))


def _token(value: Any) -> str | None:
    """A provider error type/code is kept only when it is a short identifier token."""
    if isinstance(value, str) and 0 < len(value) <= 64 and all(c.isalnum() or c in "_-." for c in value):
        return value
    return None


def describe(exc: BaseException) -> FailureRecord:
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or not 100 <= status <= 599:
        status = None
    body = getattr(exc, "body", None)
    err: dict[str, Any] = {}
    if isinstance(body, dict):
        err = body["error"] if isinstance(body.get("error"), dict) else body
    cause = exc.__cause__
    source = getattr(exc, "source", None)
    source = source if isinstance(source, BaseException) else None
    text = str(exc).encode("utf-8", "replace")
    return FailureRecord(
        cls=_qualname(type(exc)), names=_mro(exc), status=status,
        cause_cls=_qualname(type(cause)) if cause is not None else None, cause_mro=_mro(cause),
        source_cls=_qualname(type(source)) if source is not None else None, source_mro=_mro(source),
        error_type=_token(err.get("type")), error_code=_token(err.get("code")),
        message_sha256=hashlib.sha256(text).hexdigest(), message_len=len(text))


# --------------------------------------------------------------------------- classification

_HTTPX_EXCLUDED = ("httpx.UnsupportedProtocol", "httpx.LocalProtocolError")


def _is(mro: tuple[str, ...], *names: str) -> bool:
    return any(n in mro for n in names)


def _httpx_transport(mro: tuple[str, ...]) -> bool:
    return _is(mro, "httpx.TransportError") and not _is(mro, *_HTTPX_EXCLUDED)


def _chain(exc: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in seen:
        seen.append(cur)
        cur = cur.__cause__ or cur.__context__
    return seen


def classify_hosted(exc: BaseException) -> FailureKind:
    """Failure classes for a hosted call (protocol, Recovery budget / Failure classes)."""
    for link in _chain(exc):  # the capture's own refusals surface wrapped by the SDK
        if isinstance(link, CeilingRefused):
            return FailureKind.CEILING
        if isinstance(link, NoDefensibleBound):
            return FailureKind.NO_DEFENSIBLE_BOUND
        if isinstance(link, (CaptureUnflushable, CaptureClosed)):
            return FailureKind.LEDGER_DISCREPANCY
    return classify_hosted_record(describe(exc))


def classify_hosted_record(rec: FailureRecord) -> FailureKind:
    mro = rec.names
    if _is(mro, "mao.trust.egress.gateway.EgressRefused", "mao.providers.llm.local_hf.LocalEgressRefused"):
        return FailureKind.EGRESS_REFUSED
    if _is(mro, "mao.core.retry.DeadlineExceeded"):
        return FailureKind.RATE_LIMIT
    if _is(mro, "groq.APITimeoutError", "groq._exceptions.APITimeoutError"):
        return FailureKind.TIMEOUT if _is(rec.cause_mro, "httpx.TimeoutException") else FailureKind.UNCLASSIFIABLE
    if _is(mro, "groq.APIConnectionError", "groq._exceptions.APIConnectionError"):
        return FailureKind.TRANSPORT if _httpx_transport(rec.cause_mro) else FailureKind.UNCLASSIFIABLE
    if _is(mro, "groq.RateLimitError", "groq._exceptions.RateLimitError"):
        return FailureKind.RATE_LIMIT
    if _is(mro, "groq.InternalServerError", "groq._exceptions.InternalServerError"):
        return FailureKind.PROVIDER_5XX
    if _is(mro, "groq.NotFoundError", "groq._exceptions.NotFoundError"):
        return FailureKind.MODEL_NOT_SERVED
    if _is(mro, "groq.AuthenticationError", "groq._exceptions.AuthenticationError",
           "groq.PermissionDeniedError", "groq._exceptions.PermissionDeniedError"):
        return FailureKind.AUTHENTICATION
    if _is(mro, "groq.APIStatusError", "groq._exceptions.APIStatusError"):
        if rec.status is None:
            return FailureKind.UNCLASSIFIABLE
        if rec.status == 408:
            return FailureKind.TIMEOUT
        if rec.status >= 500:
            return FailureKind.PROVIDER_5XX
        if 400 <= rec.status < 500:
            return FailureKind.INVALID_REQUEST
        return FailureKind.UNCLASSIFIABLE
    if any(name.startswith("groq.") for name in mro):
        return FailureKind.UNCLASSIFIABLE  # a groq exception matching no row
    return FailureKind.RUNTIME_DEFECT


def classify_vector(exc: BaseException) -> FailureKind:
    """Failure classes for a vector-store call (qdrant-client), by class, status and `.source` class."""
    rec = describe(exc)
    mro = rec.names
    response_handling = "qdrant_client.http.exceptions.ResponseHandlingException"
    unexpected = "qdrant_client.http.exceptions.UnexpectedResponse"
    if _is(mro, response_handling):
        if rec.source_cls is None:
            return FailureKind.UNCLASSIFIABLE
        if _is(rec.source_mro, "httpx.TimeoutException"):
            return FailureKind.TIMEOUT
        return FailureKind.TRANSPORT if _httpx_transport(rec.source_mro) else FailureKind.UNCLASSIFIABLE
    if _is(mro, unexpected):
        if rec.status is None:
            return FailureKind.UNCLASSIFIABLE
        if rec.status == 408:
            return FailureKind.TIMEOUT
        if rec.status >= 500:
            return FailureKind.PROVIDER_5XX
        return FailureKind.UNCLASSIFIABLE
    return FailureKind.UNCLASSIFIABLE


__all__ = ["INFRASTRUCTURE", "RUN_STOPPING", "CaptureClosed", "CaptureUnflushable", "CeilingRefused", "NoDefensibleBound",
           "FailureKind", "FailureRecord", "Outcome", "classify_hosted", "classify_hosted_record",
           "classify_vector", "describe", "outcome"]
