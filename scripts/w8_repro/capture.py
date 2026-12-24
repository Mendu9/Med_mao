"""Hosted-call capture at the HTTP transport (protocol 1.2.8: Usage capture, Durable capture, PROVIDER_DRIFT).

The capture wraps the httpx transport of a Groq client that keeps the reference client's timeout, SDK retry count
and base URL, and is installed as ``mao.core.llm._groq_client`` for the duration of one unit - no pinned module is
edited. It sees every HTTP attempt (first attempts, SDK-internal retries, ``with_groq_retry`` repetitions and the
gateway's truncation retry). For each attempt it appends and flushes a content-free attempt record BEFORE sending,
and an outcome record BEFORE returning the response (or before the exception propagates). It persists only
classes, statuses, provider ids/model/fingerprint, usage, the request's ``max_tokens`` and timings.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from scripts.w8_repro.failures import CaptureClosed, CaptureUnflushable, CeilingRefused, describe


class DurableLog:
    """Append-only JSONL; every append is flushed and fsynced before it returns."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
        try:
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise CaptureUnflushable(f"cannot append to {self.path.name}") from exc


@dataclass
class CaptureContext:
    """Who the next attempt belongs to; set by the runner per item."""

    unit: str = ""
    item_id: str = ""
    attempt_index: int = 0


#: ``check(context, request_max_tokens) -> None`` raises CeilingRefused when the attempt's bound would exceed a ceiling.
CeilingCheck = Callable[[CaptureContext, int | None], None]


def _request_fields(request: httpx.Request) -> tuple[int | None, str | None]:
    """Only ``max_tokens`` and ``model`` are read from the request body; the body itself is never kept."""
    try:
        body = json.loads(request.content or b"{}")
    except (ValueError, TypeError):
        return None, None
    max_tokens = body.get("max_tokens", body.get("max_completion_tokens"))
    return (max_tokens if isinstance(max_tokens, int) else None,
            body.get("model") if isinstance(body.get("model"), str) else None)


def _response_fields(response: httpx.Response) -> dict[str, Any]:
    try:
        body = json.loads(response.read() or b"{}")
    except (ValueError, TypeError):
        body = {}
    out: dict[str, Any] = {"status": response.status_code}
    if response.status_code == 200 and isinstance(body, dict):
        usage: dict[str, Any] = body["usage"] if isinstance(body.get("usage"), dict) else {}
        out.update({
            "id": body.get("id") if isinstance(body.get("id"), str) else None,
            "model": body.get("model") if isinstance(body.get("model"), str) else None,
            "system_fingerprint": body.get("system_fingerprint") if isinstance(body.get("system_fingerprint"),
                                                                                 str) else None,
            "usage": {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")
                      if isinstance(usage.get(k), int)} or None,
        })
    else:
        err: dict[str, Any] = body["error"] if isinstance(body, dict) and isinstance(body.get("error"), dict) else {}
        out.update({"error_type": err.get("type") if isinstance(err.get("type"), str) else None,
                    "error_code": err.get("code") if isinstance(err.get("code"), str) else None})
    return out


class CapturingTransport(httpx.BaseTransport):
    """Pass-through transport that records every attempt durably and refuses when it must."""

    def __init__(self, inner: httpx.BaseTransport, log: DurableLog, context: CaptureContext,
                 ceiling_check: CeilingCheck | None = None, clock: Callable[[], float] = time.time,
                 on_outcome: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.inner = inner
        self.log = log
        self.context = context
        self.ceiling_check = ceiling_check
        self.clock = clock
        self.closed = False          # set after an unflushable record: every later attempt is refused
        self.on_outcome = on_outcome
        self.attempts: list[dict[str, Any]] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.closed:
            raise CaptureClosed("capture closed after an unflushable outcome")
        self.context.attempt_index += 1
        max_tokens, model = _request_fields(request)
        base = {"unit": self.context.unit, "item_id": self.context.item_id,
                "attempt_index": self.context.attempt_index, "request_max_tokens": max_tokens,
                "request_model": model}
        if self.ceiling_check is not None:
            self.ceiling_check(self.context, max_tokens)  # raises CeilingRefused: nothing sent, nothing charged
        try:
            self.log.append({"record": "attempt", **base, "send_time": self.clock()})
        except CaptureUnflushable:
            self.closed = True       # nothing sent; later attempts (incl. SDK retries) are refused too
            raise
        try:
            response = self.inner.handle_request(request)
        except BaseException as exc:
            self._outcome({**base, "exception": describe(exc).to_json()})
            raise
        fields = _response_fields(response)
        self._outcome({**base, **fields})
        return response

    def _outcome(self, record: dict[str, Any]) -> None:
        record = {"record": "outcome", **record, "time": self.clock()}
        self.attempts.append(record)
        if self.on_outcome is not None:
            self.on_outcome(record)
        try:
            self.log.append(record)
        except CaptureUnflushable:
            self.closed = True       # the response/exception still goes back unchanged; later attempts refused

    def close(self) -> None:
        self.inner.close()


@dataclass
class ClientSettings:
    timeout: Any
    max_retries: int
    base_url: str


@contextlib.contextmanager
def install_capturing_client(transport_factory: Callable[[httpx.BaseTransport], CapturingTransport]
                             ) -> Iterator[tuple[CapturingTransport, ClientSettings]]:
    """Install a capturing copy of ``mao.core.llm``'s Groq client for one unit; restore the original after."""
    from groq._constants import DEFAULT_CONNECTION_LIMITS

    import mao.core.llm as llm

    previous = llm._groq_client
    reference = llm._get_groq_client()
    capture = transport_factory(httpx.HTTPTransport(limits=DEFAULT_CONNECTION_LIMITS))
    http_client = httpx.Client(transport=capture, timeout=reference.timeout, limits=DEFAULT_CONNECTION_LIMITS,
                               follow_redirects=True)
    capturing = reference.with_options(http_client=http_client)
    settings = ClientSettings(timeout=reference.timeout, max_retries=reference.max_retries,
                              base_url=str(reference.base_url))
    if (capturing.timeout, capturing.max_retries, str(capturing.base_url)) != (
            settings.timeout, settings.max_retries, settings.base_url):
        raise RuntimeError("capturing client settings differ from the reference client")
    llm._groq_client = capturing
    try:
        yield capture, settings
    finally:
        llm._groq_client = previous
        http_client.close()


@dataclass
class FailureSink:
    records: list[dict[str, Any]] = field(default_factory=list)


def failure_capturing_caller(caller: Callable[..., Any], sink: FailureSink, item_ref: Callable[[], str]
                             ) -> Callable[..., Any]:
    """Pass-through wrapper of the ``caller`` handed to ``ModelArm``: records each failure content-free and
    re-raises the same exception object (W8's own record keeps only the class name)."""

    def call(messages: list[dict], max_tokens: int) -> Any:
        try:
            return caller(messages, max_tokens)
        except Exception as exc:
            sink.records.append({"item_id": item_ref(), "exception": describe(exc).to_json(), "_exc": exc})
            raise

    return call


__all__ = ["CaptureContext", "CapturingTransport", "ClientSettings", "DurableLog", "FailureSink",
           "failure_capturing_caller", "install_capturing_client", "CeilingRefused"]
