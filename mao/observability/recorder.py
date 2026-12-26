"""The per-request event recorder: bound to the executing context, and incapable of failing a request.

Request-path code that has something to say about the run it is part of - a retrieval stage
finished, the serving alias was re-checked - calls :func:`record_event`. When no recorder is
bound (a unit test, a script, a benchmark that records its own way) the call is a no-op. When one
is bound it validates the attributes against RE-1 *at the call* (request-run content rule: tokens
and IDENT-1 only) and keeps the event in memory; a refused event is counted, never raised.

The binding is a :class:`contextvars.ContextVar`, so concurrent requests in different threads or
tasks never see each other's recorder. Binding it around the work of one request, in the thread
that does the work, is the caller's job (the API wiring is Join-owned; see
``reports/w10/DECISIONS.md``).

Stdlib only; imported on the request path.
"""
from __future__ import annotations

import contextvars
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from mao.observability.run_event import SCHEMA_ID, is_token
from mao.observability.run_event_1_1 import check_event_attrs, vocabulary_for
from mao.observability.writer import utc_now

#: At most this many events are kept per request. A request that records more is not
#: well-formed, and holding them all would make observation a memory hazard.
MAX_EVENTS_PER_RUN = 512


@dataclass(frozen=True)
class RecordedEvent:
    """An event before it has a run id and a seq: type, attributes, stage, timestamp."""

    type: str
    attrs: Mapping[str, Any] = field(default_factory=dict)
    stage_id: str | None = None
    ts: str = ""


class RunRecorder:
    """Collects validated events for one run. Thread-safe; never raises from :meth:`record`.

    ``schema`` is the id the run's header will carry. Only a Case-to-Evidence run passes 1.1.0.
    """

    def __init__(self, *, kind: str = "request", max_events: int = MAX_EVENTS_PER_RUN, schema: str = SCHEMA_ID) -> None:
        self._vocabulary = vocabulary_for(schema)
        self._schema = schema
        self._request = kind == "request"
        self._max = max_events
        self._events: list[RecordedEvent] = []
        self._refused = 0
        self._dropped = 0
        self._lock = threading.Lock()

    def record(self, event_type: str, attrs: Mapping[str, Any] | None = None, *, stage_id: str | None = None) -> bool:
        """Keep the event if it is valid RE-1; count it otherwise. Returns whether it was kept."""
        try:
            data = dict(attrs or {})
            if event_type not in self._vocabulary or event_type in ("run.started", "run.completed", "run.failed",
                                                              "run.cancelled"):
                raise ValueError("run lifecycle events are written by the run's owner, not recorded")
            if stage_id is not None and not is_token(stage_id):
                raise ValueError("stage_id is a token")
            check_event_attrs(self._schema, event_type, data, request=self._request)
            event = RecordedEvent(type=event_type, attrs=data, stage_id=stage_id, ts=utc_now())
        except Exception:  # noqa: BLE001 - observation must never fail the observed work
            with self._lock:
                self._refused += 1
            return False
        with self._lock:
            if len(self._events) >= self._max:
                self._dropped += 1
                return False
            self._events.append(event)
        return True

    @property
    def events(self) -> tuple[RecordedEvent, ...]:
        with self._lock:
            return tuple(self._events)

    @property
    def refused(self) -> int:
        return self._refused

    @property
    def dropped(self) -> int:
        return self._dropped


_current: contextvars.ContextVar[RunRecorder | None] = contextvars.ContextVar("mao_run_recorder", default=None)


def current_recorder() -> RunRecorder | None:
    return _current.get()


@contextmanager
def bind(recorder: RunRecorder) -> Iterator[RunRecorder]:
    """Make *recorder* the one :func:`record_event` writes to, for the duration of the block."""
    token = _current.set(recorder)
    try:
        yield recorder
    finally:
        _current.reset(token)


def record_event(event_type: str, attrs: Mapping[str, Any] | None = None, *, stage_id: str | None = None) -> None:
    """Record into the bound recorder, if any. Never raises."""
    try:
        recorder = _current.get()
        if recorder is not None:
            recorder.record(event_type, attrs, stage_id=stage_id)
    except Exception:  # noqa: BLE001  # pragma: no cover - record() itself never raises
        return


__all__ = ["MAX_EVENTS_PER_RUN", "RecordedEvent", "RunRecorder", "bind", "current_recorder", "record_event"]
