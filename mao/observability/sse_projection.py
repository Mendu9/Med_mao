"""RE-1 as a server-sent-event stream: the projection Phase 3 consumes (W10 / O1D, resolution R10).

SSE is a TRANSPORT for RE-1, not a second execution model: a run's events are framed one per SSE
event, in ``seq`` order, and nothing is added to or derived from them beyond the per-channel
allow-list below. No async execution is built here; this module renders frames from a recorded or
in-progress run, and the same frames can be produced live by giving
:class:`~mao.observability.writer.RunWriter` a line sink that forwards to :func:`frame_line`.

Frame (one per event)::

    id: <seq>
    event: <RE-1 type>
    data: <canonical JSON of the projected event>

``id`` is the event's ``seq``, so a reconnecting client's ``Last-Event-ID`` resumes exactly after
the last event it saw (:func:`project_run` ``last_event_id``). The operator channel opens with one
``event: header`` frame (no ``id``) carrying the RE-1 header. The stream ends after the terminal
event; a client disconnect is reported by the run's owner as ``run.cancelled`` (the terminal event
of a cancelled run), never synthesised by the transport.

Channels:

* ``operator`` - every event, every attribute: lossless (``parse_stream`` + ``validate_run`` give
  back the run exactly).
* ``client`` - the events and attributes a requesting client may see: progress, route, retrieval
  counts, sources, verification outcomes and the terminal state. Scores, ranks, model and package
  identities, costs, retries and repairs stay on the operator channel.

Stdlib only.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from mao.observability.run_event import Event, Run, RunEventError
from mao.observability.writer import canonical_json

OPERATOR = "operator"
CLIENT = "client"
CHANNELS: frozenset[str] = frozenset({OPERATOR, CLIENT})
HEADER_EVENT = "header"

#: Client channel: event type -> the attribute keys projected (an empty tuple = the event alone).
CLIENT_ATTRS: Mapping[str, tuple[str, ...]] = {
    "run.started": (),
    "route.selected": ("route",),
    "rewrite.produced": ("rewrite_kind", "n_variants"),
    "retrieval.completed": ("retriever_id", "n_results"),
    "expansion.applied": ("kind",),
    "evidence.selected": ("n_items", "sources"),
    "tool.called": ("tool_id", "ok"),
    "verification.completed": ("verifier_id", "passed"),
    "run.completed": ("terminal_state", "latency_ms"),
    "run.failed": ("failure_class",),
    "run.cancelled": (),
    # RE-1 1.1.0 (SUCCESSOR_CONTRACT_MAO-P2-GD-S2 T2): Case-to-Evidence runs only
    "case.protected": ("completeness",),
    "safe_query.ready": ("question_type",),
    "applicability.completed": ("n_assessed",),
    "verification.started": ("n_claims",),
    "answer.ready": ("status", "n_released", "n_withheld"),
}


def _project(event: Event, channel: str) -> dict[str, Any] | None:
    if channel == OPERATOR:
        return event.as_dict()
    keys = CLIENT_ATTRS.get(event.type)
    if keys is None:
        return None
    data = event.as_dict()
    attrs = {k: v for k, v in event.attrs.items() if k in keys}
    if attrs:
        data["attrs"] = attrs
    else:
        data.pop("attrs", None)
    return data


def frame(event_name: str, data: Mapping[str, Any], event_id: int | None = None) -> str:
    """One SSE frame. ``data`` is canonical JSON on one line (RE-1 values are tokens: no newlines)."""
    payload = canonical_json(data)
    if "\n" in payload or "\r" in payload:  # pragma: no cover - canonical JSON escapes both
        raise RunEventError("an SSE data line cannot contain a newline")
    head = f"id: {event_id}\n" if event_id is not None else ""
    return f"{head}event: {event_name}\ndata: {payload}\n\n"


def frame_event(event: Event, channel: str = OPERATOR) -> str | None:
    """The frame for *event* on *channel*, or ``None`` when the channel does not carry it."""
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}")
    data = _project(event, channel)
    return None if data is None else frame(event.type, data, event.seq)


def frame_line(line: str, channel: str = OPERATOR) -> str | None:
    """A canonical RE-1 line (as :class:`RunWriter` emits it) -> its frame. The header line frames as ``header``."""
    data = json.loads(line)
    if "schema" in data and "seq" not in data:
        return frame(HEADER_EVENT, data) if channel == OPERATOR else None
    return frame_event(Event.from_dict(data), channel)


def project_run(run: Run, channel: str = OPERATOR, *, last_event_id: int | None = None) -> Iterator[str]:
    """The frames of *run* on *channel*, resuming after ``last_event_id`` when given."""
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}")
    if channel == OPERATOR and last_event_id is None:
        yield frame(HEADER_EVENT, run.header.as_dict())
    for event in run.events:
        if last_event_id is not None and event.seq <= last_event_id:
            continue
        framed = frame_event(event, channel)
        if framed is not None:
            yield framed


def to_bytes(frames: Iterable[str]) -> bytes:
    """The SSE byte stream (``text/event-stream`` is UTF-8)."""
    return "".join(frames).encode("utf-8")


def parse_stream(stream: bytes) -> list[tuple[str | None, str, dict[str, Any]]]:
    """``(id, event, data)`` per frame of an SSE byte stream - what an EventSource client reconstructs."""
    out = []
    for block in stream.decode("utf-8").split("\n\n"):
        if not block.strip():
            continue
        fields: dict[str, str] = {}
        for raw in block.split("\n"):
            name, _, value = raw.partition(": ")
            fields[name] = value
        out.append((fields.get("id"), fields["event"], json.loads(fields["data"])))
    return out


__all__ = [
    "CHANNELS",
    "CLIENT",
    "CLIENT_ATTRS",
    "HEADER_EVENT",
    "OPERATOR",
    "frame",
    "frame_event",
    "frame_line",
    "parse_stream",
    "project_run",
    "to_bytes",
]
