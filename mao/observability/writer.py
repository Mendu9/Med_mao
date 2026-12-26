"""The RE-1 writer: validate, then append one canonical JSON line. Content is refused, not written.

A run file is one JSONL file per run: line 1 is the header, then events ordered by ``seq``;
UTF-8; canonical JSON (``sort_keys``, compact separators); append-only. :class:`RunWriter`
assigns ``seq`` itself, so a gap or a reorder cannot be produced through it, and validates every
line before emitting it, so a refused header or event leaves no partial line behind.

``RunWriter`` writes to any line sink (a file, a list, an SSE projection). :func:`write_run`
is the one-shot form the request sink uses: it validates the whole run in memory first and only
then opens the file, so a run that would not validate never creates one.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mao.observability.run_event import Event, Run, RunEventError, RunHeader
from mao.observability.validate import check_event_order, validate_event, validate_header


def canonical_json(value: Mapping[str, Any]) -> str:
    """The one serialisation of a line: sorted keys, compact, UTF-8 text, no NaN."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def utc_now() -> str:
    """RFC 3339 UTC with microseconds and a ``Z``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class RunWriter:
    """Writes one run. The header first; then :meth:`emit` per event, numbered from 1."""

    def __init__(self, header: RunHeader | Mapping[str, Any], sink: Callable[[str], None],
                 *, clock: Callable[[], str] = utc_now) -> None:
        data = header.as_dict() if isinstance(header, RunHeader) else dict(header)
        self._header = validate_header(data)
        self._sink = sink
        self._clock = clock
        self._events: list[Event] = []
        self._closed = False
        sink(canonical_json(self._header.as_dict()))

    @property
    def header(self) -> RunHeader:
        return self._header

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def emit(self, event_type: str, attrs: Mapping[str, Any] | None = None, *, stage_id: str | None = None,
             ts: str | None = None) -> Event:
        """Validate and append the next event. Raises :class:`RunEventError` and writes nothing on refusal."""
        if self._closed:
            raise RunEventError(f"{self._header.run_id} already has a terminal event; nothing follows it")
        candidate = Event(
            run_id=self._header.run_id, seq=len(self._events) + 1, ts=ts or self._clock(), type=event_type,
            stage_id=stage_id, attrs=dict(attrs or {}),
        )
        event = validate_event(candidate.as_dict(), run_id=self._header.run_id, expected_seq=candidate.seq,
                               kind=self._header.kind, schema=self._header.schema)
        check_event_order([*self._events, event])
        self._sink(canonical_json(event.as_dict()))
        self._events.append(event)
        if event.type in ("run.completed", "run.failed", "run.cancelled"):
            self._closed = True
        return event

    def run(self) -> Run:
        return Run(header=self._header, events=tuple(self._events))


def render_lines(header: RunHeader | Mapping[str, Any], events: Iterable[Mapping[str, Any]]) -> list[str]:
    """Validate a whole run given as dicts (``seq`` included) and return its canonical lines."""
    data = header.as_dict() if isinstance(header, RunHeader) else dict(header)
    checked = validate_header(data)
    lines = [canonical_json(checked.as_dict())]
    parsed: list[Event] = []
    for i, event in enumerate(events, start=1):
        parsed.append(validate_event(event, run_id=checked.run_id, expected_seq=i, kind=checked.kind,
                                     schema=checked.schema))
        lines.append(canonical_json(parsed[-1].as_dict()))
    check_event_order(parsed)
    return lines


def run_path(directory: str | Path, run_id: str) -> Path:
    return Path(directory) / f"{run_id}.jsonl"


def write_run(directory: str | Path, run: Run) -> Path:
    """Validate *run* completely, then write it as ``<directory>/<run_id>.jsonl``. Never overwrites.

    Append-only means a run file, once written, is not rewritten: a second write of the same run id
    is refused (``FileExistsError``) rather than silently replacing the record.
    """
    lines = render_lines(run.header, [e.as_dict() for e in run.events])
    path = run_path(directory, run.header.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


__all__ = ["RunWriter", "canonical_json", "render_lines", "run_path", "utc_now", "write_run"]
