"""The request-path run sink: bounded, non-blocking, local-file only, and never a cause of failure.

One JSONL file per run under ``MAO_RUN_DIR`` (default ``~/.cache/mao/runs``, outside Git). A
request hands its finished run to :meth:`RunSink.submit`, which only enqueues it (``put_nowait``
on a bounded queue) and returns; a daemon thread writes. Every failure - a full queue, a
directory that cannot be created, a run that does not validate, a disk error - is swallowed and
COUNTED in :attr:`RunSink.stats`, the way ``emit_trace`` swallows a trace-store failure. No
network destination exists here (no new egress).

``MAO_RUN_EVENTS=0`` (or ``off``/``false``/``no``) disables the sink: nothing is queued or
written. Tests that exercise the API use it.

:func:`emit_trace_run` is the function the request path calls - once per request, beside
``emit_trace`` (the call site in ``mao/api/tracing.py`` is Join-owned).
"""
from __future__ import annotations

import logging
import os
import queue
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mao.observability.environment import code_identity, observed_environment
from mao.observability.recorder import RunRecorder
from mao.observability.run_event import Run
from mao.observability.writer import utc_now, write_run

if TYPE_CHECKING:
    from mao.schemas.trace import TraceSchema

logger = logging.getLogger(__name__)

RUN_DIR_ENV = "MAO_RUN_DIR"
ENABLED_ENV = "MAO_RUN_EVENTS"
DEFAULT_MAX_PENDING = 256


def run_directory() -> Path:
    configured = (os.environ.get(RUN_DIR_ENV) or "").strip()
    return Path(configured) if configured else Path.home() / ".cache" / "mao" / "runs"


def sink_enabled() -> bool:
    return (os.environ.get(ENABLED_ENV) or "1").strip().lower() not in {"0", "off", "false", "no"}


@dataclass
class SinkStats:
    submitted: int = 0
    written: int = 0
    dropped_full: int = 0
    disabled: int = 0
    failed_build: int = 0
    failed_write: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


class RunSink:
    """A bounded queue and one writer thread. :meth:`submit` never blocks and never raises."""

    def __init__(self, directory: str | Path | None = None, *, max_pending: int = DEFAULT_MAX_PENDING,
                 writer: Callable[[Path, Run], Any] = write_run) -> None:
        self._directory = Path(directory) if directory is not None else None
        self._queue: queue.Queue[Run] = queue.Queue(maxsize=max_pending)
        self._writer = writer
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.stats = SinkStats()

    @property
    def directory(self) -> Path:
        return self._directory if self._directory is not None else run_directory()

    def _count(self, name: str) -> None:
        with self._lock:
            setattr(self.stats, name, getattr(self.stats, name) + 1)

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._drain, name="mao-run-sink", daemon=True)
                self._thread.start()

    def submit(self, run: Run) -> bool:
        """Enqueue *run* for writing. Returns whether it was queued."""
        try:
            if not sink_enabled():
                self._count("disabled")
                return False
            self._queue.put_nowait(run)
            self._count("submitted")
            self._ensure_thread()
            return True
        except queue.Full:
            self._count("dropped_full")
            return False
        except Exception:  # noqa: BLE001 - a sink must never surface to the request
            self._count("failed_write")
            return False

    def _drain(self) -> None:
        while True:
            run = self._queue.get()
            try:
                self._writer(self.directory, run)
                self._count("written")
            except Exception as exc:  # noqa: BLE001
                self._count("failed_write")
                logger.warning("run sink write failed (non-fatal): %s", type(exc).__name__)
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        """Block until everything queued so far is written or has failed (tests, shutdown)."""
        self._queue.join()


_default_sink: RunSink | None = None
_default_lock = threading.Lock()


def default_sink() -> RunSink:
    global _default_sink
    with _default_lock:
        if _default_sink is None:
            _default_sink = RunSink()
        return _default_sink


def emit_trace_run(
    trace: TraceSchema,
    *,
    recorder: RunRecorder | None = None,
    started_at: str | None = None,
    identities: Mapping[str, Any] | None = None,
    sink: RunSink | None = None,
    terminal_state: str = "SUCCEEDED",
) -> bool:
    """Build the request's RE-1 run from its TraceSchema and recorded events, and queue it. Never raises.

    Returns whether a run was queued. ``False`` covers every failure, each counted in the sink's
    stats; the request's result and status are untouched either way.
    """
    target = sink
    try:
        target = sink or default_sink()
        if not sink_enabled():
            target._count("disabled")
            return False
        from mao.observability.adapters import trace_to_run

        code = code_identity()
        if code is None:
            raise ValueError("no code identity")
        finished = utc_now()
        run = trace_to_run(
            trace, started_at=started_at or finished, finished_at=finished, code=code,
            environment=observed_environment(), identities=identities or {},
            recorded=recorder.events if recorder is not None else (), terminal_state=terminal_state,
        )
    except Exception as exc:  # noqa: BLE001 - never fail the request
        try:
            if target is not None:
                target._count("failed_build")
            logger.warning("run construction failed (non-fatal): %s", type(exc).__name__)
        except Exception:  # noqa: BLE001  # pragma: no cover - counting is best effort
            pass
        return False
    try:
        return target.submit(run)
    except Exception:  # noqa: BLE001  # pragma: no cover - submit() does not raise
        return False


__all__ = ["ENABLED_ENV", "RUN_DIR_ENV", "RunSink", "SinkStats", "default_sink", "emit_trace_run", "run_directory",
           "sink_enabled"]
