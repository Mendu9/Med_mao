"""The serving-record sink: bounded, non-blocking, local-file only, and never a cause of failure.

One JSON line per provider attempt in ``serving-<UTC date>.jsonl`` under the run directory. The name cannot
match ``run_*.jsonl``, so the Run Explorer never reads it as a run. :meth:`ServingSink.submit` validates the
record and enqueues it; a daemon thread appends. Every failure is swallowed and counted in
:attr:`ServingSink.stats`. Same shape as :mod:`mao.observability.sink`, which is frozen and not extended here.

``MAO_SERVING_RECORDS=0`` (or ``off``/``false``/``no``) disables the file, and so does ``MAO_RUN_EVENTS=0``, which
promises that nothing is written to the run directory. :func:`collecting` gives a caller the identities
recorded in its own context, whether or not the file is enabled.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mao.observability.sink import run_directory, sink_enabled
from mao.providers.serving import ServingIdentity

logger = logging.getLogger(__name__)

SERVING_ENABLED_ENV = "MAO_SERVING_RECORDS"
DEFAULT_MAX_PENDING = 256


def serving_records_enabled() -> bool:
    """Whether the file is written. An operator who turned run recording off has turned this off too."""
    own = (os.environ.get(SERVING_ENABLED_ENV) or "1").strip().lower()
    return sink_enabled() and own not in {"0", "off", "false", "no"}


def append_record(directory: Path, record: dict[str, Any]) -> None:
    """Append a validated record to the file of the day it was observed."""
    directory.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, allow_nan=False)
    with (directory / f"serving-{record['observed_date']}.jsonl").open("a", encoding="utf-8", newline="\n") as out:
        out.write(line + "\n")


@dataclass
class ServingSinkStats:
    submitted: int = 0
    written: int = 0
    dropped_full: int = 0
    disabled: int = 0
    failed_build: int = 0
    failed_write: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


class ServingSink:
    """A bounded queue and one writer thread. :meth:`submit` never blocks and never raises."""

    def __init__(self, directory: str | Path | None = None, *, max_pending: int = DEFAULT_MAX_PENDING,
                 writer: Callable[[Path, dict[str, Any]], Any] = append_record) -> None:
        self._directory = Path(directory) if directory is not None else None
        self._queue: queue.Queue[tuple[Path, dict[str, Any]]] = queue.Queue(maxsize=max_pending)
        self._writer = writer
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.stats = ServingSinkStats()

    @property
    def directory(self) -> Path:
        return self._directory if self._directory is not None else run_directory()

    def _count(self, name: str) -> None:
        with self._lock:
            setattr(self.stats, name, getattr(self.stats, name) + 1)

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._drain, name="mao-serving-sink", daemon=True)
                self._thread.start()

    def submit(self, identity: ServingIdentity) -> bool:
        """Validate and enqueue *identity* for writing. Returns whether it was queued."""
        try:
            if not serving_records_enabled():
                self._count("disabled")
                return False
            try:
                record = identity.as_record()
            except Exception:  # noqa: BLE001 - refused, or not an identity at all
                self._count("failed_build")
                return False
            self._queue.put_nowait((self.directory, record))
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
            directory, record = self._queue.get()
            try:
                self._writer(directory, record)
                self._count("written")
            except Exception as exc:  # noqa: BLE001
                self._count("failed_write")
                logger.warning("serving record write failed (non-fatal): %s", type(exc).__name__)
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        """Block until everything queued so far is written or has failed (tests, shutdown)."""
        self._queue.join()


_default_sink: ServingSink | None = None
_default_lock = threading.Lock()


def default_sink() -> ServingSink:
    global _default_sink
    with _default_lock:
        if _default_sink is None:
            _default_sink = ServingSink()
        return _default_sink


_collector: ContextVar[list[ServingIdentity] | None] = ContextVar("mao_serving_identities", default=None)


@contextmanager
def collecting() -> Iterator[list[ServingIdentity]]:
    """Collect every identity recorded inside this block, in this context."""
    identities: list[ServingIdentity] = []
    token = _collector.set(identities)
    try:
        yield identities
    finally:
        _collector.reset(token)


def record(identity: ServingIdentity) -> bool:
    """Report one provider attempt. Returns whether it was queued for writing. Never raises."""
    try:
        identities = _collector.get()
        if identities is not None:
            identities.append(identity)
        return default_sink().submit(identity)
    except Exception:  # noqa: BLE001 - recording must never fail the recorded call
        return False


__all__ = ["DEFAULT_MAX_PENDING", "SERVING_ENABLED_ENV", "ServingSink", "ServingSinkStats", "append_record",
           "collecting", "default_sink", "record", "serving_records_enabled"]
