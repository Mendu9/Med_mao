"""The API's shared thread pool.

LangGraph's `invoke` and the SQLAlchemy session are both synchronous, so the
async endpoints hand that work to a pool rather than blocking the event loop.
It lives here, not in `main`, so a router module can use it without importing
`main` and creating an import cycle.

Recreated on lifespan startup: a process-level restart (the HF Spaces daemon
thread) must get a fresh executor rather than a shut-down one.

P04-F1: and recreated on demand. The API does not own the process on the Space - `app.py` runs it
on a daemon thread of the Streamlit process - so a lifespan shutdown there leaves a live process
holding a dead pool, and every route that hands work to it would answer 500 ("cannot schedule new
futures after shutdown") for the rest of that Space's life. `get_executor` therefore returns a pool
that can accept work, replacing one that cannot.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

_MAX_WORKERS = 8

_lock = threading.Lock()
_executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=_MAX_WORKERS)
_is_down = False


def _dead(pool: ThreadPoolExecutor) -> bool:
    """True when *pool* can no longer accept work.

    ``_shutdown`` is CPython's own flag on the executor. It is read defensively: our own
    ``_is_down`` is authoritative, and this only catches a pool shut down by other means.
    """
    return _is_down or bool(getattr(pool, "_shutdown", False))


def get_executor() -> ThreadPoolExecutor:
    """The process-wide pool for synchronous work. Always one that accepts work.

    A pool replaced here was already shut down - that is what ``_dead`` means - so there is
    nothing to tear down, unlike in ``restart_executor``.
    """
    global _executor, _is_down
    with _lock:
        if _dead(_executor):
            _executor = ThreadPoolExecutor(max_workers=_MAX_WORKERS)
            _is_down = False
        return _executor


def restart_executor() -> ThreadPoolExecutor:
    """Replace the pool with a fresh one, shutting the old one down. Called on lifespan startup.

    The replaced pool is shut down with ``wait=False``: a lifespan startup must not block on
    whatever the previous pool was still running, but it must not abandon it either. Abandoning it
    leaked up to ``_MAX_WORKERS`` idle threads per replacement, and on the Space the API's
    lifespan can run repeatedly inside one long-lived Streamlit process (MEDIUM-5).

    The shutdown happens outside the lock, so a slow teardown cannot block ``get_executor``.
    """
    global _executor, _is_down
    with _lock:
        previous = _executor
        _executor = ThreadPoolExecutor(max_workers=_MAX_WORKERS)
        _is_down = False
        fresh = _executor
    previous.shutdown(wait=False)
    return fresh


def shutdown_executor(*, wait: bool = False) -> None:
    """Tear the pool down on lifespan shutdown."""
    global _is_down
    with _lock:
        _is_down = True
        pool = _executor
    pool.shutdown(wait=wait)
