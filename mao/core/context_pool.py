"""Hand work to a thread pool without losing the request.

`concurrent.futures.Executor.submit` does not copy ContextVars, so a task submitted from inside a request runs with
none of the request's context: no `RequestProtection` (the egress identifier assertion is skipped - P3-CTX-F1) and
no request deadline. `submit_in_context` runs the task inside a COPY of the submitting context, taken at submission:
each task gets its own copy, so a task that rebinds a ContextVar affects only itself, and a reused worker thread
carries nothing from one task to the next.

Every request-path hand-off to a thread goes through here or through an allowlisted, justified site
(tests/p3_privacy/test_request_context_reaches_every_worker.py)."""
from __future__ import annotations

import contextvars
from collections.abc import Callable
from concurrent.futures import Executor, Future
from typing import Any, TypeVar

T = TypeVar("T")


def submit_in_context(pool: Executor, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> Future[T]:
    """Submit ``fn(*args, **kwargs)`` to ``pool``, to run inside a copy of the caller's context."""
    context = contextvars.copy_context()
    return pool.submit(context.run, fn, *args, **kwargs)


__all__ = ["submit_in_context"]
