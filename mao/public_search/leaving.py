"""Whether the visitor of a search has left (release 1.3 review, 2026-12-26). The request's context carries the sign, so
the search's own thread can see it: an abandoned search stops at its next step and gives its ranking place back.
Holds nothing of the question."""
from __future__ import annotations

import threading
from contextvars import ContextVar

#: Set when the visitor leaves; None when nobody can leave (a reply that is not streamed step by step).
left: ContextVar[threading.Event | None] = ContextVar("public_search_left", default=None)


class Left(Exception):
    """Nobody waits for this search any more. Never shown to anyone."""


def stop_if_left() -> None:
    sign = left.get()
    if sign is not None and sign.is_set():
        raise Left


__all__ = ["Left", "left", "stop_if_left"]
