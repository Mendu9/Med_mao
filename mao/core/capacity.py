"""The public demo's capacity (P11 section 1; owner, 2026-12-13): NCBI, not a model provider.

The public path makes no model call. Its one outside service is PubMed (NCBI E-utilities), at most 3 requests a
second without an API key; a question needs 2 or 3 (one or two searches and a fetch), and
at most 3 more when few studies would be shown (the second search). The PubMed client
(``mao.public_search.pubmed``) is the one place that paces requests to that rate. A visitor whose turn is too far off
is not kept waiting.

Owner decision OD-P11-3: when PubMed fails, is known to be down, or NCBI's pace is full, the visitor still gets the
library results, with the fixed line "PubMed cannot be reached right now". A question is never refused for any of
them. So this module does two things:

* It keeps PubMed's reachability. The PubMed client reports every request (:func:`note_pubmed`).
  ``FAILURES_TO_MARK`` failures in a row mark PubMed unreachable for ``UNREACHABLE_SECONDS``, and while it is
  marked the client sends nothing (:func:`pubmed_reachable`), so an outage is not retried by every visitor.
* :func:`admit` starts a question unless the operator has paused new searches (``MAO_PUBLIC_SEARCH_PAUSED=1``, see
  deploy/LAUNCH_RUNBOOK.md), or the same client (its effective IP) already has ``MAX_PER_CLIENT`` questions
  running. A refusal says the saved searches still work, and carries nothing of the question.

The daily cap is the global cap of ``mao.core.rate_limiter`` (2,000 a day, owner OD-P11-2). A request refused
there says the day's limit is used up. State is in memory, per process, like the rate limiter's: the Space is one
process.

The check runs on the public demo (``MAO_REVIEW_MODELS=public-demo``), on any Space, or wherever
``MAO_CAPACITY_CHECK=1``.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from mao.providers.registry import PUBLIC_DEMO_REVIEWS, REVIEW_MODELS_ENV

logger = logging.getLogger(__name__)

CHECK_ENV = "MAO_CAPACITY_CHECK"
PAUSE_ENV = "MAO_PUBLIC_SEARCH_PAUSED"
#: Questions one client (its effective IP) may have running at once, so one visitor cannot fill NCBI's pace.
MAX_PER_CLIENT = 2
FAILURES_TO_MARK = 2
UNREACHABLE_SECONDS = 60.0

DAY_MESSAGE = ("Today's free limit is used up, so no new search can be run today. "
               "The saved searches below still work.")
#: The limit is per network address, so someone on a shared network may meet it without asking anything (A33).
BUSY_MESSAGE = ("Two searches are already running from your network, perhaps by someone else on it. Try again when "
                "they have finished. The saved searches below still work.")
PAUSED_MESSAGE = "New searches are paused just now. The saved searches below still work."

_MESSAGES = {"day": DAY_MESSAGE, "busy": BUSY_MESSAGE, "paused": PAUSED_MESSAGE}


class CapacityRefused(Exception):
    """The question was not started. ``kind`` is ``busy``, ``day`` or ``paused``; ``message`` is what the visitor
    reads, and carries nothing of the question."""

    def __init__(self, kind: str) -> None:
        if kind not in _MESSAGES:
            raise ValueError(f"unknown capacity refusal {kind!r}")
        self.kind = kind
        self.message = _MESSAGES[kind]
        self.retry_after = 3_600 if kind in ("day", "paused") else 60
        super().__init__(self.message)


def on_public_demo() -> bool:
    """Whether this process serves the public demo (``MAO_REVIEW_MODELS=public-demo``). Reads only the setting."""
    return os.getenv(REVIEW_MODELS_ENV, "").strip() == PUBLIC_DEMO_REVIEWS


def check_enabled() -> bool:
    from mao.safety.public_notice import on_public_space

    return on_public_demo() or on_public_space() or os.getenv(CHECK_ENV, "").strip() == "1"


# The seam the tests drive.
_clock = time.monotonic

_lock = threading.Lock()
_in_flight: dict[int, str] = {}
_next_ticket = 0
_failures = 0
_unreachable_until = float("-inf")


def reset() -> None:
    """Forget everything. For tests and a deliberate operator reset."""
    global _next_ticket, _failures, _unreachable_until
    with _lock:
        _in_flight.clear()
        _next_ticket, _failures, _unreachable_until = 0, 0, float("-inf")


def note_pubmed(ok: bool) -> None:
    """Report one PubMed request's outcome. ``FAILURES_TO_MARK`` failures in a row mark PubMed unreachable."""
    global _failures, _unreachable_until
    with _lock:
        if ok:
            _failures, _unreachable_until = 0, float("-inf")
            return
        _failures += 1
        if _failures >= FAILURES_TO_MARK:
            _unreachable_until = _clock() + UNREACHABLE_SECONDS
            logger.warning("PubMed marked unreachable for %.0f s", UNREACHABLE_SECONDS)


def pubmed_reachable() -> bool:
    with _lock:
        return _clock() >= _unreachable_until


@dataclass
class Ticket:
    """An admitted question. ``release`` once its response has ended; a second release does nothing. Work that still
    runs then (a thread cannot be cancelled) keeps the ticket until it ends, whatever way it ends."""

    number: int | None
    _work: list[Any] = field(default_factory=list, repr=False)

    def hold_until(self, work: Any) -> None:
        """Keep the ticket until *work*, a concurrent future, is done."""
        self._work.append(work)

    def release(self) -> None:
        running = next((work for work in self._work if not work.done()), None)
        if running is None:
            self._free()
        else:  # (called at once when it ended in between; asked again, for there may be other work)
            running.add_done_callback(lambda _: self.release())

    def _free(self) -> None:
        if self.number is not None:
            with _lock:
                _in_flight.pop(self.number, None)
            self.number = None


#: The ticket of the request that runs in this context.
current: ContextVar[Ticket | None] = ContextVar("capacity_ticket", default=None)


def hold_until(work: Any) -> None:
    """Keep this request's ticket, if it has one, until *work* is done."""
    ticket = current.get()
    if ticket is not None:
        ticket.hold_until(work)


def admit(client: str = "") -> Ticket:
    """Start a question, or raise :class:`CapacityRefused`. Off the public demo every question is admitted."""
    global _next_ticket
    if not check_enabled():
        return Ticket(None)
    if os.getenv(PAUSE_ENV, "").strip() == "1":
        raise CapacityRefused("paused")
    with _lock:
        if client and sum(1 for held in _in_flight.values() if held == client) >= MAX_PER_CLIENT:
            logger.warning("question not started: one client already has %d running", MAX_PER_CLIENT)
            raise CapacityRefused("busy")
        _next_ticket += 1
        _in_flight[_next_ticket] = client
        ticket = Ticket(_next_ticket)
    current.set(ticket)
    return ticket


__all__ = ["BUSY_MESSAGE", "CHECK_ENV", "DAY_MESSAGE", "FAILURES_TO_MARK", "MAX_PER_CLIENT", "PAUSED_MESSAGE",
           "PAUSE_ENV", "UNREACHABLE_SECONDS", "CapacityRefused", "Ticket", "admit", "check_enabled", "note_pubmed",
           "hold_until", "on_public_demo", "pubmed_reachable", "reset"]
