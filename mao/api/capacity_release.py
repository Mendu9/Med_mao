"""P11: release an admitted question's capacity reservation once its response is over.

A chat route stores its :class:`mao.core.capacity.Ticket` on ``request.state.capacity_ticket``; this pure ASGI middleware
releases it after the whole response has been sent, a streamed one included, or the request has failed. Releasing in
the route would end the reservation before a streamed answer's provider calls, and moving each route's body into a
helper would hide it from the guards that read the routes' own source.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

STATE_KEY = "capacity_ticket"


class ReleaseCapacity:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            ticket = (scope.get("state") or {}).get(STATE_KEY)
            if ticket is not None:
                try:
                    ticket.release()
                except Exception as exc:  # noqa: BLE001 - a release must never fail the response
                    logger.error("capacity reservation not released: %s", type(exc).__name__)


def install(app: Any) -> None:
    app.add_middleware(ReleaseCapacity)


__all__ = ["ReleaseCapacity", "STATE_KEY", "install"]
