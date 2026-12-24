"""Every route an app serves, on FastAPI before and after 0.165.

From 0.165 `include_router` keeps the router nested instead of copying its routes, so `app.routes`
no longer lists them; `iter_route_contexts` is FastAPI's own flattening, with the inherited prefix
and dependencies applied. Earlier versions have no such function and no nesting.
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, routing


def served_routes(app: FastAPI) -> list[Any]:
    flatten = getattr(routing, "iter_route_contexts", None)
    return list(app.routes) if flatten is None else list(flatten(app.routes))
