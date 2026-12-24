"""Read-only Run Explorer API over RE-1 run files (W10 / O1X, resolution R9).

Serves the run directory (``MAO_RUN_DIR``, default ``~/.cache/mao/runs``) through the pure query
functions of :mod:`mao.observability.explorer`. GET only; nothing here writes, deletes or re-runs.
Every field returned comes from a validated run, and a run is content-free by construction (run
ids, tokens, IDENT-1 identities, counts, ranks, scores, timings) - no query, passage, answer or
patient text can be in it to return.

Registering this router (``mao/api/routes/__init__.py`` / ``mao/api/main.py``) is Join-owned; W10
ships the module and its tests only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from mao.observability import explorer
from mao.observability.reader import find_run
from mao.observability.run_event import Run, RunEventError, is_ident1, is_run_id, is_token
from mao.observability.sink import run_directory

router = APIRouter(prefix="/runs", tags=["runs"])

#: The most runs one listing returns.
MAX_LIST = 500


def _directory() -> Path:
    return run_directory()


def _filter_value(name: str, value: str | None) -> str | None:
    """A filter must itself be a token or an IDENT-1 string; anything else is refused, never echoed."""
    if value is None:
        return None
    if not (is_token(value) or is_ident1(value)):
        raise HTTPException(status_code=422, detail=f"{name} must be a token or an IDENT-1 identity")
    return value


def _selected(kind: str | None, workflow: str | None, identity: str | None, state: str | None) -> tuple[list[Run], int]:
    runs, refused = explorer.load_run_set(_directory())
    chosen = explorer.filter_runs(
        runs, kind=_filter_value("kind", kind), workflow=_filter_value("workflow", workflow),
        identity=_filter_value("identity", identity), state=_filter_value("state", state),
    )
    return chosen, len(refused)


def _load(run_id: str) -> Run:
    if not is_run_id(run_id):
        raise HTTPException(status_code=400, detail="not a run id")
    try:
        run = find_run(_directory(), run_id)
    except RunEventError as exc:
        raise HTTPException(status_code=422, detail="the run file does not validate as RE-1") from exc
    if run is None:
        raise HTTPException(status_code=404, detail="no such run")
    return run


@router.get("")
def list_runs(
    kind: str | None = None, workflow: str | None = None, identity: str | None = None, state: str | None = None,
    limit: int = Query(100, ge=1, le=MAX_LIST),
) -> dict[str, Any]:
    """Run rows, oldest first, filtered by kind / workflow / identity / terminal state."""
    chosen, refused = _selected(kind, workflow, identity, state)
    return {"n_runs": len(chosen), "n_refused_files": refused,
            "runs": [explorer.run_row(run) for run in chosen[-limit:]]}


@router.get("/stats")
def run_stats(
    kind: str | None = None, workflow: str | None = None, identity: str | None = None, state: str | None = None,
) -> dict[str, Any]:
    """p50 / p95 run and per-stage latency over the filtered set. Inspection only, not S1 numbers."""
    chosen, refused = _selected(kind, workflow, identity, state)
    return {"n_refused_files": refused, "latency": explorer.latency_percentiles(chosen)}


@router.get("/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    """Every required dimension of one run."""
    return explorer.run_summary(_load(run_id))


@router.get("/{run_id}/tree")
def get_run_tree(run_id: str) -> dict[str, Any]:
    """run -> stages -> events."""
    return explorer.run_tree(_load(run_id))


__all__ = ["MAX_LIST", "router"]
