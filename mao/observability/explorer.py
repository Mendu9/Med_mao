"""Run Explorer: pure query functions over RE-1 runs (W10 / O1X, resolution R9).

Everything here reads validated :class:`~mao.observability.run_event.Run` values and returns plain
dicts and lists - no I/O beyond :func:`load_run_set`, no Streamlit, no FastAPI - so the UI pages
(``app/run_explorer``), the read-only API (``mao/api/routes/runs.py``) and the tests all see the
same answers. A run is content-free by construction (the writer refused anything else), so nothing
returned here can carry query, passage, answer or patient text.

The dimensions P2-15 requires, each with its accessor (``DIMENSIONS`` maps name -> accessor):
run, workflow/route, task/model/tool, retrieval package, rewrites (kind/count), retriever
scores/ranks (with fused ranks), entity/graph contribution, evidence/sources, tokens, latency,
cost, cache, retries/repairs/fallbacks, verification, terminal state. :func:`run_summary` returns
all of them for one run; :func:`run_tree` is the run -> stages -> events view; :func:`latency_percentiles`
is p50/p95 over a run set.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mao.observability.reader import load_runs
from mao.observability.run_event import Event, Run

#: The terminal state of a run with no terminal event: in progress, or interrupted (a partial checkpoint).
OPEN_STATE = "OPEN"
#: Events carrying a ranked ``results`` list, and the rank key of each.
_RANKED: Mapping[str, str] = {"retrieval.completed": "rank", "fusion.completed": "fused_rank",
                              "rerank.completed": "rank"}
_RANKER_KEY: Mapping[str, str] = {"retrieval.completed": "retriever_id", "fusion.completed": "fusion_id",
                                  "rerank.completed": "reranker_id"}


def _of(run: Run, *types: str) -> list[Event]:
    return [e for e in run.events if e.type in types]


def _attrs(events: Iterable[Event], stage: bool = True) -> list[dict[str, Any]]:
    out = []
    for event in events:
        row = dict(event.attrs)
        if stage:
            row["stage_id"] = event.stage_id
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# One accessor per required dimension
# ---------------------------------------------------------------------------


def run_info(run: Run) -> dict[str, Any]:
    """The run itself: id, kind, workflow, start, code identity, environment, identities, parent."""
    header = run.header
    return {
        "run_id": header.run_id, "kind": header.kind, "workflow": header.workflow,
        "started_at": header.started_at, "code": dict(header.code), "environment": dict(header.environment),
        "identities": dict(header.identities), "parent_run_id": header.parent_run_id,
        "contract_ref": header.contract_ref, "experiment_id": header.experiment_id, "n_events": len(run.events),
    }


def route(run: Run) -> dict[str, Any]:
    """The workflow and every routing decision (route, router identity, deterministic, escalated)."""
    return {"workflow": run.header.workflow, "decisions": _attrs(_of(run, "route.selected"))}


def tasks_models_tools(run: Run) -> dict[str, Any]:
    """Stages (tasks), model calls and tool calls, in run order."""
    stages = list(dict.fromkeys(e.stage_id for e in run.events if e.stage_id))
    return {"stages": stages, "models": _attrs(_of(run, "model.called")), "tools": _attrs(_of(run, "tool.called"))}


def retrieval_package(run: Run) -> dict[str, Any]:
    """The retrieval package identity: from the header, and from any ``retrieval.started``."""
    started = [e.attrs["package"] for e in _of(run, "retrieval.started") if "package" in e.attrs]
    header = run.header.identities.get("package")
    return {"header": header, "per_retrieval": started,
            "packages": sorted({p for p in [header, *started] if isinstance(p, str)})}


def rewrites(run: Run) -> list[dict[str, Any]]:
    """Query rewrites as kind and count only (RE-1 carries no rewrite text)."""
    return _attrs(_of(run, "rewrite.produced"))


def rank_tables(run: Run) -> list[dict[str, Any]]:
    """Per retriever / fusion / reranker stage: its ranked rows (doc id, rank, scores, leg ranks), best first."""
    tables = []
    for event in _of(run, *_RANKED):
        rank_key = _RANKED[event.type]
        rows = sorted((dict(r) for r in event.attrs.get("results") or []), key=lambda r: r[rank_key])
        tables.append({
            "stage_id": event.stage_id, "event": event.type, "ranker": event.attrs.get(_RANKER_KEY[event.type]),
            "n_results": event.attrs.get("n_results", len(rows)), "latency_ms": event.attrs.get("latency_ms"),
            "rows": rows,
        })
    return tables


def fused_ranks(run: Run) -> dict[str, dict[str, Any]]:
    """Per document: its fused rank and the rank it had in each leg (from ``fusion.completed``)."""
    out: dict[str, dict[str, Any]] = {}
    for event in _of(run, "fusion.completed"):
        for row in event.attrs.get("results") or []:
            out[row["doc_id"]] = {"fused_rank": row["fused_rank"], "fused_score": row.get("fused_score"),
                                  "leg_ranks": dict(row.get("leg_ranks") or {})}
    return out


def graph_contribution(run: Run) -> list[dict[str, Any]]:
    """Ontology / entity / graph expansion and its contribution counts."""
    return _attrs(_of(run, "expansion.applied"))


def evidence(run: Run) -> dict[str, Any]:
    """The evidence handed on: per selection, its ids and sources; and the union of the sources."""
    selections = _attrs(_of(run, "evidence.selected"))
    sources = list(dict.fromkeys(s for sel in selections for s in sel.get("sources") or []))
    return {"selections": selections, "sources": sources}


def tokens(run: Run) -> dict[str, Any]:
    """Token totals: the last ``cost.updated`` if any, else the sum over ``model.called``."""
    calls = _of(run, "model.called")
    summed = {"input_tokens": sum(int(e.attrs.get("input_tokens", 0)) for e in calls),
              "output_tokens": sum(int(e.attrs.get("output_tokens", 0)) for e in calls)}
    totals = _of(run, "cost.updated")
    if totals:
        last = totals[-1].attrs
        return {"input_tokens": last["input_tokens_total"], "output_tokens": last["output_tokens_total"],
                "source": "cost.updated", "model_calls": summed}
    return {**summed, "source": "model.called", "model_calls": summed}


def latency(run: Run) -> dict[str, Any]:
    """Run latency (from ``run.completed``) and the latency each stage recorded."""
    per_stage: dict[str, float] = {}
    for event in run.events:
        value = event.attrs.get("latency_ms")
        if event.type != "run.completed" and isinstance(value, (int, float)) and event.stage_id:
            per_stage[event.stage_id] = per_stage.get(event.stage_id, 0.0) + float(value)
    done = _of(run, "run.completed")
    # A run read through the RE-1 compatibility extension (mao.observability.compat) may complete without a total
    # latency (NOT_MEASURED): that is None here, never 0.
    total = done[-1].attrs.get("latency_ms") if done else None
    return {"run_ms": float(total) if total is not None else None, "per_stage_ms": per_stage}


def cost(run: Run) -> dict[str, Any]:
    """Cost in USD: the last ``cost.updated`` total, else the sum over ``model.called``."""
    summed = sum(float(e.attrs.get("cost_usd", 0.0)) for e in _of(run, "model.called"))
    totals = _of(run, "cost.updated")
    if totals:
        return {"cost_usd": float(totals[-1].attrs["cost_usd_total"]), "source": "cost.updated",
                "model_calls_usd": summed}
    return {"cost_usd": summed, "source": "model.called", "model_calls_usd": summed}


def cache(run: Run) -> dict[str, Any]:
    hits, misses = _of(run, "cache.hit"), _of(run, "cache.miss")
    return {"hits": len(hits), "misses": len(misses),
            "stages": [{"stage_id": e.stage_id, "hit": e.type == "cache.hit"} for e in [*hits, *misses]]}


def recovery(run: Run) -> dict[str, list[dict[str, Any]]]:
    """Retries, repairs and fallbacks, each in run order."""
    return {"retries": _attrs(_of(run, "retry")), "repairs": _attrs(_of(run, "repair")),
            "fallbacks": _attrs(_of(run, "fallback"))}


def verification(run: Run) -> dict[str, Any]:
    checks = _attrs(_of(run, "verification.completed"))
    return {"checks": checks, "n_passed": sum(1 for c in checks if c.get("passed") is True),
            "n_failed": sum(1 for c in checks if c.get("passed") is False)}


def terminal_state(run: Run) -> dict[str, Any]:
    """``SUCCEEDED`` / ``FAILED`` / ``CANCELLED`` / ``NEEDS_HUMAN``, or ``OPEN`` with no terminal event."""
    last = run.events[-1] if run.events else None
    if last is None or last.type not in ("run.completed", "run.failed", "run.cancelled"):
        return {"state": OPEN_STATE}
    if last.type == "run.failed":
        return {"state": "FAILED", "failure_class": last.attrs.get("failure_class"),
                "reason_token": last.attrs.get("reason_token")}
    if last.type == "run.cancelled":
        return {"state": "CANCELLED"}
    return {"state": last.attrs["terminal_state"]}


DIMENSIONS: Mapping[str, Callable[[Run], Any]] = {
    "run": run_info,
    "route": route,
    "tasks_models_tools": tasks_models_tools,
    "retrieval_package": retrieval_package,
    "rewrites": rewrites,
    "rank_tables": rank_tables,
    "fused_ranks": fused_ranks,
    "graph_contribution": graph_contribution,
    "evidence": evidence,
    "tokens": tokens,
    "latency": latency,
    "cost": cost,
    "cache": cache,
    "recovery": recovery,
    "verification": verification,
    "terminal_state": terminal_state,
}


def run_summary(run: Run) -> dict[str, Any]:
    """Every required dimension of one run."""
    return {name: accessor(run) for name, accessor in DIMENSIONS.items()}


# ---------------------------------------------------------------------------
# Tree, listing and run sets
# ---------------------------------------------------------------------------


def run_tree(run: Run) -> dict[str, Any]:
    """run -> stages -> events. Events with no stage sit on the run itself, in seq order."""
    stages: dict[str, list[dict[str, Any]]] = {}
    top: list[dict[str, Any]] = []
    for event in run.events:
        node = {"seq": event.seq, "ts": event.ts, "type": event.type, "attrs": dict(event.attrs)}
        if event.stage_id:
            stages.setdefault(event.stage_id, []).append(node)
        else:
            top.append(node)
    return {"run_id": run.run_id, "events": top,
            "stages": [{"stage_id": stage, "events": events} for stage, events in stages.items()]}


def run_row(run: Run) -> dict[str, Any]:
    """One line of the run list."""
    return {"run_id": run.run_id, "kind": run.header.kind, "workflow": run.header.workflow,
            "started_at": run.header.started_at, "state": terminal_state(run)["state"],
            "latency_ms": latency(run)["run_ms"], "n_events": len(run.events),
            "package": retrieval_package(run)["header"]}


def _identity_values(run: Run) -> set[str]:
    values: set[str] = set()
    for value in run.header.identities.values():
        values.update(value if isinstance(value, list) else [value])
    return values


def filter_runs(runs: Iterable[Run], *, kind: str | None = None, workflow: str | None = None,
                identity: str | None = None, state: str | None = None) -> list[Run]:
    """Runs matching every given filter (exact match; ``identity`` is any header identity value)."""
    out = []
    for run in runs:
        if kind is not None and run.header.kind != kind:
            continue
        if workflow is not None and run.header.workflow != workflow:
            continue
        if identity is not None and identity not in _identity_values(run):
            continue
        if state is not None and terminal_state(run)["state"] != state:
            continue
        out.append(run)
    return sorted(out, key=lambda r: (r.header.started_at, r.run_id))


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (``q`` in (0, 100]); ``None`` for no values. Deterministic, no interpolation."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    index = max(0, math.ceil(q / 100.0 * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def latency_percentiles(runs: Iterable[Run]) -> dict[str, Any]:
    """p50/p95 of run latency, and of each stage's latency, over a run set.

    Inspection only: these are not S1 measurements (MAO-P2-GD - every cited latency number comes
    from the Join's serial window), and the explorer does not label them as such.
    """
    run_ms: list[float] = []
    stage_ms: dict[str, list[float]] = {}
    for run in runs:
        info = latency(run)
        if info["run_ms"] is not None:
            run_ms.append(info["run_ms"])
        for stage, value in info["per_stage_ms"].items():
            stage_ms.setdefault(_stage_family(stage), []).append(value)
    return {
        "n_runs": len(run_ms), "p50_ms": percentile(run_ms, 50), "p95_ms": percentile(run_ms, 95),
        "per_stage": {stage: {"n": len(v), "p50_ms": percentile(v, 50), "p95_ms": percentile(v, 95)}
                      for stage, v in sorted(stage_ms.items())},
    }


def _stage_family(stage_id: str) -> str:
    """``u0001.fusion`` -> ``fusion``; ``retrieve.fusion`` stays as it is (per-unit ids are pooled)."""
    head, _, tail = stage_id.partition(".")
    return tail if tail and head[:1] == "u" and head[1:].isdigit() else stage_id


def load_run_set(directory: str | Path) -> tuple[list[Run], list[tuple[str, str]]]:
    """The valid runs in a run directory, and the refused files with their reasons."""
    return load_runs(directory)


__all__ = [
    "DIMENSIONS",
    "OPEN_STATE",
    "cache",
    "cost",
    "evidence",
    "filter_runs",
    "fused_ranks",
    "graph_contribution",
    "latency",
    "latency_percentiles",
    "load_run_set",
    "percentile",
    "rank_tables",
    "recovery",
    "retrieval_package",
    "rewrites",
    "route",
    "run_info",
    "run_row",
    "run_summary",
    "run_tree",
    "tasks_models_tools",
    "terminal_state",
    "tokens",
    "verification",
]
