"""Rendering for the Run Explorer pages. Read-only: every value comes from :mod:`mao.observability.explorer`.

Runs are content-free by construction, so nothing rendered here can be query, passage, answer or
patient text. The run source is the run directory (``MAO_RUN_DIR``) plus, on request, the tracked
W4-W7S1 records imported in memory (:mod:`mao.observability.importers`); nothing is written.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from app.dashboard.ui import _stretch
from mao.observability import explorer
from mao.observability.run_event import Run
from mao.observability.sink import run_directory

REPO = Path(__file__).resolve().parents[2]
#: Full width on any Streamlit: `width="stretch"` raises on the locked 1.40 (A26).
_FULL_WIDTH = _stretch(st.dataframe)


@st.cache_data(show_spinner=False)
def _historical() -> list[Run]:
    from mao.observability.importers import import_all

    return [imported.run for imported in import_all(REPO)]


@st.cache_data(show_spinner=False)
def _group_d() -> list[Run]:
    """The tracked W8 / W9 / Join non-request runs, read through RE-1 compatibility 1.0.0 (Group-D Join)."""
    from mao.observability.compat import tracked_runs

    return [compat.run for compat in tracked_runs(REPO)]


def load_runs(include_historical: bool, include_group_d: bool = False) -> tuple[list[Run], int]:
    """Runs from the run directory (and the imported history when asked), and the count of refused files."""
    runs, refused = explorer.load_run_set(run_directory())
    known = {run.run_id for run in runs}
    if include_historical:
        runs = runs + [run for run in _historical() if run.run_id not in known]
        known = {run.run_id for run in runs}
    if include_group_d:
        runs = runs + [run for run in _group_d() if run.run_id not in known]
    return runs, len(refused)


def _choice(label: str, values: list[str]) -> str | None:
    picked = st.selectbox(label, ["(any)", *sorted(set(values))])
    return None if picked == "(any)" else picked


def render_run_list() -> list[Run]:
    """Filters, the run table and p50/p95 over the shown set. Returns the shown runs."""
    st.title("Run Explorer")
    include = st.checkbox("Include imported W4-W7S1 history", value=False)
    group_d = st.checkbox("Include Group-D W8/W9/Join runs (RE-1 compatibility 1.0.0; total latency may be "
                          "NOT_MEASURED)", value=False)
    runs, refused = load_runs(include, group_d)
    if refused:
        st.warning(f"{refused} run file(s) did not validate as RE-1 and are not shown.")
    kind = _choice("Kind", [r.header.kind for r in runs])
    workflow = _choice("Workflow", [r.header.workflow for r in runs])
    state = _choice("Terminal state", [explorer.terminal_state(r)["state"] for r in runs])
    shown = explorer.filter_runs(runs, kind=kind, workflow=workflow, state=state)
    st.caption(f"{len(shown)} of {len(runs)} runs")
    if not shown:
        st.info("No runs match. Request runs appear under MAO_RUN_DIR once emission is wired at the Join.")
        return shown
    st.dataframe([explorer.run_row(run) for run in shown], **_FULL_WIDTH)
    stats = explorer.latency_percentiles(shown)
    st.subheader("Latency over the shown runs (inspection only - not S1 measurements)")
    cols = st.columns(3)
    cols[0].metric("runs with latency", stats["n_runs"])
    cols[1].metric("p50 ms", _ms(stats["p50_ms"]))
    cols[2].metric("p95 ms", _ms(stats["p95_ms"]))
    if stats["per_stage"]:
        st.dataframe([{"stage": k, **v} for k, v in stats["per_stage"].items()], **_FULL_WIDTH)
    return shown


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:,.1f}"


def _table(title: str, rows: list[dict[str, Any]]) -> None:
    st.markdown(f"**{title}**")
    if rows:
        st.dataframe(rows, **_FULL_WIDTH)
    else:
        st.caption("none recorded")


def render_run_detail(run: Run) -> dict[str, Any]:
    """Every required dimension of *run*. Returns the summary that was rendered."""
    summary = explorer.run_summary(run)
    info, terminal = summary["run"], summary["terminal_state"]
    st.header(info["run_id"])
    cols = st.columns(4)
    cols[0].metric("kind", info["kind"])
    cols[1].metric("workflow", summary["route"]["workflow"])
    cols[2].metric("terminal state", terminal["state"])
    cols[3].metric("latency ms", _ms(summary["latency"]["run_ms"]))
    st.json({"code": info["code"], "environment": info["environment"], "identities": info["identities"]},
            expanded=False)
    _table("Route decisions", summary["route"]["decisions"])
    _table("Model calls", summary["tasks_models_tools"]["models"])
    _table("Tool calls", summary["tasks_models_tools"]["tools"])
    st.markdown(f"**Retrieval package:** {', '.join(summary['retrieval_package']['packages']) or 'none recorded'}")
    _table("Query rewrites (kind / count)", summary["rewrites"])
    _render_ranks(summary)
    _table("Entity / graph contribution", summary["graph_contribution"])
    _table("Evidence selected", summary["evidence"]["selections"])
    cols = st.columns(4)
    cols[0].metric("input tokens", summary["tokens"]["input_tokens"])
    cols[1].metric("output tokens", summary["tokens"]["output_tokens"])
    cols[2].metric("cost USD", f"{summary['cost']['cost_usd']:.4f}")
    cols[3].metric("cache hits / misses", f"{summary['cache']['hits']} / {summary['cache']['misses']}")
    _table("Per-stage latency (ms)", [{"stage_id": k, "latency_ms": v}
                                      for k, v in summary["latency"]["per_stage_ms"].items()])
    for name in ("retries", "repairs", "fallbacks"):
        _table(name.capitalize(), summary["recovery"][name])
    _table("Verification", summary["verification"]["checks"])
    return summary


def _render_ranks(summary: dict[str, Any]) -> None:
    tables = summary["rank_tables"]
    st.markdown(f"**Retriever scores and ranks** ({len(tables)} ranked stage(s))")
    if not tables:
        st.caption("none recorded")
        return
    labels = [f"{i}. {t['stage_id'] or '-'} | {t['event']} | {t['ranker']}" for i, t in enumerate(tables, start=1)]
    picked = st.selectbox("Ranked stage", labels)
    st.dataframe(tables[labels.index(picked)]["rows"], **_FULL_WIDTH)
    if summary["fused_ranks"]:
        st.dataframe([{"doc_id": k, **v} for k, v in summary["fused_ranks"].items()], **_FULL_WIDTH)


__all__ = ["load_runs", "render_run_detail", "render_run_list"]
