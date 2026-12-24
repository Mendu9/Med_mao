"""Adapters: the existing execution records, projected into RE-1. No second ledger.

RE-1 is the canonical execution record; it does not replace the records the system already
keeps, it projects them. Each adapter here reads an existing record and returns an RE-1
:class:`~mao.observability.run_event.Run`; none of those records, and none of the code that
writes them, is changed (MAO-P2-GD RUNREC / CONTROL, frozen):

* :func:`trace_to_run` - :class:`mao.schemas.trace.TraceSchema` (one per request, emitted by
  ``mao/api/tracing.py``) -> a ``request`` run;
* :func:`staged_record_to_run` - a ``StagedRunRecord`` JSON (``mao/eval/run_record.py``) and its
  per-unit checkpoint JSONL -> a ``benchmark`` run;
* :func:`stage_observations_to_events` - ``StageObservation`` values (``observe_stages`` in
  ``mao/control/trace.py``) -> events. Duck-typed: this package does not import ``mao.control``.

Every adapter has an inverse over its MAPPED fields (``*_mapped_fields``) and the tests prove
``inverse(adapter(x)) == mapped(x)``. Fields RE-1 has no slot for are listed in the ``UNMAPPED``
tables with the reason, and stay in the source record, which is kept.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from mao.observability.recorder import RecordedEvent
from mao.observability.run_event import Run, RunEventError, RunHeader, is_token
from mao.observability.writer import RunWriter

if TYPE_CHECKING:
    from mao.schemas.trace import TraceSchema

_HEX32 = re.compile(r"\A[0-9a-f]{32}\Z")
_HEX40 = re.compile(r"\A[0-9a-f]{40}\Z")
_TOKEN_UNSAFE = re.compile(r"[^A-Za-z0-9_.:@/+-]")

#: The verifier id under which a TraceSchema safety flag becomes a failed verification.
SAFETY_FLAG_VERIFIER = "safety_flag"
#: The retriever id of the whole retrieve() call as TraceSchema summarises it.
TRACE_RETRIEVER_ID = "pipeline.retrieve"

TRACE_MAPPED: Mapping[str, str] = {
    "trace_id": "header.run_id = 'run_' + trace_id (32 lowercase hex)",
    "workflow": "header.workflow and route.selected.route",
    "latency_ms": "run.completed.latency_ms",
    "tool_calls[].tool_id/ok/latency_ms": "tool.called",
    "input_tokens/output_tokens/estimated_cost_usd": "cost.updated totals",
    "safety_flags[]": "verification.completed {verifier_id: 'safety_flag', level: <flag>, passed: false}",
    "retrieval.k / retrieval.hits": "retrieval.started.k / retrieval.completed.n_results (retriever 'pipeline.retrieve'), "
                                    "only when the retrieval observer recorded no retrieval of its own",
}
TRACE_UNMAPPED: Mapping[str, str] = {
    "risk_level": "no RE-1 slot (no header field, no event attribute)",
    "provider/model_id/model_role": "identities.models needs an IDENT-1 revision the TraceSchema does not carry; "
                                    "the caller passes one when the registry has it (W8 IDM-1)",
    "prompt_ref": "no RE-1 slot; IDENT-1 has no prompt kind",
    "policy_version": "IDENT-1 'component:policy/...' needs a digest the trace does not carry",
    "tool_calls[].error": "free text: refused by the content rule",
    "retrieval.index_version/reranker_id/top_score/scorer": "no RE-1 slot on a summary; the retrieval observer "
                                                            "records ranks and scores per stage instead",
    "quality_scores": "no RE-1 slot for a float quality score (verification.completed carries pass/fail only)",
}

CHECKPOINT_MAPPED: Mapping[str, str] = {
    "n (order)": "unit order of checkpoint.written events",
    "query_id": "checkpoint.written.unit_id",
    "fusion_docs": "retrieval.completed.results[].doc_id, rank = position + 1 (stage u<n>.fusion)",
    "fusion_ms": "retrieval.completed.latency_ms (stage u<n>.fusion)",
    "rerank_docs": "rerank.completed.results[].doc_id, rank = position + 1 (stage u<n>.rerank)",
}
CHECKPOINT_UNMAPPED: Mapping[str, str] = {
    "split/domain": "no RE-1 slot; held in the record's subset and in EXP-1 (W9)",
    "rerank_ms": "rerank.completed has no latency attribute; per-event time was not recorded historically",
    "cpu_seconds/rss_bytes/n_chunks/n_unplaceable/arm": "resource and diagnostic fields have no RE-1 slot",
    "record metrics, cost blocks, notes, known_bias": "evaluation results belong to EXP-1 (W9), not the execution record",
}


def _token(value: object) -> str:
    text = str(value)
    if not is_token(text):
        raise RunEventError(f"{text[:40]!r} is not a token")
    return text


def _sanitise(value: object) -> str:
    return _TOKEN_UNSAFE.sub("_", str(value))[:200] or "unrecorded"


def package_identity(package: Any) -> str:
    """IDENT-1 of a retrieval package (``component:package/<id>@<version>#<digest[:12]>``). Duck-typed."""
    return f"component:package/{package.package_id}@{package.version}#{str(package.digest)[:12]}"


def build_run(header: RunHeader | Mapping[str, Any], events: Iterable[RecordedEvent]) -> Run:
    """Assemble and validate a run from recorded events (``seq`` assigned in order)."""
    writer = RunWriter(header, lambda line: None)
    for event in events:
        writer.emit(event.type, event.attrs, stage_id=event.stage_id, ts=event.ts or None)
    return writer.run()


# ---------------------------------------------------------------------------
# TraceSchema -> request run
# ---------------------------------------------------------------------------


def request_run_id(trace_id: str) -> str:
    if not isinstance(trace_id, str) or not _HEX32.match(trace_id):
        raise RunEventError("a request run id is 'run_' + the trace id, which must be 32 lowercase hex")
    return f"run_{trace_id}"


def trace_to_run(
    trace: TraceSchema,
    *,
    started_at: str,
    finished_at: str,
    code: Mapping[str, Any],
    environment: Mapping[str, Any],
    identities: Mapping[str, Any] | None = None,
    recorded: Sequence[RecordedEvent] = (),
    terminal_state: str = "SUCCEEDED",
) -> Run:
    """Project one TraceSchema (plus what the request's recorder captured) into a request run.

    ``terminal_state`` is what happened to the request. It defaults to the only state a request run could record
    before F4-3, so every existing caller and record is unchanged; a streamed request that was refused, failed or
    cancelled after its headers states that instead of a success.
    """
    header = RunHeader(
        run_id=request_run_id(trace.trace_id), kind="request", workflow=_token(trace.workflow),
        started_at=started_at, code=dict(code), environment=dict(environment), identities=dict(identities or {}),
    )
    events: list[RecordedEvent] = [
        RecordedEvent("run.started", ts=started_at),
        RecordedEvent("route.selected", {"route": _token(trace.workflow)}, stage_id="route", ts=started_at),
    ]
    events.extend(recorded)
    observed_retrieval = any(e.type == "retrieval.completed" for e in recorded)
    if trace.retrieval is not None and not observed_retrieval:
        events.append(RecordedEvent("retrieval.started", {"retriever_id": TRACE_RETRIEVER_ID,
                                                          "k": int(trace.retrieval.k)},
                                    stage_id="retrieve", ts=finished_at))
        events.append(RecordedEvent("retrieval.completed", {"retriever_id": TRACE_RETRIEVER_ID,
                                                            "n_results": int(trace.retrieval.hits)},
                                    stage_id="retrieve", ts=finished_at))
    for i, call in enumerate(trace.tool_calls, start=1):
        events.append(RecordedEvent("tool.called", {"tool_id": _token(call.tool_id), "ok": bool(call.ok),
                                                    "latency_ms": float(call.latency_ms)},
                                    stage_id=f"tool.{i}", ts=finished_at))
    for flag in trace.safety_flags:
        events.append(RecordedEvent("verification.completed", {"verifier_id": SAFETY_FLAG_VERIFIER,
                                                               "level": _token(flag), "passed": False},
                                    stage_id="verify", ts=finished_at))
    events.append(RecordedEvent("cost.updated", {"cost_usd_total": float(trace.estimated_cost_usd),
                                                 "input_tokens_total": int(trace.input_tokens),
                                                 "output_tokens_total": int(trace.output_tokens)}, ts=finished_at))
    events.append(RecordedEvent("run.completed", {"terminal_state": terminal_state,
                                                  "latency_ms": float(trace.latency_ms)}, ts=finished_at))
    return build_run(header, events)


def trace_mapped_fields(trace: TraceSchema) -> dict[str, Any]:
    """The TraceSchema fields :func:`trace_to_run` maps, in a comparable form."""
    return {
        "trace_id": trace.trace_id,
        "workflow": trace.workflow,
        "latency_ms": float(trace.latency_ms),
        "tool_calls": [(c.tool_id, bool(c.ok), float(c.latency_ms)) for c in trace.tool_calls],
        "input_tokens": int(trace.input_tokens),
        "output_tokens": int(trace.output_tokens),
        "estimated_cost_usd": float(trace.estimated_cost_usd),
        "safety_flags": list(trace.safety_flags),
        "retrieval": None if trace.retrieval is None else (int(trace.retrieval.k), int(trace.retrieval.hits)),
    }


def run_to_trace_fields(run: Run) -> dict[str, Any]:
    """The inverse of :func:`trace_to_run` over the mapped fields."""
    by_type: dict[str, list[Any]] = {}
    for event in run.events:
        by_type.setdefault(event.type, []).append(event)
    cost = by_type["cost.updated"][-1].attrs
    started = [e for e in by_type.get("retrieval.started", []) if e.attrs.get("retriever_id") == TRACE_RETRIEVER_ID]
    completed = [e for e in by_type.get("retrieval.completed", []) if e.attrs.get("retriever_id") == TRACE_RETRIEVER_ID]
    return {
        "trace_id": run.run_id[len("run_"):],
        "workflow": run.header.workflow,
        "latency_ms": float(by_type["run.completed"][-1].attrs["latency_ms"]),
        "tool_calls": [(e.attrs["tool_id"], e.attrs["ok"], float(e.attrs["latency_ms"]))
                       for e in by_type.get("tool.called", [])],
        "input_tokens": cost["input_tokens_total"],
        "output_tokens": cost["output_tokens_total"],
        "estimated_cost_usd": float(cost["cost_usd_total"]),
        "safety_flags": [e.attrs["level"] for e in by_type.get("verification.completed", [])
                         if e.attrs.get("verifier_id") == SAFETY_FLAG_VERIFIER],
        "retrieval": (started[0].attrs["k"], completed[0].attrs["n_results"]) if started and completed else None,
    }


# ---------------------------------------------------------------------------
# StagedRunRecord + checkpoint -> benchmark run
# ---------------------------------------------------------------------------


def replay_key(provenance: Mapping[str, object], unit_id: str) -> str:
    """The unit's replay identity, computed exactly as ``mao.control.trace.replay_key`` does.

    Re-derived here because nothing outside ``mao/control`` may import it (the request-path
    boundary); ``tests/observability/test_adapters.py`` pins the two to the same value.
    """
    canonical = json.dumps({"provenance": provenance, "unit": unit_id}, sort_keys=True, ensure_ascii=True)
    return "rk_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def split_git_sha(value: object) -> dict[str, Any]:
    """``'<sha>'`` or ``'<sha>-dirty'`` -> RE-1 ``code``. A value that is not a sha is refused."""
    text = str(value or "").strip().lower()
    dirty = text.endswith("-dirty")
    sha = text[: -len("-dirty")] if dirty else text
    if not _HEX40.match(sha):
        raise RunEventError(f"{str(value)[:50]!r} is not a git sha")
    return {"git_sha": sha, "dirty": dirty}


def model_identity(model_id: object, revision: object, *, provider: str = "hf") -> str | None:
    """IDENT-1 for a model pinned to a 40-hex revision; ``None`` for a floating one (IDENT-1 refuses it)."""
    rev = str(revision or "")
    if not _HEX40.match(rev) or not is_token(str(model_id)):
        return None
    return f"model:{provider}/{model_id}@{rev}"


def benchmark_identity(benchmark_id: object, fingerprint: object) -> str:
    return f"benchmark:{_token(benchmark_id)}#{fingerprint}"


def record_run_id(record: Mapping[str, Any], label: str = "") -> str:
    """A deterministic run id for an imported record: 32 hex of the sha256 of its canonical JSON."""
    body = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "run_" + hashlib.sha256((label + "|" + body).encode("utf-8")).hexdigest()[:32]


def checkpoint_events(
    lines: Sequence[Mapping[str, Any]],
    *,
    ts: str,
    fusion_retriever: str,
    reranker_id: str | None,
    provenance: Mapping[str, object] | None,
) -> tuple[list[RecordedEvent], float]:
    """Per-unit events for a checkpoint, and the summed per-unit latency (ms)."""
    events: list[RecordedEvent] = []
    total_ms = 0.0
    for line in lines:
        n = int(line["n"])
        unit = _token(line["query_id"])
        fusion_docs = [str(d) for d in line.get("fusion_docs") or []]
        fusion_ms = line.get("fusion_ms")
        attrs: dict[str, Any] = {
            "retriever_id": fusion_retriever,
            "n_results": len(fusion_docs),
            "results": [{"doc_id": _token(d), "rank": r} for r, d in enumerate(fusion_docs, start=1)],
        }
        if isinstance(fusion_ms, (int, float)):
            attrs["latency_ms"] = float(fusion_ms)
        events.append(RecordedEvent("retrieval.completed", attrs, stage_id=f"u{n:04d}.fusion", ts=ts))
        if "rerank_docs" in line and reranker_id is not None:
            rerank_docs = [str(d) for d in line.get("rerank_docs") or []]
            events.append(RecordedEvent("rerank.completed", {
                "reranker_id": reranker_id,
                "results": [{"doc_id": _token(d), "rank": r} for r, d in enumerate(rerank_docs, start=1)],
            }, stage_id=f"u{n:04d}.rerank", ts=ts))
        checkpoint: dict[str, Any] = {"unit_id": unit}
        if provenance is not None:
            checkpoint["replay_key"] = replay_key(provenance, unit)
        events.append(RecordedEvent("checkpoint.written", checkpoint, stage_id=f"u{n:04d}.checkpoint", ts=ts))
        last_ms = line.get("rerank_ms", fusion_ms)
        if isinstance(last_ms, (int, float)):
            total_ms += float(last_ms)
    return events, total_ms


def environment_from_threads(threads: Mapping[str, Any], *, device: object, library_versions: Mapping[str, Any],
                             host_class: str = "unrecorded") -> dict[str, Any]:
    return {
        "device": str(device),
        "omp_num_threads": _sanitise(threads.get("OMP_NUM_THREADS", "unrecorded")),
        "torch_num_threads": int(threads.get("torch_num_threads", 0)),
        "python": str(library_versions.get("python", "0.0.0")),
        "platform": _sanitise(library_versions.get("platform", "unrecorded")),
        "host_class": host_class,
    }


def staged_record_to_run(
    record: Mapping[str, Any],
    checkpoint: Sequence[Mapping[str, Any]],
    *,
    started_at: str,
    workflow: str = "retrieval_benchmark",
    host_class: str = "unrecorded",
) -> Run:
    """Project a ``StagedRunRecord`` JSON and its checkpoint into a benchmark run.

    The unit events carry the query id (``checkpoint.written.unit_id``), the fusion-stage list and
    the rerank-stage list, each ranked, the fusion latency, and the unit's replay key under the
    record's provenance. A checkpoint that covers every declared unit ends in ``run.completed``;
    a partial one (an interrupted run) has no terminal event.
    """
    provenance = record["provenance"]
    reranker = provenance.get("reranker") or {}
    reranker_ident = model_identity(reranker.get("model_id"), reranker.get("revision"))
    embedding = provenance.get("embedding") or {}
    models = [m for m in (model_identity(embedding.get("model_id"), embedding.get("revision")), reranker_ident) if m]
    identities: dict[str, Any] = {"benchmark": benchmark_identity(record["benchmark_id"], record["benchmark_fingerprint"])}
    if models:
        identities["models"] = models
    header = RunHeader(
        run_id=record_run_id(record), kind="benchmark", workflow=workflow, started_at=started_at,
        code=split_git_sha(provenance["git_sha"]),
        environment=environment_from_threads(provenance.get("threads") or {}, device=provenance.get("device", "cpu"),
                                             library_versions=provenance.get("library_versions") or {},
                                             host_class=host_class),
        identities=identities,
    )
    reranker_id = reranker_ident or _sanitise(reranker.get("model_id", "reranker"))
    unit_events, total_ms = checkpoint_events(checkpoint, ts=started_at, fusion_retriever="pipeline.fusion",
                                              reranker_id=reranker_id, provenance=provenance)
    events = [RecordedEvent("run.started", ts=started_at), *unit_events]
    declared = list(record.get("subset", {}).get("query_ids") or [])
    if declared and sorted(str(line["query_id"]) for line in checkpoint) == sorted(declared):
        events.append(RecordedEvent("run.completed", {"terminal_state": "SUCCEEDED", "latency_ms": total_ms},
                                    ts=started_at))
    return build_run(header, events)


def run_to_checkpoint_fields(run: Run) -> list[dict[str, Any]]:
    """The inverse of the checkpoint projection over the mapped fields, one dict per unit, in order."""
    units: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for event in run.events:
        if not event.stage_id or not event.stage_id.startswith("u"):
            continue
        unit, _, stage = event.stage_id.partition(".")
        row = units.setdefault(unit, {})
        if unit not in order:
            order.append(unit)
        if event.type == "retrieval.completed":
            row["fusion_docs"] = [r["doc_id"] for r in sorted(event.attrs["results"], key=lambda r: r["rank"])]
            if "latency_ms" in event.attrs:
                row["fusion_ms"] = event.attrs["latency_ms"]
        elif event.type == "rerank.completed":
            row["rerank_docs"] = [r["doc_id"] for r in sorted(event.attrs["results"], key=lambda r: r["rank"])]
        elif event.type == "checkpoint.written":
            row["query_id"] = event.attrs["unit_id"]
    return [{"n": int(u[1:]), **units[u]} for u in order]


def checkpoint_mapped_fields(lines: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for line in lines:
        row: dict[str, Any] = {"n": int(line["n"]), "query_id": line["query_id"],
                               "fusion_docs": list(line.get("fusion_docs") or [])}
        if isinstance(line.get("fusion_ms"), (int, float)):
            row["fusion_ms"] = float(line["fusion_ms"])
        if "rerank_docs" in line:
            row["rerank_docs"] = list(line.get("rerank_docs") or [])
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# StageObservation -> events
# ---------------------------------------------------------------------------


def stage_observations_to_events(observations: Iterable[Any], *, ts: str) -> list[RecordedEvent]:
    """``StageObservation(task_id, stage, n_items, elapsed_ms)`` values -> ``retrieval.completed`` events.

    ``stage_id`` is ``<task_id>/<i>.<stage>`` (``i`` counts observations, so a task that retrieves
    twice keeps both), ``retriever_id`` is ``pipeline.<stage>``, ``n_results`` the count and
    ``latency_ms`` the observed elapsed time (from the start of that ``retrieve()`` call, as the seam
    reports it).
    """
    events = []
    for i, obs in enumerate(observations, start=1):
        events.append(RecordedEvent("retrieval.completed", {
            "retriever_id": f"pipeline.{_token(obs.stage)}", "n_results": int(obs.n_items),
            "latency_ms": float(obs.elapsed_ms),
        }, stage_id=f"{_token(obs.task_id)}/{i}.{_token(obs.stage)}", ts=ts))
    return events


def events_to_stage_observations(events: Iterable[Any]) -> list[tuple[str, str, int, float]]:
    """The inverse: ``(task_id, stage, n_items, elapsed_ms)`` per projected observation, in order."""
    out = []
    for event in events:
        if event.type != "retrieval.completed" or not event.stage_id or "/" not in event.stage_id:
            continue
        task_id, _, rest = event.stage_id.rpartition("/")
        _, _, stage = rest.partition(".")
        out.append((task_id, stage, int(event.attrs["n_results"]), float(event.attrs["latency_ms"])))
    return out


__all__ = [
    "CHECKPOINT_MAPPED",
    "CHECKPOINT_UNMAPPED",
    "SAFETY_FLAG_VERIFIER",
    "TRACE_MAPPED",
    "TRACE_UNMAPPED",
    "benchmark_identity",
    "build_run",
    "checkpoint_events",
    "checkpoint_mapped_fields",
    "environment_from_threads",
    "events_to_stage_observations",
    "model_identity",
    "package_identity",
    "record_run_id",
    "replay_key",
    "request_run_id",
    "run_to_checkpoint_fields",
    "run_to_trace_fields",
    "split_git_sha",
    "stage_observations_to_events",
    "staged_record_to_run",
    "trace_mapped_fields",
    "trace_to_run",
]
