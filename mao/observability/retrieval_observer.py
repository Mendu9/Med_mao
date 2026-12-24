"""Retrieval-stage events through the existing stage-observer seam (``pipeline.set_stage_observer``).

The seam is unchanged: ``retrieve()`` calls the installed observer with ``(stage, chunks,
elapsed)`` after each stage has finished with its list. :class:`RetrievalStageObserver` reads
those lists - never writes them - and records, into the request's bound recorder
(:mod:`mao.observability.recorder`):

* ``fusion`` -> ``retrieval.completed`` (retriever id, n, latency, and per candidate: doc id,
  chunk id, rank, raw score, score scale - the C3 result fields the legs stamp) and, when graph-leg
  candidates are present, ``expansion.applied`` with their count;
* ``rerank`` -> ``rerank.completed`` (reranker id, per result: doc id, rank, score) and
  ``evidence.selected`` (n, doc ids, sources).

Identifiers only (C1 doc id, C2 chunk id, source tokens), never text; a value that is not a token
is left out rather than written. The previous observer (a benchmark runner, ``observe_stages``)
is called FIRST and exactly as before, so a failure there propagates as it always did; everything
this observer does after that is wrapped so that it cannot fail, slow into an exception, or change
a request. With no recorder bound it only forwards.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mao.observability.recorder import RunRecorder, current_recorder
from mao.observability.run_event import is_token

StageObserver = Callable[[str, Sequence[Any], float], None]

#: Results written per stage. The fused list is read to the package depth (100); the whole list
#: is what the explorer's rank tables show, so the bound is generous but finite.
MAX_RESULTS = 200
GRAPH_RETRIEVER_PREFIX = "graph."
_UNCALIBRATED = "uncalibrated"


def _field(item: Any, key: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(key)
    metadata = getattr(item, "metadata", None)
    if isinstance(metadata, Mapping):
        return metadata.get(key)
    return None


def _score(item: Any) -> float | None:
    raw = item.get("score") if isinstance(item, Mapping) else getattr(item, "score", None)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def _doc_id(item: Any) -> str | None:
    for key in ("doc_id", "source"):
        value = _field(item, key)
        if isinstance(value, str) and is_token(value):
            return value
    return None


def fusion_stage_events(chunks: Sequence[Any], elapsed_s: float) -> list[tuple[str, dict[str, Any]]]:
    retrievers = {r for r in (_field(c, "retriever_id") for c in chunks) if isinstance(r, str) and is_token(r)}
    retriever_id = next(iter(retrievers)) if len(retrievers) == 1 else "pipeline.fusion"
    results = []
    for rank, chunk in enumerate(chunks[:MAX_RESULTS], start=1):
        doc_id = _doc_id(chunk)
        if doc_id is None:
            continue
        entry: dict[str, Any] = {"doc_id": doc_id, "rank": rank}
        chunk_id = _field(chunk, "chunk_id")
        if isinstance(chunk_id, str) and is_token(chunk_id):
            entry["chunk_id"] = chunk_id
        score = _score(chunk)
        if score is not None:
            entry["raw_score"] = score
        scale = _field(chunk, "score_scale")
        if isinstance(scale, str) and is_token(scale):
            entry["score_scale"] = scale
        results.append(entry)
    events: list[tuple[str, dict[str, Any]]] = [("retrieval.completed", {
        "retriever_id": retriever_id, "n_results": len(chunks), "latency_ms": max(0.0, elapsed_s * 1000.0),
        "results": results,
    })]
    graph = sum(1 for c in chunks if str(_field(c, "retriever_id") or "").startswith(GRAPH_RETRIEVER_PREFIX))
    if graph:
        events.append(("expansion.applied", {"kind": "graph", "n_results_contributed": graph}))
    return events


def rerank_stage_events(chunks: Sequence[Any]) -> list[tuple[str, dict[str, Any]]]:
    scorers = {getattr(c, "scorer", None) for c in chunks}
    scorer = next(iter(scorers)) if len(scorers) == 1 else None
    reranker_id = "rerank.passthrough" if scorer == _UNCALIBRATED else (
        f"rerank.{scorer}" if isinstance(scorer, str) and is_token(f"rerank.{scorer}") else "rerank.mixed")
    results = []
    doc_ids: list[str] = []
    sources: list[str] = []
    for rank, chunk in enumerate(chunks[:MAX_RESULTS], start=1):
        doc_id = _doc_id(chunk)
        if doc_id is None:
            continue
        entry: dict[str, Any] = {"doc_id": doc_id, "rank": rank}
        score = _score(chunk)
        if score is not None:
            entry["score"] = score
        results.append(entry)
        doc_ids.append(doc_id)
        source = _field(chunk, "source")
        if isinstance(source, str) and is_token(source) and source not in sources:
            sources.append(source)
    return [
        ("rerank.completed", {"reranker_id": reranker_id, "results": results}),
        ("evidence.selected", {"n_items": len(chunks), "doc_ids": doc_ids, "sources": sources}),
    ]


def stage_events(stage: str, chunks: Sequence[Any], elapsed_s: float) -> list[tuple[str, dict[str, Any]]]:
    if stage == "fusion":
        return fusion_stage_events(chunks, elapsed_s)
    if stage == "rerank":
        return rerank_stage_events(chunks)
    return []


class RetrievalStageObserver:
    """A stage observer that chains *previous* and records RE-1 events into the bound recorder."""

    def __init__(self, previous: StageObserver | None) -> None:
        self.previous = previous
        self.failures = 0

    def __call__(self, stage: str, chunks: Sequence[Any], elapsed: float) -> None:
        if self.previous is not None:
            self.previous(stage, chunks, elapsed)  # unchanged semantics for the chained observer
        try:
            recorder: RunRecorder | None = current_recorder()
            if recorder is None:
                return
            for event_type, attrs in stage_events(stage, chunks, elapsed):
                recorder.record(event_type, attrs, stage_id=f"retrieve.{stage}")
        except Exception:  # noqa: BLE001 - observation must never fail or alter retrieval
            self.failures += 1


_install_lock = threading.Lock()


def install() -> Callable[[], None]:
    """Install the observer on the pipeline seam, chaining whatever is there. Returns the uninstaller.

    The uninstaller restores the previous observer only if this one is still the installed one; if
    something was installed on top in the meantime it leaves that in place and does nothing (it
    must not restore a stale observer over a live one).
    """
    from mao.rag.retrieval import pipeline

    with _install_lock:
        observer = RetrievalStageObserver(None)
        observer.previous = pipeline.set_stage_observer(observer)

    def uninstall() -> None:
        with _install_lock:
            current = pipeline.set_stage_observer(observer.previous)
            if current is not observer:
                pipeline.set_stage_observer(current)

    return uninstall


__all__ = ["RetrievalStageObserver", "fusion_stage_events", "install", "rerank_stage_events", "stage_events"]
