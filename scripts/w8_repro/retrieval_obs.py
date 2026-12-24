"""Retrieval integrity by positive observation (protocol 1.2.8: Retrieval integrity, Qdrant observation scope,
Content-free diagnostics, graph identity check 1).

The frozen path can fail without raising (``native_hybrid_search`` returns ``[]``; ``_expand_query`` swallows
expansion errors; ``load_graph`` returns an empty graph). This module observes, outside the pinned files and only
inside one scoped unit (a preflight unit, a scoring pass or a package-guard check):

* pass-through class-level wrappers of ``QdrantClient.query_points`` and ``QdrantClient.get_aliases``;
* pass-through wrappers of the module attributes ``mao.rag.retrieval.graph.load_graph`` and
  ``mao.rag.ontology_loader.build_synonym_map`` (resolved at call time by the pinned code);
* a content-free handler on the two retrieval loggers (template only; formatted messages discarded);
* a fresh ``RunRecorder`` bound around each query for ``fallback`` events.

Every wrapper passes the same arguments, returns the same object or re-raises the same exception object, and is
removed in ``finally`` on every exit path.
"""
from __future__ import annotations

import contextlib
import logging
import os
import subprocess
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts.w8_repro.failures import FailureKind, classify_vector, describe

GRAPH_REL = "mao/data/entity_graph.json"
GRAPH_BLOB_92EE54D = "28c402dcddb5627a4f8fadc02eaab3a107609603"
GRAPH_SHA256_92EE54D = "24a5cc2b0f7402e6b182d31e05c427100ebcd96849dc9afb5cc9eff25029ff57"
REPO = Path(__file__).resolve().parents[2]
_LOGGERS = ("mao.rag.retrieval.graph", "mao.rag.retrieval.hybrid")
_EXPANSION_FAILED = "Ontology query expansion failed"
_HYBRID_FAILED = "native hybrid search failed"


class _TemplateHandler(logging.Handler):
    """Keeps only (logger, level, message template); the formatted message is never stored."""

    def __init__(self, sink: list[dict[str, Any]]) -> None:
        super().__init__(level=logging.DEBUG)
        self.sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        template = record.msg if isinstance(record.msg, str) else type(record.msg).__name__
        self.sink.append({"logger": record.name, "level": record.levelname, "template": template})


@dataclass
class QueryObservation:
    qid: str
    load_graph_calls: list[int] = field(default_factory=list)       # node counts returned
    load_graph_errors: int = 0
    synonym_map_sizes: list[int] = field(default_factory=list)
    synonym_map_errors: int = 0
    query_points: list[dict[str, Any]] = field(default_factory=list)  # {"ok", "points"} or {"ok": False, "kind"...}
    log_records: list[dict[str, Any]] = field(default_factory=list)
    fallback_events: int = 0
    recorder_refused: int = 0
    recorder_dropped: int = 0
    ranking_len: int = -1
    raised: str | None = None  # D-03 v1: the PackageUnavailable classification (or type) when the query raised

    def problems(self) -> list[str]:
        out: list[str] = []
        if not self.load_graph_calls or self.load_graph_errors or any(n <= 0 for n in self.load_graph_calls):
            out.append("check2: graph not loaded with >0 nodes inside the expansion")
        if not self.synonym_map_sizes or self.synonym_map_errors:
            out.append("check2: synonym map did not return normally")
        if any(r["template"].startswith(_EXPANSION_FAILED) for r in self.log_records):
            out.append("check2: expansion failure was swallowed")
        if len(self.query_points) != 1 or not self.query_points[0].get("ok") or \
                int(self.query_points[0].get("points", 0)) < 1:
            out.append("check3: not exactly one successful query_points call with points")
        if any(r["template"].startswith(_HYBRID_FAILED) for r in self.log_records):
            out.append("check3: hybrid search failure was swallowed")
        if self.fallback_events or self.recorder_refused or self.recorder_dropped:
            out.append("check3: fallback event or recorder refusal/drop")
        if self.ranking_len < 1:
            out.append("check4: empty ranking")
        return out

    def failure_cause(self) -> FailureKind | None:
        """The observed cause when a check failed: an infrastructure class from the vector store, else None."""
        kinds = [FailureKind(r["kind"]) for r in self.query_points if not r.get("ok") and r.get("kind")]
        if kinds:
            return kinds[0]
        # D-03 v1: the leg raises PackageUnavailable instead of returning []; a transient one is transport
        return FailureKind.TRANSPORT if self.raised == "transient" else None

    def to_json(self) -> dict[str, Any]:
        return {"qid": self.qid, "load_graph_nodes": self.load_graph_calls, "synonym_map_sizes":
                self.synonym_map_sizes, "query_points": self.query_points, "log": self.log_records,
                "fallback_events": self.fallback_events, "ranking_len": self.ranking_len, "raised": self.raised,
                "problems": self.problems()}


@dataclass
class Observer:
    current: QueryObservation | None = None
    guard_calls: list[dict[str, Any]] = field(default_factory=list)  # get_aliases outcomes
    queries: list[QueryObservation] = field(default_factory=list)


@contextlib.contextmanager
def observe(observer: Observer) -> Iterator[Observer]:
    """Install the wrappers for exactly one unit; always restored in ``finally``."""
    from qdrant_client.qdrant_client import QdrantClient  # the defining module: always the real class

    import mao.rag.ontology_loader as ontology
    import mao.rag.retrieval.graph as graph

    orig_qp = QdrantClient.__dict__["query_points"]
    orig_ga = QdrantClient.__dict__["get_aliases"]
    orig_lg = graph.load_graph
    orig_sm = ontology.build_synonym_map
    sink: list[dict[str, Any]] = []
    handler = _TemplateHandler(sink)
    loggers = [logging.getLogger(n) for n in _LOGGERS]
    levels = [lg.level for lg in loggers]

    def query_points(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            result = orig_qp(self, *args, **kwargs)
        except Exception as exc:
            if observer.current is not None:
                observer.current.query_points.append({"ok": False, "kind": classify_vector(exc).value,
                                                      "exception": describe(exc).to_json()})
            raise
        if observer.current is not None:
            observer.current.query_points.append({"ok": True, "points": len(getattr(result, "points", []) or [])})
        return result

    def get_aliases(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            result = orig_ga(self, *args, **kwargs)
        except Exception as exc:
            observer.guard_calls.append({"ok": False, "kind": classify_vector(exc).value,
                                         "exception": describe(exc).to_json()})
            raise
        observer.guard_calls.append({"ok": True})
        return result

    def load_graph(*args: Any, **kwargs: Any) -> Any:
        try:
            g = orig_lg(*args, **kwargs)
        except Exception:
            if observer.current is not None:
                observer.current.load_graph_errors += 1
            raise
        if observer.current is not None:
            observer.current.load_graph_calls.append(int(g.number_of_nodes()))
        return g

    def build_synonym_map(*args: Any, **kwargs: Any) -> Any:
        try:
            m = orig_sm(*args, **kwargs)
        except Exception:
            if observer.current is not None:
                observer.current.synonym_map_errors += 1
            raise
        if observer.current is not None:
            observer.current.synonym_map_sizes.append(len(m))
        return m

    query_points.__wrapped__ = orig_qp  # type: ignore[attr-defined]
    try:
        QdrantClient.query_points = query_points  # type: ignore[method-assign]
        QdrantClient.get_aliases = get_aliases  # type: ignore[method-assign]
        graph.load_graph = load_graph
        ontology.build_synonym_map = build_synonym_map
        for lg in loggers:
            lg.addHandler(handler)
            lg.setLevel(logging.DEBUG)
        observer._sink = sink  # type: ignore[attr-defined]
        yield observer
    finally:
        QdrantClient.query_points = orig_qp  # type: ignore[method-assign]
        QdrantClient.get_aliases = orig_ga  # type: ignore[method-assign]
        graph.load_graph = orig_lg
        ontology.build_synonym_map = orig_sm
        for lg, level in zip(loggers, levels, strict=True):
            lg.removeHandler(handler)
            lg.setLevel(level)


def observed_query(observer: Observer, qid: str, run: Callable[[], Sequence[str]]) -> tuple[list[str],
                                                                                          QueryObservation]:
    """Run one query under observation with a fresh bound recorder; returns (ranking, observation)."""
    from mao.observability.recorder import RunRecorder, bind

    obs = QueryObservation(qid)
    sink: list[dict[str, Any]] = observer._sink  # type: ignore[attr-defined]
    start = len(sink)
    observer.current = obs
    recorder = RunRecorder(kind="benchmark")
    ranking: list[str] = []
    try:
        with bind(recorder):
            ranking = list(run())
    except Exception as exc:
        # D-03 v1 (SR-01): a package failure now raises instead of returning []. The observation is still
        # recorded (finally), so the unit classifies it (transport stays TRANSPORT, not UNCLASSIFIABLE).
        obs.raised = getattr(exc, "classification", None) or type(exc).__name__
        raise
    finally:
        observer.current = None
        obs.log_records = sink[start:]
        obs.fallback_events = sum(1 for e in recorder.events if e.type == "fallback")
        obs.recorder_refused = int(recorder.refused)
        obs.recorder_dropped = int(recorder.dropped)
        obs.ranking_len = len(ranking)
        observer.queries.append(obs)
    return ranking, obs


def check_graph_identity(env: dict[str, str] | None = None) -> list[str]:
    """Check 1: enabled exactly as the pinned load_graph decides; file = pinned blob; >0 nodes."""
    from mao.rag.graph_builder import GRAPH_PATH, load_graph

    environment = os.environ if env is None else env
    problems: list[str] = []
    if environment.get("MAO_DISABLE_GRAPH", "0") == "1":
        problems.append('MAO_DISABLE_GRAPH is "1"')
    path = Path(GRAPH_PATH)
    if not path.is_file():
        return [*problems, "graph file missing"]
    blob = subprocess.run(["git", "hash-object", f"--path={GRAPH_REL}", str(path)], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout.strip()
    if blob != GRAPH_BLOB_92EE54D:
        problems.append("graph file blob id differs from 92ee54d")
    if not problems and load_graph().number_of_nodes() <= 0:
        problems.append("graph has 0 nodes")
    return problems


__all__ = ["GRAPH_BLOB_92EE54D", "GRAPH_SHA256_92EE54D", "Observer", "QueryObservation", "check_graph_identity",
           "observe", "observed_query"]
