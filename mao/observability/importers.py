"""Import the tracked W4-W7S1 run records and checkpoints into RE-1, for inspection (W10 / O1X).

The historical records under ``reports/`` are history: read, never edited (MAO-P2-GD
``read_only_for_all_waves``). Each importer here projects one record family into RE-1 runs in
memory; :mod:`scripts.w10_import_runs` can write them to a run directory for the Run Explorer. No
record is changed and nothing is imported that RE-1 cannot state honestly:

* a record that names the code that produced it (``git_sha``) keeps it; one that does not (W7S1)
  takes the commit that first tracked it with ``dirty: true`` - "not exactly this tree" - so it is
  never claimed clean (W10-D4);
* RE-1 requires a measuring run's pinned thread count (W7-R5). A record with none is listed in
  :data:`NOT_IMPORTED` with the reason instead of being given one.

The catalogue (:data:`SOURCES`) is fixed: these files are history and do not change.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mao.observability.adapters import (
    benchmark_identity,
    build_run,
    checkpoint_events,
    environment_from_threads,
    model_identity,
    record_run_id,
    split_git_sha,
    staged_record_to_run,
)
from mao.observability.recorder import RecordedEvent
from mao.observability.run_event import Run, RunHeader

#: ``python`` / ``platform`` of a record that did not record them (the RE-1 shape needs a value).
UNRECORDED_PYTHON = "0.0.0"
UNRECORDED = "unrecorded"
#: A W7S1 arm key: ``A``-``E``, optionally ``@<weight>``. Other keys (seeds, graph, normalisation terms) are not lists of results.
_W7S1_ARM = re.compile(r"\A[A-E](?:@[0-9.]+)?\Z")


@dataclass(frozen=True)
class HistoricalSource:
    """One tracked record. ``tracked_at_*`` is used only when the record names no code or time itself."""

    source_id: str
    wave: str
    family: str
    path: str
    tracked_at_sha: str | None = None
    tracked_at_utc: str | None = None
    checkpoint: str | None = None


SOURCES: tuple[HistoricalSource, ...] = (
    # The serial incumbent baseline every W4-W7 ablation's reproduction check compares against.
    HistoricalSource("baseline", "baseline", "staged_record", "reports/baseline.json",
                     tracked_at_utc="2026-09-23T07:43:53Z", checkpoint="reports/baseline.checkpoint.jsonl"),
    HistoricalSource("w4.graph_ablation", "W4", "fusion_ablation", "reports/w4/graph/ablation/ablation.json"),
    HistoricalSource("w4.graph_ablation_noise", "W4", "fusion_ablation",
                     "reports/w4/graph/ablation_noise_hashseed12345/ablation.json"),
    HistoricalSource("w6.repeatability_0", "W6", "fusion_ablation", "reports/w6/w60/repeatability/hashseed_0/ablation.json"),
    HistoricalSource("w6.repeatability_1", "W6", "fusion_ablation", "reports/w6/w60/repeatability/hashseed_1/ablation.json"),
    HistoricalSource("w6.repeatability_12345", "W6", "fusion_ablation",
                     "reports/w6/w60/repeatability/hashseed_12345/ablation.json"),
    HistoricalSource("w7.incumbent_fusion", "W7", "fusion_ablation", "reports/w7/incumbent/fusion/ablation.json"),
    HistoricalSource("w7.incumbent_rerank", "W7", "incumbent_rerank", "reports/w7/incumbent/rerank/incumbent_rerank.json"),
    HistoricalSource("w7s1.ablation_lists", "W7S1", "w7s1_ablation_lists", "reports/w7s1/ablation/lists.json",
                     tracked_at_sha="ed631a9677b2ecc771007d9884b7ee32a2213be5", tracked_at_utc="2026-09-26T20:50:56Z"),
    HistoricalSource("w7s1.sufficiency_served", "W7S1", "w7s1_served", "reports/w7s1/sufficiency/served.json",
                     tracked_at_sha="49abac1ce2a12c6bc555dc47b47cd42f8a4a29f3", tracked_at_utc="2026-09-26T21:11:57Z"),
)

#: Tracked records that are NOT imported, and why. Aggregate reports (per-arm metrics, no per-unit
#: execution) are results, not runs: they belong to EXP-1 (W9), not the execution record.
NOT_IMPORTED: Mapping[str, str] = {
    "reports/w7s1/rerank/lists.json": "no thread count recorded; RE-1 refuses a measuring run without one (W7-R5)",
    "reports/w4/chunking, w4/sparse, w5/*, w6/fusion, w6/rerank, w7/eval/*":
        "aggregate benchmark reports (per-arm metrics, no per-unit execution record)",
    "reports/w6/rerank/scores, w7/eval/scores, w7s1/rerank/scores_medcpt": "score caches keyed by pair, not runs",
    "reports/w7s1/evalset, judgments, graph": "datasets and judgments, not executions",
}


@dataclass(frozen=True)
class ImportedRun:
    source_id: str
    wave: str
    label: str
    run: Run


def _json(repo: Path, path: str) -> Any:
    return json.loads((repo / path).read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _checkpoint_path(repo: Path, record_path: str, named: str) -> Path:
    """A checkpoint named repo-relative, or relative to its record (the W4 noise run names it so)."""
    direct = repo / named
    return direct if direct.is_file() else (repo / record_path).parent / named


def _recorded_code(source: HistoricalSource) -> dict[str, Any]:
    if source.tracked_at_sha is None:
        raise ValueError(f"{source.source_id} names no code and has no tracked-at commit")
    return {"git_sha": source.tracked_at_sha, "dirty": True}


def _env(threads: Mapping[str, Any], device: object = "cpu", versions: Mapping[str, Any] | None = None) -> dict[str, Any]:
    versions = versions or {"python": UNRECORDED_PYTHON, "platform": UNRECORDED}
    return environment_from_threads(threads, device=device, library_versions=versions)


# ---------------------------------------------------------------------------
# One importer per record family
# ---------------------------------------------------------------------------


def import_staged_record(repo: Path, source: HistoricalSource) -> list[ImportedRun]:
    """A ``StagedRunRecord`` and its checkpoint, through the O1A adapter unchanged."""
    assert source.checkpoint is not None and source.tracked_at_utc is not None
    record = _json(repo, source.path)
    run = staged_record_to_run(record, _jsonl(repo / source.checkpoint), started_at=source.tracked_at_utc)
    return [ImportedRun(source.source_id, source.wave, "baseline", run)]


def import_fusion_ablation(repo: Path, source: HistoricalSource) -> list[ImportedRun]:
    """A ``mao.eval.fusion_ablation`` record: one benchmark run per arm, from that arm's checkpoint."""
    record = _json(repo, source.path)
    provenance = record["provenance"]
    started = record["generated_utc"]
    declared = sorted(str(q) for q in record["subset"]["query_ids"])
    out = []
    for arm in record["arms"]:
        name = str(arm["name"])
        lines = _jsonl(_checkpoint_path(repo, source.path, record["results"][name]["checkpoint"]))
        header = RunHeader(
            run_id=record_run_id(record, label=name), kind="benchmark", workflow="fusion_ablation", started_at=started,
            code=split_git_sha(provenance["git_sha"]),
            environment=_env(provenance["threads"], provenance.get("device", "cpu"), provenance.get("library_versions")),
            identities={"benchmark": benchmark_identity(record["benchmark"]["benchmark_id"],
                                                        record["benchmark"]["fingerprint"])},
        )
        events, total_ms = checkpoint_events(lines, ts=started, fusion_retriever=f"ablation.{name}",
                                             reranker_id=None, provenance=provenance)
        events = [RecordedEvent("run.started", ts=started), *events]
        if sorted(str(line["query_id"]) for line in lines) == declared:
            events.append(RecordedEvent("run.completed", {"terminal_state": "SUCCEEDED", "latency_ms": total_ms},
                                        ts=started))
        out.append(ImportedRun(source.source_id, source.wave, name, build_run(header, events)))
    return out


def import_incumbent_rerank(repo: Path, source: HistoricalSource) -> list[ImportedRun]:
    """The W7 incumbent rerank record: per query the fusion list, the reranked list with scores."""
    record = _json(repo, source.path)
    started = record["generated_utc"]
    reranker = model_identity(record["reranker"]["model"], record["reranker"]["revision"])
    threads = record["threads"]
    subset = record["subset"]
    identities: dict[str, Any] = {"benchmark": benchmark_identity(subset["source_benchmark_id"],
                                                                  subset["source_fingerprint"])}
    if reranker:
        identities["models"] = [reranker]
    header = RunHeader(
        run_id=record_run_id(record, label="incumbent_rerank"), kind="benchmark", workflow="rerank_benchmark",
        started_at=started, code=split_git_sha(record["git_sha"]),
        environment=_env(threads, threads.get("device", "cpu")), identities=identities,
    )
    events = [RecordedEvent("run.started", ts=started)]
    total_ms = 0.0
    for n, query in enumerate(record["queries"], start=1):
        stage = f"u{n:04d}"
        fusion = [str(d) for d in query["fusion_docs"]]
        events.append(RecordedEvent("retrieval.completed", {
            "retriever_id": "pipeline.fusion", "n_results": len(fusion),
            "results": [{"doc_id": d, "rank": r} for r, d in enumerate(fusion, start=1)],
        }, stage_id=f"{stage}.fusion", ts=started))
        scores = query.get("rerank_scores") or []
        results = []
        for r, doc in enumerate(query["rerank_docs"], start=1):
            entry: dict[str, Any] = {"doc_id": str(doc), "rank": r}
            if r <= len(scores):
                entry["score"] = float(scores[r - 1])
            results.append(entry)
        events.append(RecordedEvent("rerank.completed", {"reranker_id": reranker or "rerank.unpinned",
                                                         "results": results}, stage_id=f"{stage}.rerank", ts=started))
        events.append(RecordedEvent("checkpoint.written", {"unit_id": str(query["query_id"])},
                                    stage_id=f"{stage}.checkpoint", ts=started))
        total_ms += float(query.get("total_ms") or 0.0)
    if sorted(str(q["query_id"]) for q in record["queries"]) == sorted(str(q) for q in subset["query_ids"]):
        events.append(RecordedEvent("run.completed", {"terminal_state": "SUCCEEDED", "latency_ms": total_ms},
                                    ts=started))
    return [ImportedRun(source.source_id, source.wave, "incumbent_rerank", build_run(header, events))]


def _w7s1_identities(record: Mapping[str, Any]) -> dict[str, Any]:
    package_id, _, version = str(record["package"]).partition("@")
    package = f"component:package/{package_id}@{version}#{str(record['package_digest'])[:12]}" \
        if "package_digest" in record else None
    identities: dict[str, Any] = {"benchmark": benchmark_identity("w7s1-evalset", record["evalset_sha256"])}
    if package:
        identities["package"] = package
    return identities


def _w7s1_expansion(arm: str, lists: Mapping[str, Any]) -> RecordedEvent | None:
    """Counts only: B normalises seeds through the ontology; C-E expand through the graph (hops, documents).

    ``normalisation_terms`` (query-derived text) and the node ids themselves are not written.
    """
    seeds = len(lists.get("seeds") or [])
    if arm == "B":
        return RecordedEvent("expansion.applied", {"kind": "ontology", "n_entities": seeds})
    graph = (lists.get("graph") or {}).get(arm[:1])
    if not isinstance(graph, Mapping):
        return None
    hop1, hop2 = len(graph.get("hop1") or []), len(graph.get("hop2") or [])
    return RecordedEvent("expansion.applied", {"kind": "graph", "n_entities": seeds, "n_nodes": hop1 + hop2,
                                               "n_hop1": hop1, "n_hop2": hop2,
                                               "n_documents_contributed": len(graph.get("documents") or [])})


def import_w7s1_ablation_lists(repo: Path, source: HistoricalSource) -> list[ImportedRun]:
    """W7S1 ablation lists: one evaluation run per arm (A-E and the weighted C-E variants).

    Arm A carries its raw fused scores; B-E carry their ontology / graph contribution counts. Threads:
    the run was taken "serial, alone, threads 4" (``reports/w7s1/ablation/latency.json``, S1); OMP's
    own setting was not recorded and is written as ``unrecorded``.
    """
    record = _json(repo, source.path)
    started = source.tracked_at_utc or ""
    questions: Mapping[str, Mapping[str, Any]] = record["questions"]
    arms = sorted({arm for lists in questions.values() for arm in lists if _W7S1_ARM.match(arm)})
    out = []
    for arm in arms:
        header = RunHeader(
            run_id=record_run_id(record, label=arm), kind="evaluation", workflow="w7s1_ablation", started_at=started,
            code=_recorded_code(source), environment=_env({"torch_num_threads": 4}),
            identities=_w7s1_identities(record),
        )
        events = [RecordedEvent("run.started", ts=started)]
        for n, (question_id, lists) in enumerate(sorted(questions.items()), start=1):
            docs = [str(d) for d in lists.get(arm) or []]
            scores = lists.get(f"{arm}_scores") or []
            results = []
            for r, doc in enumerate(docs, start=1):
                entry: dict[str, Any] = {"doc_id": doc, "rank": r}
                if r <= len(scores):
                    entry["raw_score"] = float(scores[r - 1])
                results.append(entry)
            events.append(RecordedEvent("retrieval.completed", {"retriever_id": f"w7s1.{arm}", "n_results": len(docs),
                                                                "results": results},
                                        stage_id=f"u{n:04d}.retrieve", ts=started))
            expansion = _w7s1_expansion(arm, lists)
            if expansion is not None:
                events.append(RecordedEvent(expansion.type, expansion.attrs, stage_id=f"u{n:04d}.expand", ts=started))
            events.append(RecordedEvent("checkpoint.written", {"unit_id": str(question_id)},
                                        stage_id=f"u{n:04d}.checkpoint", ts=started))
        out.append(ImportedRun(source.source_id, source.wave, arm, build_run(header, events)))
    return out


def import_w7s1_served(repo: Path, source: HistoricalSource) -> list[ImportedRun]:
    """W7S1 served top-5 per question, with its local latency and the sufficiency label as a verification."""
    record = _json(repo, source.path)
    started = source.tracked_at_utc or ""
    header = RunHeader(
        run_id=record_run_id(record, label="served"), kind="evaluation", workflow="w7s1_sufficiency",
        started_at=started, code=_recorded_code(source),
        environment=_env({"torch_num_threads": int(record["threads"])}), identities=_w7s1_identities(record),
    )
    events = [RecordedEvent("run.started", ts=started)]
    total_ms = 0.0
    for n, (question_id, row) in enumerate(sorted(record["questions"].items()), start=1):
        docs = [str(d) for d in row["served_docs"]]
        attrs: dict[str, Any] = {"retriever_id": "package.served", "n_results": len(docs),
                                 "results": [{"doc_id": d, "rank": r} for r, d in enumerate(docs, start=1)]}
        if isinstance(row.get("local_ms"), (int, float)):
            attrs["latency_ms"] = float(row["local_ms"])
            total_ms += float(row["local_ms"])
        events.append(RecordedEvent("retrieval.completed", attrs, stage_id=f"u{n:04d}.retrieve", ts=started))
        events.append(RecordedEvent("verification.completed", {"verifier_id": "w7s1.sufficiency_label",
                                                               "level": "served_top5", "passed": bool(row["sufficient"])},
                                    stage_id=f"u{n:04d}.verify", ts=started))
        events.append(RecordedEvent("checkpoint.written", {"unit_id": str(question_id)},
                                    stage_id=f"u{n:04d}.checkpoint", ts=started))
    events.append(RecordedEvent("run.completed", {"terminal_state": "SUCCEEDED", "latency_ms": total_ms}, ts=started))
    return [ImportedRun(source.source_id, source.wave, "served", build_run(header, events))]


IMPORTERS = {
    "staged_record": import_staged_record,
    "fusion_ablation": import_fusion_ablation,
    "incumbent_rerank": import_incumbent_rerank,
    "w7s1_ablation_lists": import_w7s1_ablation_lists,
    "w7s1_served": import_w7s1_served,
}


def import_source(repo: str | Path, source: HistoricalSource) -> list[ImportedRun]:
    return IMPORTERS[source.family](Path(repo), source)


def import_all(repo: str | Path, sources: Sequence[HistoricalSource] = SOURCES) -> list[ImportedRun]:
    """Every catalogued record, imported. Raises on a record that no longer projects (history changed)."""
    return [imported for source in sources for imported in import_source(repo, source)]


__all__ = [
    "IMPORTERS",
    "NOT_IMPORTED",
    "SOURCES",
    "HistoricalSource",
    "ImportedRun",
    "import_all",
    "import_source",
]
