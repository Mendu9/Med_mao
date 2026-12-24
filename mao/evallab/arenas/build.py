"""Build ``reports/w9/lab/arenas.json`` and ``benchmarks.json`` from the store (read-only inputs).

``arenas.json`` names, per required arena: the incumbent (pinned pointers into the promoted package
manifest), its registered and pending datasets, its benchmarks, experiments, imported decisions and
comparisons, and its regression history. It holds references and counts, never copied rows, and no
timestamp: the same store builds the same bytes. Records no declared rule places are listed under
``unassigned``; records the store refused are listed under ``invalid``.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from mao.evallab.arenas import spec
from mao.evallab.arenas.datasets import build_records, stored_registry
from mao.evallab.canonical import REPO_ROOT, normalised_bytes, pin_source, read_pinned, write_canonical
from mao.evallab.datasets import DatasetRecord
from mao.evallab.history import resolve_pointer
from mao.evallab.metrics import HOP_METRICS, default_registry
from mao.evallab.registry import BenchmarkEntry, BenchmarkRegistry
from mao.evallab.store import LabStore

ARENAS_SCHEMA = "mao.evallab.arenas/1.0.0"
BENCHMARKS_SCHEMA = "mao.evallab.benchmarks/1.0.0"
#: arenas a pending (not yet frozen) evaluation set will serve, so the surface can show it as pending there
PENDING_ARENAS = ("retrieval", "chunking", "reranking", "ontology", "graph", "sufficiency")


def _by_id(records: list[DatasetRecord], dataset_id: str) -> DatasetRecord | None:
    return next((r for r in records if r.dataset_id == dataset_id), None)


def benchmark_entries(records: list[DatasetRecord]) -> list[BenchmarkEntry]:
    out: list[BenchmarkEntry] = []
    w7s1 = _by_id(records, "w7s1-evalset")
    bench = _by_id(records, "mao-retrieval-benchmark-v1")
    edges = _by_id(records, "w7s1-edge-judgments")
    w9 = _by_id(records, "w9-evalset")
    hop = tuple(f"hop.{m}" for m in HOP_METRICS)
    rates = ("rate.false_sufficient", "rate.false_insufficient", "rate.fallback")
    hop_protocol = ("W7-S1 METRICS (document level; grade 2 gold hop document, 1 pooled-relevant; linear-gain nDCG); "
                    "tuning selects, held_out decides; paired bootstrap via mao.eval.comparison")
    for ds, prefix, role in ((w7s1, "w7s1", "confirmation set (never selection) in W9"),
                             (w9, "w9", "the W9 residual set (frozen before any arm is scored)")):
        if ds is None:
            continue
        out.append(BenchmarkEntry(f"{prefix}-hop", ds.identity(), "hop", hop, "held_out", hop_protocol,
                                  ("retrieval", "chunking", "reranking", "ontology", "graph"), {"role": role}))
        out.append(BenchmarkEntry(f"{prefix}-sufficiency", ds.identity(), "rate", rates, "held_out",
                                  "S1 SUFFICIENCY: signals over the SERVED top-5; Wilson 95% intervals",
                                  ("sufficiency",), {"role": role}))
    if bench is not None:
        out.append(BenchmarkEntry("benchmark-v1-c5", bench.identity(), "c5",
                                  ("c5.ndcg_at_10", "c5.recall_at_50", "c5.mrr_at_10", "c5.precision_at_10",
                                   "c5.average_precision"), "held_out",
                                  "§5.3 graded C5 judgments; title-derived (lexical bias)",
                                  ("retrieval", "chunking", "embeddings", "sparse", "fusion", "reranking")))
    if edges is not None:
        out.append(BenchmarkEntry("w7s1-edge-precision", edges.identity(), "rate", ("rate.edge_precision",), "all",
                                  "blind judged edge sample; Wilson 95% interval", ("graph",)))
    return out


def _file_digest(path: Path) -> dict[str, Any]:
    return {"name": path.name, "sha256": hashlib.sha256(normalised_bytes(path)).hexdigest()} if path.is_file() \
        else {"name": path.name, "sha256": None}


def _comparisons(lab: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((lab / "imported").rglob("comparisons/*.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    return rows


def _incumbent(arena: spec.Arena, root: Path) -> dict[str, Any]:
    if not arena.incumbent_pointers:
        return {"source": None, "values": {}, "note": arena.incumbent_note}
    pin = pin_source(spec.PACKAGE_MANIFEST, root)
    doc = json.loads(read_pinned(pin, root).decode("utf-8"))
    return {"source": pin.as_dict(), "values": {p: resolve_pointer(doc, p) for p in arena.incumbent_pointers},
            "note": arena.incumbent_note}


def corpora(root: Path) -> list[dict[str, Any]]:
    """The knowledge-base artifacts the Corpus/Data Quality arena tracks (not evaluation sets)."""
    evalset = pin_source("reports/w7s1/evalset/evalset.json", root)
    return [
        {"id": "corpus-v1", "source": pin_source("manifests/corpus.manifest.json", root).as_dict(),
         "note": "Corpus V1 source manifest (revision and documents digest are the incumbent's)"},
        {"id": "chunk-manifest", "source": pin_source("manifests/chunk.manifest.json", root).as_dict(),
         "note": "whole-document chunking manifest of the promoted package"},
        {"id": "w7s1-passage-export", "artifact": "~/.cache/mao/artifacts/w7s1/passages.jsonl",
         "sha256": resolve_pointer(json.loads(read_pinned(evalset, root)), "/passage_export_sha256"),
         "declared_by": {**evalset.as_dict(), "pointer": "/passage_export_sha256"},
         "note": "section-aware passage export (artifact cache, not tracked); passage-level arms index it in-process"},
    ]


def build_arenas(lab: Path, root: Path = REPO_ROOT) -> dict[str, Any]:
    store = LabStore(root=lab.parent).load()
    records = stored_registry(lab).all()
    _, pending = build_records(root)
    benchmarks = BenchmarkRegistry(benchmark_entries(records), default_registry())
    history = json.loads((lab / "history.json").read_text(encoding="utf-8"))

    decisions: dict[str, list[str]] = defaultdict(list)
    unassigned: dict[str, list[Any]] = {"decisions": [], "comparisons": []}
    for rid, rec in sorted(store.decisions.items()):
        arena = spec.decision_arena(rec)
        if arena:
            decisions[arena].append(rid)
        else:
            unassigned["decisions"].append(rid)
    comparisons: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in _comparisons(lab):
        ref = {"source": c["source"]["path"], "pointer": c["pointer"], "candidate": c["candidate"],
               "baseline": c["baseline"], "verdict": c.get("verdict")}
        arena = spec.comparison_arena(c)
        if arena:
            comparisons[arena].append(ref)
        else:
            unassigned["comparisons"].append(ref)
    experiments = store.by_arena()
    for alias, slug in spec.ARENA_ALIASES.items():
        experiments[slug] = sorted([*experiments.get(slug, []), *experiments.pop(alias, [])],
                                   key=lambda e: str(e["experiment_id"]))
    promotions = store.promotions()

    arenas: dict[str, Any] = {}
    for a in spec.ARENAS:
        points = (history["arenas"].get(a.slug, []) if a.slug != "history"
                  else [p for pts in history["arenas"].values() for p in pts])
        regress = [r for r in history["regressions"] if a.slug in ("history", r["arena"])]
        arenas[a.slug] = {
            "name": a.name, "view": a.view, "incumbent": _incumbent(a, root),
            "datasets": [r.identity() for r in records if a.slug in r.arenas or a.slug == "history"],
            "corpora": corpora(root) if a.slug == "corpus" else [],
            "pending_datasets": [p for p in pending if a.slug in PENDING_ARENAS],
            "benchmarks": [b.identity() for b in benchmarks.all() if a.slug in b.arenas],
            "experiments": [{"experiment_id": e["experiment_id"], "decision": e["decision"], "origin": e.get("origin")}
                            for e in experiments.get(a.slug, [])],
            "decisions": decisions.get(a.slug, []),
            "comparisons": comparisons.get(a.slug, []),
            "history": {"points": len(points),
                        "series": len({(p["benchmark"], p["metric"], p.get("arena", a.slug)) for p in points}),
                        "regressions": regress},
            "promotions": [p.get("record_id") for p in promotions if p.get("arena") == a.slug],
        }
    doc = {
        "schema": ARENAS_SCHEMA,
        "required_arena_names": list(spec.REQUIRED_ARENA_NAMES), "surface_views": list(spec.SURFACE_VIEWS),
        "arenas": arenas, "arena_aliases": dict(spec.ARENA_ALIASES), "unassigned": unassigned, "invalid": store.invalid,
        "rules": {"heading": [list(r) for r in spec.HEADING_RULES], "decision": [list(r) for r in spec.DECISION_RULES],
                  "comparison": [list(r) for r in spec.COMPARISON_RULES]},
        "inputs": {"import_manifest": _file_digest(lab / "import_manifest.json"),
                   "history": _file_digest(lab / "history.json"),
                   "datasets_registry_fingerprint": stored_registry(lab).fingerprint()},
    }
    write_canonical(lab / "arenas.json", doc)
    write_canonical(lab / "benchmarks.json", {"schema": BENCHMARKS_SCHEMA,
                                              "entries": [b.as_dict() for b in benchmarks.all()]})
    return {"arenas": {k: {f: (len(v) if isinstance(v, list) else v) for f, v in a.items()
                           if f in ("datasets", "experiments", "decisions", "comparisons")}
                       for k, a in arenas.items()},
            "unassigned": {k: len(v) for k, v in unassigned.items()}, "invalid": len(store.invalid),
            "benchmarks": [b.identity() for b in benchmarks.all()]}


__all__ = ["ARENAS_SCHEMA", "BENCHMARKS_SCHEMA", "benchmark_entries", "build_arenas"]
