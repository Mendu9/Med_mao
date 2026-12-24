"""P2-5: measure the registered encoders at the DENSE leg over A1's C2 chunk versions.

A **leg-level, quality-only** measurement (S2), the dense counterpart of
``scripts/run_chunking_benchmark.py``. For every planned (encoder, chunking) pair:

1. chunk Corpus V1 (read from the verified local cache; a missing cache stops the
   run instead of downloading) with the chunker;
2. build — or load and verify — the identity-addressed dense-index artifact
   (:mod:`mao.rag.dense_index`) with the registered encoder, whose weights are
   checked against their pinned sha256 (:mod:`mao.rag.embedding_registry`);
3. embed every benchmark query with that encoder's query formatting/tower;
4. search exactly (cosine over unit vectors, ties by row order) and emit, per
   query, a C3 list of chunks until MIN_DOCS distinct documents or MAX_CHUNKS
   chunks, checked by ``ranking_from_results(require_c2=True)``;
5. score on ``sorted-id-prefix/44+16@1`` and ``full`` and compare under
   :func:`mao.eval.comparison.compare` on two axes:

   * **chunk axis** — each chunking vs ``whole-document@1.0.0``, incumbent encoder;
   * **model axis** — each challenger vs the incumbent encoder, same chunking.

No vector store is touched and no latency is recorded (S1): the parallel builds
here would make any timing an artifact of contention. Build/encode resource
numbers come only from ``scripts/probe_dense_resources.py``, run alone at J2.
Nothing changes a production default: the manifests go to ``manifests/candidates/``,
which no loader reads, and the artifacts live in the artifact cache.

Usage::

    python -m scripts.run_dense_benchmark --write-manifests --threads 10
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import subprocess  # noqa: S404 - reads `git rev-parse`, a fixed local argv
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402

from mao.artifacts.index_manifest import (  # noqa: E402
    INDEX_MANIFEST_SCHEMA,
    combined_manifest_checksum,
    parse_index_manifest,
    shipped_index_manifest,
)
from mao.eval.benchmark_contract import SPLIT_HELD_OUT, SPLIT_TUNING, BenchmarkSet, load_benchmark  # noqa: E402
from mao.eval.benchmark_metrics import (  # noqa: E402
    PRIMARY_METRICS,
    SECONDARY_METRICS,
    STAGE_CANDIDATE,
    BenchmarkReport,
    evaluate_benchmark,
)
from mao.eval.comparison import PROTOCOL_VERSION, compare, ranking_from_results  # noqa: E402
from mao.eval.run_record import QuerySubset  # noqa: E402
from mao.rag.chunking import DEFAULT_CHUNKERS, Chunker, ChunkableDocument, WholeDocumentChunker  # noqa: E402
from mao.rag.contracts import COSINE, ChunkRef, RetrievalResult  # noqa: E402
from mao.rag.dense_index import (  # noqa: E402
    ChunkSetIdentity,
    DenseIndexArtifact,
    DenseIndexIdentity,
    artifact_root,
    load_artifact,
    write_artifact,
)
from mao.rag.embedding_registry import (  # noqa: E402
    DECLINED,
    INCUMBENT_SPEC_ID,
    REGISTRY,
    REGISTRY_VERSION,
    Encoder,
    get_spec,
)

REPORT_SCHEMA = "mao.reports.w5.dense_benchmark/1.0.0"
MIN_DOCS = 50
MAX_CHUNKS = 2000
N_TUNING = 44
N_HELD_OUT = 16
BATCH_SIZE = 32

WHOLE_DOCUMENT = WholeDocumentChunker().chunker_id.encode()
CHUNKERS_BY_NAME: Mapping[str, Chunker] = {c.chunker_id.name: c for c in DEFAULT_CHUNKERS}
#: The measured grid (resolution B1): every chunking at the incumbent encoder, the
#: challengers at the shipped identity and at the structure-aware candidate.
PLAN: tuple[tuple[str, str], ...] = (
    *((INCUMBENT_SPEC_ID, name) for name in CHUNKERS_BY_NAME),
    *((spec_id, name) for spec_id in REGISTRY if spec_id != INCUMBENT_SPEC_ID
      for name in ("whole-document", "section-aware")),
)

DEFAULT_BENCHMARK = _REPO_ROOT / "mao" / "data" / "benchmark_v1.json"
DEFAULT_OUT = _REPO_ROOT / "reports" / "w5" / "dense" / "dense_benchmark.json"
DEFAULT_MANIFEST_DIR = _REPO_ROOT / "manifests" / "candidates"

LIMITATIONS: tuple[Mapping[str, str], ...] = (
    {
        "limitation": "hard_negatives",
        "statement": "benchmark_v1 carries positive qrels only; judged hard negatives do not exist, so "
        "hard-negative discrimination is NOT measured",
        "destination": "P2-14 (independent gold set)",
    },
    {
        "limitation": "objective_alignment",
        "statement": "every query is a document title; the incumbent was fine-tuned on PubMed "
        "title/abstract pairs, so the set is objective-aligned with the incumbent",
        "destination": "P2-14",
    },
    {
        "limitation": "challenger_grid",
        "statement": "challengers are measured at whole-document@1.0.0 and section-aware only "
        "(~4 texts/s per BERT-base model on this CPU; the other two chunkings would add ~66k texts)",
        "destination": "P2-12 if a challenger is a promotion candidate",
    },
    {
        "limitation": "leg_level_only",
        "statement": "dense-leg lists, not fused or reranked lists; no claim about fusion Recall@50 "
        "(W4-J1-1 PYTHONHASHSEED noise stays open) and none about the served legacy collection",
        "destination": "Wave 6",
    },
    {
        "limitation": "latency",
        "statement": "no timing here (S1); see scripts/probe_dense_resources.py at J2",
        "destination": "J2",
    },
)


def _refuse_fetch(**kwargs: object) -> None:
    raise RuntimeError(f"the dense benchmark attempted to download the corpus ({kwargs}); materialise it first")


# ---------------------------------------------------------------------------
# artifacts
# ---------------------------------------------------------------------------


def chunk_refs(documents: Sequence[ChunkableDocument], chunker: Chunker) -> tuple[tuple[ChunkRef, ...], list[str]]:
    """Every chunk of every document (corpus order, then span order) and its text."""
    texts = {document.pmcid: document.text for document in documents}
    refs: list[ChunkRef] = []
    bodies: list[str] = []
    for document in documents:
        for chunk in chunker.chunk(document):
            refs.append(chunk.ref)
            bodies.append(chunk.text_from(texts[chunk.doc_id]))
    return tuple(refs), bodies


def identity_for(
    encoder: Encoder, refs: Sequence[ChunkRef], *, corpus_revision: str, documents_sha256: str
) -> DenseIndexIdentity:
    return DenseIndexIdentity(
        embedding=encoder.spec.identity(),
        chunks=ChunkSetIdentity.from_refs(refs, corpus_revision=corpus_revision, documents_sha256=documents_sha256),
    )


def build_or_load(
    encoder: Encoder,
    refs: Sequence[ChunkRef],
    bodies: Sequence[str],
    *,
    root: Path,
    corpus_revision: str,
    documents_sha256: str,
    batch_size: int = BATCH_SIZE,
) -> tuple[DenseIndexArtifact, bool]:
    """The verified artifact for (encoder, chunk set); built only if absent. Returns (artifact, built)."""
    identity = identity_for(encoder, refs, corpus_revision=corpus_revision, documents_sha256=documents_sha256)
    existing = root / identity.directory_name
    if existing.exists():
        return load_artifact(existing, expected=identity), False
    vectors = encoder.encode_documents(list(bodies), batch_size=batch_size)
    return write_artifact(root, identity, refs, vectors), True


# ---------------------------------------------------------------------------
# the leg
# ---------------------------------------------------------------------------


def search(
    artifact: DenseIndexArtifact, query_vector: np.ndarray, retriever_id: str, *, min_docs: int, max_chunks: int
) -> tuple[RetrievalResult, ...]:
    """Exact-cosine top chunks until ``min_docs`` distinct documents or ``max_chunks`` chunks."""
    scores = artifact.vectors @ np.asarray(query_vector, dtype=np.float32)
    order = np.argsort(-scores, kind="stable")
    results: list[RetrievalResult] = []
    seen: set[str] = set()
    for position in order:
        ref = artifact.refs[int(position)]
        # cosine of unit vectors, clipped to the scale's declared bounds against float rounding
        score = float(min(1.0, max(-1.0, scores[position])))
        results.append(
            RetrievalResult.for_chunk(ref, score=score, score_scale=COSINE, retriever_id=retriever_id,
                                      rank=len(results) + 1)
        )
        seen.add(ref.doc_id)
        if len(seen) >= min_docs or len(results) >= max_chunks:
            break
    return tuple(results)


def rank_all(
    artifact: DenseIndexArtifact,
    query_vectors: Mapping[str, np.ndarray],
    retriever_id: str,
    *,
    min_docs: int = MIN_DOCS,
    max_chunks: int = MAX_CHUNKS,
) -> tuple[dict[str, tuple[str, ...]], dict[str, Any]]:
    rankings: dict[str, tuple[str, ...]] = {}
    lengths: list[int] = []
    short = 0
    for query_id, vector in query_vectors.items():
        results = search(artifact, vector, retriever_id, min_docs=min_docs, max_chunks=max_chunks)
        rankings[query_id] = ranking_from_results(results, require_c2=True)  # the C3 check
        lengths.append(len(results))
        short += len(rankings[query_id]) < min_docs
    return rankings, {
        "c3_checked_lists": len(lengths),
        "mean_chunks_per_list": round(statistics.fmean(lengths), 3),
        "max_chunks_per_list": max(lengths),
        "lists_below_min_docs": short,
    }


# ---------------------------------------------------------------------------
# the measurement
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Cell:
    """One measured (encoder, chunking) pair."""

    spec_id: str
    chunker_name: str
    artifact: DenseIndexArtifact
    built_now: bool
    reports: dict[str, BenchmarkReport]
    lists: dict[str, Any]
    truncation: dict[str, Any]

    @property
    def label(self) -> str:
        return f"{self.spec_id}|{self.chunker_name}"


def _split_summary(report: BenchmarkReport) -> dict[str, dict[str, Any]]:
    return {
        split: {s.name: s.as_dict() for s in report.split(split).summaries}
        for split in (SPLIT_TUNING, SPLIT_HELD_OUT)
    }


def _truncation(encoder: Encoder, bodies: Sequence[str]) -> dict[str, Any]:
    counts = encoder.count_document_tokens(bodies)
    limit = encoder.spec.max_seq_length
    truncated = sum(1 for n in counts if n > limit)
    ordered = sorted(counts)
    return {
        "max_seq_length": limit,
        "truncated_texts": truncated,
        "truncated_fraction": round(truncated / len(counts), 6),
        "tokens_p50": ordered[len(ordered) // 2],
        "tokens_max": ordered[-1],
        "encoded_token_fraction": round(sum(min(n, limit) for n in counts) / sum(counts), 6),
    }


def measure(
    documents: Sequence[ChunkableDocument],
    benchmark: BenchmarkSet,
    load: Callable[[str], Encoder],
    *,
    plan: Sequence[tuple[str, str]] = PLAN,
    subsets: Sequence[QuerySubset],
    root: Path,
    corpus_revision: str,
    documents_sha256: str,
    batch_size: int = BATCH_SIZE,
) -> list[Cell]:
    """Build/verify, embed queries, rank and score every planned cell. One encoder loaded at a time (S3)."""
    restricted = {s.subset_id: s.restrict(benchmark) for s in subsets}
    cells: list[Cell] = []
    for spec_id in dict.fromkeys(spec for spec, _ in plan):
        encoder = load(spec_id)
        queries = benchmark.queries
        vectors = encoder.encode_queries([q.query for q in queries], batch_size=batch_size)
        query_vectors = {q.query_id: vectors[i] for i, q in enumerate(queries)}
        for chunker_name in (name for spec, name in plan if spec == spec_id):
            refs, bodies = chunk_refs(documents, CHUNKERS_BY_NAME[chunker_name])
            artifact, built = build_or_load(
                encoder, refs, bodies, root=root, corpus_revision=corpus_revision,
                documents_sha256=documents_sha256, batch_size=batch_size,
            )
            rankings, lists = rank_all(artifact, query_vectors, f"dense.{spec_id}")
            reports = {
                subset_id: evaluate_benchmark(
                    measured, {q.query_id: rankings[q.query_id] for q in measured.queries}, stage=STAGE_CANDIDATE
                )
                for subset_id, measured in restricted.items()
            }
            cells.append(Cell(spec_id, chunker_name, artifact, built, reports, lists, _truncation(encoder, bodies)))
        del encoder
    return cells


def comparisons(cells: Sequence[Cell]) -> list[dict[str, Any]]:
    """Chunk axis at the incumbent encoder; model axis at each chunking a challenger was measured at."""
    by_key = {(c.spec_id, c.chunker_name): c for c in cells}
    pairs: list[tuple[str, Cell, Cell]] = []
    reference = by_key.get((INCUMBENT_SPEC_ID, "whole-document"))
    for cell in cells:
        if cell.spec_id == INCUMBENT_SPEC_ID and cell.chunker_name != "whole-document" and reference:
            pairs.append(("chunk", reference, cell))
        if cell.spec_id != INCUMBENT_SPEC_ID and (INCUMBENT_SPEC_ID, cell.chunker_name) in by_key:
            pairs.append(("model", by_key[(INCUMBENT_SPEC_ID, cell.chunker_name)], cell))
    out = []
    for axis, base, cand in pairs:
        for subset_id in base.reports:
            result = compare(base.reports[subset_id], cand.reports[subset_id], subset_id=subset_id,
                             baseline_label=base.label, candidate_label=cand.label)
            out.append({"axis": axis, **result.as_dict()})
    return out


# ---------------------------------------------------------------------------
# candidate manifests
# ---------------------------------------------------------------------------


def candidate_manifest(cell: Cell, *, observed_utc: str, build_environment: Mapping[str, Any]) -> dict[str, Any]:
    """A C6 vector manifest for one measured artifact (candidate; no loader reads it)."""
    identity = cell.artifact.identity
    emb = identity.embedding
    vectors_path = cell.artifact.directory / "vectors.f32.npy"
    manifest = {
        "manifest_id": f"mao-vector-candidate-{cell.spec_id}-{cell.chunker_name}-v1",
        "schema": INDEX_MANIFEST_SCHEMA,
        "index_kind": "vector",
        "status": "candidate",
        "chunker_id": identity.chunks.chunker_id,
        "source": dataclasses.asdict(shipped_index_manifest("chunk").source),
        "model": {
            "model_id": emb.model_id,
            "revision": emb.revision,
            "dimension": emb.dimension,
            "normalization": "cosine-normalised",
        },
        "build_parameters": {
            "distance": "cosine",
            "collection_schema": "a replay of the artifact per mao.rag.vector_topology (Wave 5 B2)",
            "dense_index_identity": identity.digest,
            "dense_index_schema": identity.schema,
            "embedding_spec": cell.spec_id,
            "query_model_id": emb.query_model_id,
            "query_revision": emb.query_revision,
            "weights_sha256": emb.weights_sha256,
            "query_weights_sha256": emb.query_weights_sha256,
            "pooling": emb.pooling,
            "document_format": emb.document_format,
            "query_format": emb.query_format,
            "max_seq_length": emb.max_seq_length,
            "dtype": emb.dtype,
            "chunk_digest": identity.chunks.chunk_digest,
            "chunks_sha256": cell.artifact.chunks_sha256,
            "build_environment": dict(build_environment),
        },
        "output": {
            "kind": "file",
            "name": f"mao-dense/{cell.artifact.directory.name}/vectors.f32.npy",
            "integrity": "content_digest",
            "sha256": cell.artifact.vectors_sha256,
            "bytes": vectors_path.stat().st_size,
            "items": cell.artifact.n_rows,
            "observed_utc": observed_utc,
        },
        "notes": (
            "P2-5 CANDIDATE dense index (Wave 5). Not read by any loader: shipped manifests load by "
            "fixed filename from manifests/. The file lives in the artifact cache under its identity "
            "directory and is re-verified (identity, both content digests, C2 ids, unit norms) on "
            "every load by mao.rag.dense_index. Rebuild with scripts/run_dense_benchmark.py under the "
            "recorded build_environment. Promotion is P2-12."
        ),
    }
    parse_index_manifest(manifest)  # a candidate manifest that does not parse is not written
    return manifest


def _dump(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _git_head() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip()  # noqa: S603,S607
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(_REPO_ROOT), text=True).strip()  # noqa: S603,S607
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - no git
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def _cell_entry(cell: Cell) -> dict[str, Any]:
    return {
        "spec_id": cell.spec_id,
        "chunker": cell.chunker_name,
        "chunker_id": cell.artifact.identity.chunks.chunker_id,
        "dense_index_identity": cell.artifact.identity.digest,
        "n_rows": cell.artifact.n_rows,
        "vectors_sha256": cell.artifact.vectors_sha256,
        "chunks_sha256": cell.artifact.chunks_sha256,
        "built_in_this_run": cell.built_now,
        "truncation": cell.truncation,
        "result_lists": cell.lists,
        "runs": [{"subset_id": s, "splits": _split_summary(r)} for s, r in cell.reports.items()],
    }


def headline(cells: Sequence[Cell], comps: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    verdicts = {(c["candidate"], c["subset_id"]): (c["axis"], c["verdict"]) for c in comps}
    rows = []
    for cell in cells:
        for subset_id, report in cell.reports.items():
            axis, verdict = verdicts.get((cell.label, subset_id), (None, "reference"))
            row: dict[str, Any] = {"cell": cell.label, "subset_id": subset_id, "axis": axis, "verdict": verdict}
            for split in (SPLIT_TUNING, SPLIT_HELD_OUT):
                for metric in PRIMARY_METRICS:
                    row[f"{split}.{metric}"] = round(report.split(split).mean_of(metric), 4)
            rows.append(row)
    return rows


def _build_environment(threads: int, batch_size: int) -> dict[str, Any]:
    import torch

    return {
        "device": "cpu",
        "torch_num_threads": threads,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "batch_size": batch_size,
        "torch": torch.__version__,
        "transformers": metadata.version("transformers"),
        "sentence_transformers": metadata.version("sentence-transformers"),
        "numpy": np.__version__,
    }


def portable_path(path: Path) -> str:
    """*path* as the report records it: relative to the repository, else ``~/`` and relative to the home directory.

    A results file is published, so it may not carry the machine's user name (P09). Anywhere else is refused.
    """
    resolved = Path(path).expanduser().resolve()
    for base, prefix in ((_REPO_ROOT.resolve(), ""), (Path.home().resolve(), "~/")):
        if resolved.is_relative_to(base):
            return prefix + resolved.relative_to(base).as_posix()
    raise ValueError("the path is outside the repository and the home directory; give one inside either")

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--artifact-root", type=Path, default=None)
    parser.add_argument("--hf-cache", type=Path, default=Path.home() / ".cache" / "huggingface" / "hub")
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--only", nargs="*", default=None, help="restrict to spec_id|chunker cells")
    parser.add_argument("--write-manifests", action="store_true")
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(args.threads)
    from mao.corpus.source import corpus_manifest, load_corpus_documents
    from mao.rag.embedding_registry import resolver_at
    from scripts.dense_encoders import load_encoder

    root = args.artifact_root or artifact_root()
    documents = load_corpus_documents(fetch=_refuse_fetch)
    benchmark = load_benchmark(args.benchmark)
    subsets = (
        QuerySubset.stratified_id_prefix(benchmark, n_tuning=N_TUNING, n_held_out=N_HELD_OUT),
        QuerySubset.whole_set(benchmark),
    )
    plan = PLAN if not args.only else tuple(p for p in PLAN if f"{p[0]}|{p[1]}" in set(args.only))
    pin = corpus_manifest()
    source = shipped_index_manifest("chunk").source
    checksum_before = combined_manifest_checksum()
    generated = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    resolve = resolver_at(args.hf_cache)

    cells = measure(
        documents, benchmark, lambda spec_id: load_encoder(spec_id, resolve=resolve), plan=plan,
        subsets=subsets, root=root, corpus_revision=source.revision, documents_sha256=source.sha256,
        batch_size=args.batch_size,
    )
    comps = comparisons(cells)
    environment = _build_environment(args.threads, args.batch_size)
    manifests = []
    for cell in cells:
        data = candidate_manifest(cell, observed_utc=generated, build_environment=environment)
        path = args.manifest_dir / f"index.{cell.spec_id}.{cell.chunker_name}.manifest.json"
        if args.write_manifests:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_dump(data), encoding="utf-8", newline="\n")
        manifests.append({"path": path.relative_to(_REPO_ROOT).as_posix(), "sha256": data["output"]["sha256"],
                          "dense_index_identity": data["build_parameters"]["dense_index_identity"]})

    shipped_chunk_digest = shipped_index_manifest("chunk").output.sha256
    incumbent_whole = next((c for c in cells if (c.spec_id, c.chunker_name) == (INCUMBENT_SPEC_ID, "whole-document")), None)
    report = {
        "schema": REPORT_SCHEMA,
        "generated_utc": generated,
        "code_head": _git_head(),
        "task": "MAO-P2-W5B B1 (P2-5 embeddings / dense) - CANDIDATES, no production default changed",
        "protocol": PROTOCOL_VERSION,
        "stage": STAGE_CANDIDATE,
        "benchmark_id": benchmark.benchmark_id,
        "benchmark_fingerprint": benchmark.fingerprint(),
        "known_bias": benchmark.known_bias,
        "bias_exposed": True,
        "limitations": list(LIMITATIONS),
        "subsets": [s.as_dict() | ({"query_ids": None} if s.is_full else {}) for s in subsets],
        "metrics": {"primary": list(PRIMARY_METRICS), "secondary": list(SECONDARY_METRICS)},
        "corpus": {"artifact_id": pin.artifact_id, "revision": pin.revision, "documents": len(documents)},
        "registry": {"version": REGISTRY_VERSION, "specs": [get_spec(s).as_dict() for s in REGISTRY],
                     "declined": list(DECLINED)},
        "plan": [f"{s}|{c}" for s, c in plan],
        "leg": {
            "search": "exact cosine over unit float32 vectors (numpy matmul), ties by artifact row order",
            "score_scale": COSINE,
            "cut": f"chunks by score until {MIN_DOCS} distinct documents or {MAX_CHUNKS} chunks; converted "
                   "with mao.eval.comparison.ranking_from_results(require_c2=True)",
            "query_text": "raw BenchmarkQuery.query formatted by the encoder's query_format",
        },
        "artifact_root": portable_path(root),
        "hf_cache": portable_path(args.hf_cache),
        "build_environment": environment,
        "incumbent_whole_document_chunk_digest_matches_shipped": (
            incumbent_whole is not None and incumbent_whole.artifact.identity.chunks.chunk_digest == shipped_chunk_digest
        ),
        "combined_manifest_checksum": {"before": checksum_before, "after": combined_manifest_checksum()},
        "candidate_manifests": manifests,
        "cells": [_cell_entry(c) for c in cells],
        "comparisons": comps,
        "headline": headline(cells, comps),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(_dump(report), encoding="utf-8", newline="\n")
    for row in report["headline"]:
        print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
