"""P2-4: measure candidate chunkings against ``whole-document@1.0.0`` at the BM25 leg.

A **leg-level, quality-only** measurement. For each chunker — the incumbent
``whole-document@1.0.0`` reference first, then the three candidates of
:mod:`mao.rag.chunking` — it chunks Corpus V1, builds ``rank_bm25.BM25Okapi``
over the chunk texts with the incumbent parameters (tokenizer
``str.lower().split()`` for corpus and query, k1=1.5, b=0.75, epsilon=0.25) and,
for every benchmark query (the RAW query text, no normalisation), emits a C3
list of top chunks:

    chunks in BM25 order, ties broken by chunk order (corpus order, then span
    order within a document), until the list reaches MIN_DOCS distinct documents
    or MAX_CHUNKS chunks, whichever comes first.

Each list is turned into a document ranking only through
:func:`mao.eval.comparison.ranking_from_results` with ``require_c2=True`` (C3
checked: ranks 1..n in order, one scale, non-increasing scores, C2 ids), scored
with :func:`mao.eval.benchmark_metrics.evaluate_benchmark` at the ``candidate``
stage on BOTH declared subsets (``sorted-id-prefix/44+16@1`` and ``full``), and
each candidate is compared with the reference under
:func:`mao.eval.comparison.compare` — held-out decides, paired bootstrap,
``known_bias`` carried.

No vector store, no model, no network: the corpus is read from the verified
local artifact cache through :func:`mao.corpus.source.load_corpus_documents`
with a fetcher that refuses, so a missing cache stops the run instead of
downloading. No latency is recorded (S1: this runs in a parallel worktree).
Nothing here changes a production default; the manifests it writes go to
``manifests/candidates/``, which no loader reads.

Usage::

    python -m scripts.run_chunking_benchmark --write-manifests
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import statistics
import subprocess  # noqa: S404 - reads `git rev-parse`, a fixed local argv
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]  # noqa: E402

from mao.artifacts.index_manifest import (  # noqa: E402
    INDEX_MANIFEST_SCHEMA,
    combined_manifest_checksum,
    digest_of_items,
    shipped_index_manifest,
)
from mao.eval.benchmark_contract import (  # noqa: E402
    SPLIT_HELD_OUT,
    SPLIT_TUNING,
    BenchmarkSet,
    load_benchmark,
)
from mao.eval.benchmark_metrics import (  # noqa: E402
    PRIMARY_METRICS,
    SECONDARY_METRICS,
    STAGE_CANDIDATE,
    BenchmarkReport,
    evaluate_benchmark,
)
from mao.eval.comparison import PROTOCOL_VERSION, compare, ranking_from_results  # noqa: E402
from mao.eval.run_record import QuerySubset  # noqa: E402
from mao.rag.chunking import (  # noqa: E402
    DEFAULT_CHUNKERS,
    Chunk,
    ChunkableDocument,
    Chunker,
    FixedWordsChunker,
    SectionAwareChunker,
    SentencePackChunker,
    WholeDocumentChunker,
    sentence_boundaries,
)
from mao.rag.contracts import BM25_OKAPI, RetrievalResult  # noqa: E402

REPORT_SCHEMA = "mao.reports.w4.chunking_benchmark/1.0.0"
REFERENCE_CHUNKER_ID = WholeDocumentChunker().chunker_id.encode()
RETRIEVER_ID = "sparse.bm25"
BM25_PARAMS: Mapping[str, float] = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}
MIN_DOCS = 50
MAX_CHUNKS = 2000
N_TUNING = 44
N_HELD_OUT = 16

DEFAULT_BENCHMARK = _REPO_ROOT / "mao" / "data" / "benchmark_v1.json"
DEFAULT_OUT = _REPO_ROOT / "reports" / "w4" / "chunking" / "chunking_benchmark.json"
DEFAULT_MANIFEST_DIR = _REPO_ROOT / "manifests" / "candidates"

QUERY_TEXT = (
    "raw benchmark query text (BenchmarkQuery.query), tokenized with the incumbent "
    "str.lower().split(); no stemming, stopwords or punctuation stripping"
)

DEFERRED: tuple[Mapping[str, str], ...] = (
    {
        "metric": "semantic_chunking",
        "destination": "Wave 5",
        "reason": "embedding-similarity boundaries need an embedding model at chunk time "
        "(model cost, S3); Wave 5 B1 owns embedding of chunk versions",
    },
    {
        "metric": "dense_retrieval_quality",
        "destination": "Wave 5 (B1 consumes these chunk versions)",
        "reason": "needs the candidate chunks embedded and a collection per chunk version "
        "(Wave 5 B2 owns collections); no vector store is touched in Wave 4",
    },
    {
        "metric": "embedding_build_time",
        "destination": "Wave 5 (B1)",
        "reason": "no embedding is built in Wave 4",
    },
    {
        "metric": "reranker_quality",
        "destination": "Wave 6 / P2-14",
        "reason": "Wave 6 owns reranking; a leg-level list is not a reranked list",
    },
    {
        "metric": "generation_quality",
        "destination": "Wave 6 / P2-14",
        "reason": "answer-level evaluation needs the full pipeline and a generator",
    },
    {
        "metric": "latency",
        "destination": "not measured",
        "reason": "S1: latency only from serial runs on an idle machine; this runs in a "
        "parallel worktree",
    },
)


def tokenize(text: str) -> list[str]:
    """The incumbent BM25 tokenizer, for corpus and query alike."""
    return text.lower().split()


def _refuse_fetch(**kwargs: object) -> None:
    raise RuntimeError(
        f"the chunking benchmark attempted to download the corpus ({kwargs}); it reads the "
        "verified local cache only. Materialise the pinned corpus first."
    )


# ---------------------------------------------------------------------------
# chunking the corpus
# ---------------------------------------------------------------------------


def chunk_corpus(
    documents: Sequence[ChunkableDocument], chunker: Chunker
) -> tuple[Chunk, ...]:
    """Every chunk of every document, in corpus order then span order."""
    return tuple(chunk for document in documents for chunk in chunker.chunk(document))


def _texts(documents: Sequence[ChunkableDocument]) -> dict[str, str]:
    return {document.pmcid: document.text for document in documents}


def _nearest_rank(sorted_values: Sequence[int], fraction: float) -> int:
    index = max(0, min(len(sorted_values) - 1, int(round(fraction * (len(sorted_values) - 1)))))
    return sorted_values[index]


def chunk_statistics(
    documents: Sequence[ChunkableDocument], chunks: Sequence[Chunk]
) -> dict[str, Any]:
    """Size, redundancy, duplication and boundary quality of one chunking.

    * ``redundancy_ratio`` — indexed chars / corpus chars (index size; >1 is overlap).
    * ``duplicate_text_rate`` — 1 - distinct chunk texts / chunks, across the corpus.
    * ``sentence_split_rate`` — fraction of chunk ends NOT at a declared
      ``regex-abbrev-v1`` sentence boundary (the document end counts as one).
    * ``unplaceable_chunks`` — chunks whose document is absent or whose span does
      not fit its text (R-56: counted, never dropped).
    """
    texts = _texts(documents)
    per_doc = {document.pmcid: 0 for document in documents}
    boundaries: dict[str, frozenset[int]] = {}
    distinct: set[str] = set()
    words: list[int] = []
    indexed = 0
    unplaceable = 0
    cut_mid_sentence = 0
    for chunk in chunks:
        text = texts.get(chunk.doc_id)
        start, end = chunk.span
        if text is None or end > len(text):
            unplaceable += 1
            continue
        per_doc[chunk.doc_id] += 1
        piece = text[start:end]
        indexed += end - start
        distinct.add(hashlib.sha256(piece.encode("utf-8")).hexdigest())
        words.append(len(piece.split()))
        if chunk.doc_id not in boundaries:
            boundaries[chunk.doc_id] = sentence_boundaries(text)
        if end not in boundaries[chunk.doc_id]:
            cut_mid_sentence += 1
    placed = len(words)
    counts = sorted(per_doc.values())
    corpus_chars = sum(len(text) for text in texts.values())
    ordered = sorted(words)
    return {
        "n_chunks": len(chunks),
        "docs_without_chunks": sum(1 for n in counts if n == 0),
        "unplaceable_chunks": unplaceable,
        "chunks_per_doc": {
            "mean": round(statistics.fmean(counts), 6),
            "median": float(statistics.median(counts)),
            "max": counts[-1],
            "min": counts[0],
        },
        "indexed_chars": indexed,
        "corpus_chars": corpus_chars,
        "redundancy_ratio": round(indexed / corpus_chars, 6),
        "duplicate_text_rate": round(1.0 - len(distinct) / placed, 6) if placed else 0.0,
        "sentence_split_rate": round(cut_mid_sentence / placed, 6) if placed else 0.0,
        "chunk_words": {
            "min": ordered[0],
            "p10": _nearest_rank(ordered, 0.10),
            "p50": _nearest_rank(ordered, 0.50),
            "p90": _nearest_rank(ordered, 0.90),
            "max": ordered[-1],
            "mean": round(statistics.fmean(ordered), 3),
        } if ordered else {},
    }


# ---------------------------------------------------------------------------
# the leg
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ChunkIndex:
    """BM25Okapi over one chunking's chunk texts, answering in C3."""

    chunks: tuple[Chunk, ...]
    bm25: Any
    positions: Mapping[tuple[str, str], int]

    @classmethod
    def build(cls, documents: Sequence[ChunkableDocument], chunker: Chunker) -> "ChunkIndex":
        chunks = chunk_corpus(documents, chunker)
        if not chunks:
            raise ValueError(f"{chunker.chunker_id.encode()} produced no chunks")
        texts = _texts(documents)
        tokenized = [tokenize(chunk.text_from(texts[chunk.doc_id])) for chunk in chunks]
        bm25 = BM25Okapi(tokenized, **BM25_PARAMS)
        positions = {(chunk.chunk_id, chunk.doc_id): i for i, chunk in enumerate(chunks)}
        return cls(chunks=chunks, bm25=bm25, positions=positions)

    def position_of(self, chunk_id: str, doc_id: str) -> int:
        return self.positions[(chunk_id, doc_id)]

    def search(self, query: str, *, min_docs: int, max_chunks: int) -> tuple[RetrievalResult, ...]:
        """Top chunks until ``min_docs`` distinct documents or ``max_chunks`` chunks."""
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=float)
        order = np.argsort(-scores, kind="stable")  # stable: ties keep chunk order
        results: list[RetrievalResult] = []
        seen: set[str] = set()
        for position in order:
            chunk = self.chunks[int(position)]
            results.append(
                RetrievalResult.for_chunk(
                    chunk.ref,
                    score=float(scores[position]),
                    score_scale=BM25_OKAPI,
                    retriever_id=RETRIEVER_ID,
                    rank=len(results) + 1,
                )
            )
            seen.add(chunk.doc_id)
            if len(seen) >= min_docs or len(results) >= max_chunks:
                break
        return tuple(results)


# ---------------------------------------------------------------------------
# the measurement
# ---------------------------------------------------------------------------


def _split_summary(report: BenchmarkReport) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for split in (SPLIT_TUNING, SPLIT_HELD_OUT):
        summaries = report.split(split).summaries
        out[split] = {summary.name: summary.as_dict() for summary in summaries}
    return out


def _rankings(
    index: ChunkIndex, benchmark: BenchmarkSet, *, min_docs: int, max_chunks: int
) -> tuple[dict[str, tuple[str, ...]], dict[str, Any]]:
    rankings: dict[str, tuple[str, ...]] = {}
    lengths: list[int] = []
    short = 0
    for query in benchmark.queries:
        results = index.search(query.query, min_docs=min_docs, max_chunks=max_chunks)
        ranking = ranking_from_results(results, require_c2=True)  # the C3 check
        rankings[query.query_id] = ranking
        lengths.append(len(results))
        if len(ranking) < min_docs:
            short += 1
    lists = {
        "mean_chunks_per_list": round(statistics.fmean(lengths), 3),
        "max_chunks_per_list": max(lengths),
        "lists_below_min_docs": short,
    }
    return rankings, lists


def benchmark_chunkers(
    documents: Sequence[ChunkableDocument],
    benchmark: BenchmarkSet,
    chunkers: Sequence[Chunker],
    *,
    subsets: Sequence[QuerySubset],
    min_docs: int = MIN_DOCS,
    max_chunks: int = MAX_CHUNKS,
) -> dict[str, Any]:
    """Chunk, index, rank, score and compare every chunker. Deterministic."""
    ids = [chunker.chunker_id.encode() for chunker in chunkers]
    if REFERENCE_CHUNKER_ID not in ids:
        raise ValueError(
            f"the reference {REFERENCE_CHUNKER_ID!r} (whole-document) must be measured in the "
            "same run; a candidate is only ever compared with it"
        )
    restricted = {subset.subset_id: subset.restrict(benchmark) for subset in subsets}
    reports: dict[str, dict[str, BenchmarkReport]] = {}
    entries: list[dict[str, Any]] = []
    for chunker, chunker_id in zip(chunkers, ids, strict=True):
        index = ChunkIndex.build(documents, chunker)
        rankings, lists = _rankings(index, benchmark, min_docs=min_docs, max_chunks=max_chunks)
        reports[chunker_id] = {}
        for subset_id, measured in restricted.items():
            reports[chunker_id][subset_id] = evaluate_benchmark(
                measured,
                {q.query_id: rankings[q.query_id] for q in measured.queries},
                stage=STAGE_CANDIDATE,
            )
        entries.append(
            {
                "chunker_id": chunker_id,
                "name": chunker.chunker_id.name,
                "build_parameters": build_parameters(chunker),
                "statistics": chunk_statistics(documents, index.chunks),
                "result_lists": lists,
                "_n": {s: len(m.queries) for s, m in restricted.items()},
            }
        )
    for entry in entries:
        runs = []
        for subset_id in restricted:
            report = reports[entry["chunker_id"]][subset_id]
            comparison = None
            if entry["chunker_id"] != REFERENCE_CHUNKER_ID:
                comparison = compare(
                    reports[REFERENCE_CHUNKER_ID][subset_id],
                    report,
                    subset_id=subset_id,
                    baseline_label=REFERENCE_CHUNKER_ID,
                    candidate_label=entry["chunker_id"],
                ).as_dict()
            runs.append(
                {
                    "subset_id": subset_id,
                    "c3_checked_lists": entry["_n"][subset_id],
                    "splits": _split_summary(report),
                    "comparison": comparison,
                }
            )
        entry["runs"] = runs
        del entry["_n"]
    return {
        "protocol": PROTOCOL_VERSION,
        "stage": STAGE_CANDIDATE,
        "benchmark_id": benchmark.benchmark_id,
        "benchmark_fingerprint": benchmark.fingerprint(),
        "known_bias": benchmark.known_bias,
        "bias_exposed": True,
        "baseline_chunker_id": REFERENCE_CHUNKER_ID,
        # the full set's ids are the benchmark's; a declared subset keeps its own
        "subsets": [
            subset.as_dict() | ({"query_ids": None} if subset.is_full else {})
            for subset in subsets
        ],
        "metrics": {"primary": list(PRIMARY_METRICS), "secondary": list(SECONDARY_METRICS)},
        "leg": {
            "retriever_id": RETRIEVER_ID,
            "implementation": "rank_bm25.BM25Okapi",
            "params": dict(BM25_PARAMS),
            "tokenizer": "lowercase-whitespace: str.lower().split() (corpus and query)",
            "score_scale": BM25_OKAPI,
            "cut": (
                f"chunks in BM25 order, ties by chunk order (corpus order, then span), until "
                f"{min_docs} distinct documents or {max_chunks} chunks; converted with "
                "mao.eval.comparison.ranking_from_results(require_c2=True)"
            ),
        },
        "query_text": QUERY_TEXT,
        "chunkers": entries,
    }


# ---------------------------------------------------------------------------
# candidate manifests
# ---------------------------------------------------------------------------


def build_parameters(chunker: Chunker) -> dict[str, Any]:
    """The C6 ``build_parameters`` for one chunking: everything that changes the ids."""
    common: dict[str, Any] = {
        "span_source": "doc_char_count",
        "word_tokenizer": "nonspace: regex \\S+ (the unit str.split() counts)",
        "normalization": "none; spans index canonical C1 text",
    }
    if isinstance(chunker, WholeDocumentChunker):
        return common | {
            "granularity": "whole-document",
            "target_words": None,
            "overlap": "none",
            "sentence_splitter": "none",
            "section_rules": "none",
            "parent_child": "none",
        }
    if isinstance(chunker, FixedWordsChunker):
        return common | {
            "granularity": "fixed-word-window",
            "target_words": chunker.window_words,
            "overlap": f"{chunker.overlap_words} words between consecutive windows",
            "sentence_splitter": "none (windows cut at word boundaries)",
            "section_rules": "none",
            "parent_child": "none",
        }
    if isinstance(chunker, SentencePackChunker):
        return common | {
            "granularity": "sentence-pack",
            "target_words": chunker.max_words,
            "overlap": f"{chunker.overlap_sentences} sentence(s) between consecutive packs",
            "sentence_splitter": chunker.sentence_splitter,
            "long_sentence": "word-split: a sentence over target_words is cut into "
            "non-overlapping word windows",
            "section_rules": "none",
            "parent_child": "none",
        }
    if isinstance(chunker, SectionAwareChunker):
        return common | {
            "granularity": "section-aware sentence-pack",
            "target_words": chunker.max_words,
            "overlap": f"{chunker.overlap_sentences} sentence(s), never across a section",
            "sentence_splitter": chunker.sentence_splitter,
            "long_sentence": "word-split: a sentence over target_words is cut into "
            "non-overlapping word windows",
            "section_rules": chunker.section_rules,
            "min_section_words": chunker.min_section_words,
            "parent_child": "each chunk records its section span as parent_span (the "
            "trimmed section, which contains the chunk) and the section label in "
            "ChunkRef.section",
        }
    raise TypeError(f"no build parameters declared for {type(chunker).__name__}")


def candidate_manifest(
    chunker: Chunker, chunks: Sequence[Chunk], *, observed_utc: str
) -> dict[str, Any]:
    """A C6 chunk manifest for a candidate chunking, over the given chunks."""
    shipped = shipped_index_manifest("chunk")
    name = chunker.chunker_id.name
    return {
        "manifest_id": f"mao-chunk-candidate-{name}-v1",
        "schema": INDEX_MANIFEST_SCHEMA,
        "index_kind": "chunk",
        "status": "candidate",
        "chunker_id": chunker.chunker_id.encode(),
        "source": dataclasses.asdict(shipped.source),
        "build_parameters": build_parameters(chunker),
        "output": {
            "kind": "derivation",
            "name": "chunk_ids",
            "integrity": "content_digest",
            "sha256": digest_of_items(chunk.chunk_id for chunk in chunks),
            "items": len(chunks),
            "observed_utc": observed_utc,
        },
        "notes": (
            "P2-4 CANDIDATE chunking (Wave 4). Not read by any loader: shipped manifests load "
            "by fixed filename from manifests/, so this file does not change "
            "combined_manifest_checksum(). The digest is over the sorted C2 chunk ids of "
            "Corpus V1 at the pinned source; re-derive with "
            "scripts/run_chunking_benchmark.py. Promotion is P2-12."
        ),
    }


def _dump(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _git_head() -> str:
    """HEAD, with ``-dirty`` when the tree has uncommitted changes (e.g. this run's own
    code, committed together with the report it writes)."""
    try:
        sha = subprocess.check_output(  # noqa: S603
            ["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True  # noqa: S607
        ).strip()
        dirty = subprocess.check_output(  # noqa: S603
            ["git", "status", "--porcelain"], cwd=str(_REPO_ROOT), text=True  # noqa: S607
        ).strip()
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - no git
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def _headline(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for entry in payload["chunkers"]:
        stats = entry["statistics"]
        for run in entry["runs"]:
            row: dict[str, Any] = {
                "chunker": entry["name"],
                "subset_id": run["subset_id"],
                "verdict_vs_whole_document": (
                    run["comparison"]["verdict"] if run["comparison"] else "reference"
                ),
                "n_chunks": stats["n_chunks"],
                "chunks_per_doc_mean": stats["chunks_per_doc"]["mean"],
                "redundancy_ratio": stats["redundancy_ratio"],
                "sentence_split_rate": stats["sentence_split_rate"],
            }
            for split, metrics in run["splits"].items():
                for metric in PRIMARY_METRICS:
                    row[f"{split}.{metric}"] = round(metrics[metric]["mean"], 4)
            rows.append(row)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--write-manifests", action="store_true")
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    args = parser.parse_args(argv)

    from mao.corpus.source import corpus_manifest, load_corpus_documents

    documents = load_corpus_documents(fetch=_refuse_fetch)
    benchmark = load_benchmark(args.benchmark)
    subsets = (
        QuerySubset.stratified_id_prefix(benchmark, n_tuning=N_TUNING, n_held_out=N_HELD_OUT),
        QuerySubset.whole_set(benchmark),
    )
    generated = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    checksum_before = combined_manifest_checksum()

    payload = benchmark_chunkers(documents, benchmark, DEFAULT_CHUNKERS, subsets=subsets)

    manifests: list[dict[str, Any]] = []
    for chunker in DEFAULT_CHUNKERS:
        if chunker.chunker_id.encode() == REFERENCE_CHUNKER_ID:
            continue
        chunks = chunk_corpus(documents, chunker)
        data = candidate_manifest(chunker, chunks, observed_utc=generated)
        path = args.manifest_dir / f"chunk.{chunker.chunker_id.name}.manifest.json"
        if args.write_manifests:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_dump(data), encoding="utf-8", newline="\n")
        manifests.append(
            {
                "path": path.relative_to(_REPO_ROOT).as_posix(),
                "chunker_id": data["chunker_id"],
                "sha256": data["output"]["sha256"],
                "items": data["output"]["items"],
            }
        )

    pin = corpus_manifest()
    reference_digest = digest_of_items(
        c.chunk_id for c in chunk_corpus(documents, WholeDocumentChunker())
    )
    report = {
        "schema": REPORT_SCHEMA,
        "generated_utc": generated,
        "code_head": _git_head(),
        "task": "MAO-P2-W4A A1 (P2-4 chunking) - CANDIDATES, no production default changed",
        "corpus": {
            "artifact_id": pin.artifact_id,
            "repo": pin.repo,
            "revision": pin.revision,
            "documents": len(documents),
        },
        "reference_chunk_digest": reference_digest,
        "reference_digest_matches_shipped": (
            reference_digest == shipped_index_manifest("chunk").output.sha256
        ),
        "combined_manifest_checksum": {
            "before": checksum_before,
            "after": combined_manifest_checksum(),
        },
        "library_versions": {"rank_bm25": metadata.version("rank_bm25"),
                             "numpy": np.__version__},
        "candidate_manifests": manifests,
        "deferred": list(DEFERRED),
        "headline": None,
        **payload,
    }
    report["headline"] = _headline(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(_dump(report), encoding="utf-8", newline="\n")
    for row in report["headline"]:
        print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
