"""P2-6/P2-7 (deferred from Wave 4 to B2): Qdrant NATIVE sparse retrieval vs the rank_bm25 incumbent.

A **leg-level, quality-only** measurement at ``whole-document@1.0.0`` over
Corpus V1, run in Qdrant *local mode* (no server, R-52; S2).

Arms
----
``incumbent``  ``rank_bm25.BM25Okapi`` over the incumbent tokenizer
               (``str.lower().split()``), k1=1.5, b=0.75, epsilon=0.25 — the exact
               code path A1's chunking benchmark measured (``ChunkIndex``).
``native``     a Qdrant sparse vector per document with the ``IDF`` modifier. The
               client writes the BM25 term-frequency saturation
               ``tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl))`` with the same k1/b and
               tokenizer; the server applies its IDF, ``ln(1 + (N − n + 0.5)/(n + 0.5))``,
               at query time. Query values are term counts, which is how BM25Okapi
               sums a repeated query term.

The two differ **by design** in one place — the IDF formula: Okapi's
``ln((N − n + 0.5)/(n + 0.5))`` with an epsilon floor for common terms versus
Qdrant's always-positive ``ln(1 + …)`` — so this measures whether moving BM25 into
the vector store (the S5 memory concern at V4: an in-process BM25Okapi over V4 is
a multi-GB structure) costs quality. Native HYBRID (server-side fusion) is fusion
and belongs to Wave 6 (S4); it is not measured here.

Usage::

    python -m scripts.run_native_sparse_benchmark
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from mao.eval.benchmark_contract import SPLIT_HELD_OUT, SPLIT_TUNING, BenchmarkSet, load_benchmark  # noqa: E402
from mao.eval.benchmark_metrics import PRIMARY_METRICS, STAGE_CANDIDATE, evaluate_benchmark  # noqa: E402
from mao.eval.comparison import PROTOCOL_VERSION, compare, ranking_from_results  # noqa: E402
from mao.eval.run_record import QuerySubset  # noqa: E402
from mao.rag.chunking import ChunkableDocument, WholeDocumentChunker  # noqa: E402
from mao.rag.contracts import UNCALIBRATED, ChunkRef, RetrievalResult  # noqa: E402
from scripts.run_chunking_benchmark import ChunkIndex, chunk_corpus  # noqa: E402

REPORT_SCHEMA = "mao.reports.w5.native_sparse_benchmark/1.0.0"
K1 = 1.5
B = 0.75
TOP = 50
SPARSE_NAME = "bm25"
COLLECTION = "native_sparse_local"
N_TUNING = 44
N_HELD_OUT = 16
DEFAULT_BENCHMARK = _REPO_ROOT / "mao" / "data" / "benchmark_v1.json"
DEFAULT_OUT = _REPO_ROOT / "reports" / "w5" / "vector" / "native_sparse_benchmark.json"


def tokenize(text: str) -> list[str]:
    """The incumbent BM25 tokenizer (lowercase-whitespace@1.0.0)."""
    return text.lower().split()


class NativeSparseIndex:
    """One Qdrant local-mode collection of BM25-saturated sparse vectors with server IDF."""

    def __init__(self, refs: Sequence[ChunkRef], texts: Sequence[str], *, k1: float = K1, b: float = B) -> None:
        from qdrant_client import models

        from mao.rag.vector_topology import local_qdrant_client

        self.refs = tuple(refs)
        tokenized = [tokenize(text) for text in texts]
        self.vocabulary = {term: i for i, term in enumerate(sorted({t for doc in tokenized for t in doc}))}
        avgdl = statistics.fmean(len(doc) for doc in tokenized)
        self.client = local_qdrant_client()
        self.client.create_collection(
            COLLECTION, vectors_config={},
            sparse_vectors_config={SPARSE_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        points = []
        for row, doc in enumerate(tokenized):
            counts = Counter(doc)
            norm = k1 * (1 - b + b * len(doc) / avgdl)
            terms = sorted(counts, key=self.vocabulary.__getitem__)
            ids = [self.vocabulary[t] for t in terms]
            values = [counts[t] * (k1 + 1) / (counts[t] + norm) for t in terms]
            points.append(models.PointStruct(id=row, vector={SPARSE_NAME: models.SparseVector(indices=ids, values=values)}))
        self.client.upsert(COLLECTION, points=points)

    def query_vector(self, query: str) -> tuple[list[int], list[float]]:
        counts = Counter(t for t in tokenize(query) if t in self.vocabulary)
        ids = sorted(self.vocabulary[t] for t in counts)
        by_id = {self.vocabulary[t]: float(n) for t, n in counts.items()}
        return ids, [by_id[i] for i in ids]

    def search(self, query: str, *, limit: int = TOP) -> tuple[RetrievalResult, ...]:
        from qdrant_client import models

        ids, values = self.query_vector(query)
        if not ids:
            return ()
        hits = self.client.query_points(COLLECTION, query=models.SparseVector(indices=ids, values=values),
                                        using=SPARSE_NAME, limit=limit).points
        # Ties: Qdrant's order is not specified, so break them by row order like the incumbent.
        ordered = sorted(hits, key=lambda h: (-h.score, int(h.id)))
        return tuple(
            RetrievalResult.for_chunk(self.refs[int(h.id)], score=float(h.score), score_scale=UNCALIBRATED,
                                      retriever_id="sparse.qdrant-native", rank=rank)
            for rank, h in enumerate(ordered, start=1)
        )


def _agreement(a: Sequence[str], b: Sequence[str], k: int) -> float:
    return len(set(a[:k]) & set(b[:k])) / k if k else 0.0


def measure(documents: Sequence[ChunkableDocument], benchmark: BenchmarkSet, subsets: Sequence[QuerySubset]) -> dict[str, Any]:
    chunks = chunk_corpus(documents, WholeDocumentChunker())
    texts = {d.pmcid: d.text for d in documents}
    incumbent = ChunkIndex.build(documents, WholeDocumentChunker())
    native = NativeSparseIndex([c.ref for c in chunks], [c.text_from(texts[c.doc_id]) for c in chunks])
    rankings: dict[str, dict[str, tuple[str, ...]]] = {"incumbent": {}, "native": {}}
    for query in benchmark.queries:
        rankings["incumbent"][query.query_id] = ranking_from_results(
            incumbent.search(query.query, min_docs=TOP, max_chunks=2000), require_c2=True)
        rankings["native"][query.query_id] = ranking_from_results(native.search(query.query), require_c2=True)
    runs = []
    for subset in subsets:
        measured = subset.restrict(benchmark)
        reports = {arm: evaluate_benchmark(measured, {q.query_id: r[q.query_id] for q in measured.queries},
                                           stage=STAGE_CANDIDATE) for arm, r in rankings.items()}
        comparison = compare(reports["incumbent"], reports["native"], subset_id=subset.subset_id,
                             baseline_label="sparse.bm25 (rank_bm25 incumbent)", candidate_label="sparse.qdrant-native")
        runs.append({
            "subset_id": subset.subset_id,
            "splits": {arm: {split: {m: round(rep.split(split).mean_of(m), 6) for m in PRIMARY_METRICS}
                             for split in (SPLIT_TUNING, SPLIT_HELD_OUT)} for arm, rep in reports.items()},
            "comparison": comparison.as_dict(),
        })
    ids = list(rankings["incumbent"])
    agreement = {
        f"top{k}_overlap_mean": round(statistics.fmean(
            _agreement(rankings["incumbent"][q], rankings["native"][q], k) for q in ids), 6)
        for k in (1, 10, 50)
    }
    agreement["identical_top10_lists"] = sum(rankings["incumbent"][q][:10] == rankings["native"][q][:10] for q in ids)
    return {"documents": len(documents), "vocabulary": len(native.vocabulary), "runs": runs,
            "ranking_agreement": agreement, "queries": len(ids)}


def okapi_vs_qdrant_idf(n_docs: int, df: int) -> dict[str, float]:
    """The one designed difference, for the report: both IDFs at one document frequency."""
    return {"okapi": math.log((n_docs - df + 0.5) / (df + 0.5)), "qdrant": math.log(1 + (n_docs - df + 0.5) / (df + 0.5))}


def _refuse_fetch(**kwargs: object) -> None:
    raise RuntimeError(f"attempted to download the corpus ({kwargs}); materialise it first")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    from mao.corpus.source import corpus_manifest, load_corpus_documents

    documents = load_corpus_documents(fetch=_refuse_fetch)
    benchmark = load_benchmark(args.benchmark)
    subsets = (QuerySubset.stratified_id_prefix(benchmark, n_tuning=N_TUNING, n_held_out=N_HELD_OUT),
               QuerySubset.whole_set(benchmark))
    result = measure(documents, benchmark, subsets)
    pin = corpus_manifest()
    report: Mapping[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "task": "MAO-P2-W5B B2 (native Qdrant sparse, deferred from Wave 4) - CANDIDATE, no default changed",
        "protocol": PROTOCOL_VERSION,
        "benchmark_id": benchmark.benchmark_id,
        "benchmark_fingerprint": benchmark.fingerprint(),
        "known_bias": benchmark.known_bias,
        "bias_exposed": True,
        "corpus": {"artifact_id": pin.artifact_id, "revision": pin.revision},
        "chunker_id": WholeDocumentChunker().chunker_id.encode(),
        "arms": {
            "incumbent": "rank_bm25.BM25Okapi k1=1.5 b=0.75 epsilon=0.25, lowercase-whitespace@1.0.0",
            "native": "Qdrant sparse vector, Modifier.IDF, client BM25 tf saturation k1=1.5 b=0.75, same tokenizer",
        },
        "designed_difference": {
            "idf": "Okapi ln((N-n+0.5)/(n+0.5)) with epsilon floor vs Qdrant ln(1+(N-n+0.5)/(n+0.5))",
            "example_N584": {f"df={df}": okapi_vs_qdrant_idf(584, df) for df in (1, 50, 292, 500)},
        },
        "backend": "qdrant-client local mode (in-process; no server, R-52)",
        "library_versions": {"qdrant_client": metadata.version("qdrant-client"), "rank_bm25": metadata.version("rank_bm25")},
        "deferred": [{"metric": "native_hybrid", "destination": "Wave 6 (S4)", "reason": "server-side fusion is fusion"},
                     {"metric": "latency_and_memory", "destination": "V2+ sizing (S5) / P2-12",
                      "reason": "no timing in a parallel run (S1); local mode is not the server's memory profile"}],
        **result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for run in result["runs"]:
        print(run["subset_id"], run["comparison"]["verdict"], json.dumps(run["splits"]))
    print(json.dumps(result["ranking_agreement"]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
