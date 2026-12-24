"""Leg-level BM25 benchmark for the P2-6 candidate tokenizers and k1/b (W4 / A2).

Measures the BM25 leg ALONE — no dense leg, no fusion, no reranker, no vector
store and no model — on the whole-document Corpus V1 sparse corpus, and judges
every candidate against the incumbent under ``mao.eval.comparison`` (R-55). It
produces CANDIDATES: nothing here changes a production default, and the shipped
``manifests/sparse.manifest.json`` is read, never written.

What is measured, and how
-------------------------
* **Corpus.** ``load_corpus_documents()`` (the pinned, checksum-verified Corpus V1
  artifact, read from the local cache; a fetch is refused, see ``_refuse_fetch``)
  → ``build_sparse_corpus`` → C2 whole-document chunk ids. The sorted-id digest
  must equal the shipped chunk manifest's, or the run stops.
* **Code.** Indexes and scores come from ``mao.rag.retrieval.sparse``'s own
  ``build_bm25_index`` / ``bm25_scores`` — the functions the leg runs — so the
  benchmark measures the leg rather than a re-implementation of it.
* **Output.** Per query, the top 50 documents with a positive score as a C3
  ``RetrievalResult`` list (``bm25_okapi``, ``sparse.bm25``, 1-based ranks, ties
  broken by corpus order), checked by ``ranking_from_results(require_c2=True)``.
  (The production ``_bm25_search`` breaks exact ties by ``numpy.argsort``; this
  script declares corpus order instead so its output is deterministic by
  construction. Ties between distinct documents are rare on this corpus.)
* **Queries.** The RAW benchmark query text. Production feeds BM25 the
  ontology-expanded query; expansion is A3's, and holding it at the incumbent
  (i.e. off, identically for every arm) keeps any difference attributable to the
  tokenizer / k1 / b alone.
* **Arms.** ``incumbent`` (lowercase-whitespace@1.0.0, 1.5, 0.75), ``biomedical``
  and ``biomedical-stop`` at 1.5/0.75; then a k1 × b grid for the better of the two
  candidate tokenizers, chosen — tokenizer and k1/b both — on the TUNING split of
  the full set only, by nDCG@10. The grid is scored on tuning queries only, so the
  held-out split is structurally out of reach of the selection. A ``tuned`` arm
  exists only if the grid chose something other than 1.5/0.75.
* **Protocol.** Each arm is evaluated on ``sorted-id-prefix/44+16@1`` and on the
  full set, and compared with the incumbent per query; the held-out split
  decides via the paired bootstrap interval; tuning is reported, never decides.
* **Bias.** The benchmark's ``known_bias`` (title-derived queries that favour
  lexical retrieval) is carried verbatim. A sparse win here is bias-exposed.

No latency is recorded: this run is not an S1 serial measurement.

Usage::

    python -m scripts.run_sparse_benchmark                       # writes the report
    python -m scripts.run_sparse_benchmark --write-manifests     # + candidate manifests
"""
from __future__ import annotations

import argparse
import datetime as _dt
import itertools
import json
import subprocess  # noqa: S404 - reads `git rev-parse`, a fixed local argv
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from mao.artifacts.index_manifest import (  # noqa: E402
    MANIFEST_DIR,
    combined_manifest_checksum,
    digest_of_items,
    shipped_index_manifest,
)
from mao.eval.benchmark_contract import (  # noqa: E402
    SPLIT_HELD_OUT,
    SPLIT_TUNING,
    BenchmarkQuery,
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
from mao.eval.comparison import (  # noqa: E402
    DECIDING_SPLIT,
    PROTOCOL_VERSION,
    compare,
    ranking_from_results,
)
from mao.eval.run_record import QuerySubset  # noqa: E402
from mao.rag.contracts import BM25_OKAPI, RetrievalResult  # noqa: E402
from mao.rag.retrieval.sparse import (  # noqa: E402
    INCUMBENT_BM25,
    BM25Parameters,
    bm25_scores,
    build_bm25_index,
)
from mao.rag.retrieval.sparse_corpus import SPARSE_CHUNKER_ID, build_sparse_corpus  # noqa: E402
from mao.rag.retrieval.tokenize import (  # noqa: E402
    BIOMEDICAL_STOP_TOKENIZER_ID,
    BIOMEDICAL_TOKENIZER_ID,
    STOPWORDS_DIGEST,
    TOKENIZER_IDS,
    get_tokenizer,
)

REPORT_SCHEMA = "mao.reports.w4.sparse_benchmark/1.0.0"
TOP_K = 50
RETRIEVER_ID = "sparse.bm25"
SELECTION_METRIC = "ndcg_at_10"
CANDIDATE_TOKENIZERS: tuple[str, ...] = (BIOMEDICAL_TOKENIZER_ID, BIOMEDICAL_STOP_TOKENIZER_ID)
K1_GRID: tuple[float, ...] = (0.9, 1.2, 1.5, 2.0)
B_GRID: tuple[float, ...] = (0.4, 0.6, 0.75, 0.9)
INCUMBENT_ARM = "incumbent"
TUNED_ARM = "tuned"
N_TUNING, N_HELD_OUT = 44, 16

#: The shipped chunk manifest's derivation digest over Corpus V1's sorted
#: whole-document chunk ids. Checked against the manifest too, not only this.
EXPECTED_CHUNK_IDS_DIGEST = "95b9e6193dd253f457fd21ae39cc43884bcb974f7b0454f61929149301804d88"

BENCHMARK_PATH = _REPO_ROOT / "mao" / "data" / "benchmark_v1.json"
DEFAULT_OUT = _REPO_ROOT / "reports" / "w4" / "sparse" / "sparse_benchmark.json"
CANDIDATE_MANIFEST_DIR = _REPO_ROOT / "manifests" / "candidates"

QUERY_FORM = {
    "form": "raw",
    "statement": (
        "BM25 is fed the RAW benchmark query text for every arm. The production pipeline "
        "feeds BM25 the ontology-expanded query; expansion is owned by W4/A3 and is held at "
        "the incumbent here (identically absent for every arm), so any difference between "
        "arms is attributable to the tokenizer / k1 / b alone. Absolute numbers are "
        "therefore leg-level on raw queries, not production-pipeline numbers."
    ),
}

BIAS_EXPOSURE = (
    "Every query is the verbatim title of its grade-3 document, and grades 1-2 were found "
    "by title-term overlap: the set SYSTEMATICALLY FAVOURS LEXICAL RETRIEVAL. Every arm here "
    "is lexical, so the bias does not favour one arm over another by construction, but a "
    "tokenizer that matches title vocabulary more aggressively is rewarded by exactly that "
    "bias. Any sparse win reported here is BIAS-EXPOSED and indicative only; it is not "
    "evidence against dense retrieval and not a promotion case (promotion is P2-12)."
)

NOT_TAKEN: tuple[dict[str, str], ...] = (
    {
        "arm": "dense_only",
        "status": "deferred",
        "destination": "J1 fusion ablation (scripts/run_fusion_ablation.py, W4/A3) from the primary checkout",
        "reason": "needs the populated Qdrant collection, which only the primary checkout addresses; "
                  "worktree benchmarks are leg-level (no vector store, no model)",
    },
    {
        "arm": "dense_bm25_fusion",
        "status": "deferred",
        "destination": "J1 fusion ablation from the primary checkout",
        "reason": "same as dense_only; fusion/RRF tuning itself is Wave 6",
    },
    {
        "arm": "native_qdrant_sparse",
        "status": "deferred",
        "destination": "Wave 5 B2",
        "reason": "writing or rebuilding any vector collection is a W4 non-goal",
    },
    {
        "arm": "learned_sparse",
        "status": "not_taken",
        "destination": "none",
        "reason": "SPLADE-class models need a model download, GPU-scale inference and a "
                  "licence review; new runtime dependencies and downloads are W4 non-goals",
    },
    {
        "arm": "stemming",
        "status": "not_taken",
        "destination": "none",
        "reason": "no stemmer ships with the stdlib and nltk is not installed; adding a "
                  "dependency is a W4 non-goal",
    },
)


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SparseCorpus:
    """The whole-document corpus the leg indexes, parallel tuples in corpus order."""

    texts: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    doc_ids: tuple[str, ...]
    corpus_revision: str

    @property
    def chunk_ids_digest(self) -> str:
        return digest_of_items(self.chunk_ids)


def sparse_corpus_from_documents(documents: Sequence[Any], *, corpus_revision: str) -> SparseCorpus:
    """Derive the corpus exactly as the build step does (``build_sparse_corpus``)."""
    payload = build_sparse_corpus(documents, corpus_revision=corpus_revision)
    return SparseCorpus(
        texts=tuple(payload["corpus"]),
        chunk_ids=tuple(payload["chunk_ids"]),
        doc_ids=tuple(entry["doc_id"] for entry in payload["metadata"]),
        corpus_revision=corpus_revision,
    )


def _refuse_fetch(**kwargs: object) -> None:
    raise RuntimeError(
        "the pinned Corpus V1 artifact is not in the local cache and this benchmark does not "
        f"download it ({kwargs.get('repo')}@{kwargs.get('revision')}:{kwargs.get('filename')}); "
        "materialize it with an explicit build step first"
    )


def load_whole_document_corpus() -> SparseCorpus:  # pragma: no cover - reads the real artifact
    from mao.corpus.source import corpus_manifest, load_corpus_documents

    documents = load_corpus_documents(fetch=_refuse_fetch)
    corpus = sparse_corpus_from_documents(documents, corpus_revision=corpus_manifest().revision)
    pinned = shipped_index_manifest("chunk").output.sha256
    if corpus.chunk_ids_digest != pinned or pinned != EXPECTED_CHUNK_IDS_DIGEST:
        raise SystemExit(
            f"chunk-id digest {corpus.chunk_ids_digest} does not match the shipped chunk "
            f"manifest {pinned} / expected {EXPECTED_CHUNK_IDS_DIGEST}; refusing to measure"
        )
    return corpus


# ---------------------------------------------------------------------------
# one arm
# ---------------------------------------------------------------------------


def rank_query(
    index: Any, corpus: SparseCorpus, query: str, params: BM25Parameters, *, top_k: int = TOP_K
) -> tuple[RetrievalResult, ...]:
    """The leg's C3 list for *query*: top *top_k* positive scores, ties in corpus order."""
    scores = bm25_scores(index, query, params)
    order = sorted(range(len(corpus.texts)), key=lambda i: (-float(scores[i]), i))
    results: list[RetrievalResult] = []
    for i in order:
        score = float(scores[i])
        if score <= 0.0 or len(results) == top_k:
            break
        results.append(
            RetrievalResult(
                chunk_id=corpus.chunk_ids[i],
                doc_id=corpus.doc_ids[i],
                score=score,
                score_scale=BM25_OKAPI,
                retriever_id=RETRIEVER_ID,
                rank=len(results) + 1,
            )
        )
    return tuple(results)


@dataclass(frozen=True)
class ArmRun:
    params: BM25Parameters
    rankings: Mapping[str, tuple[str, ...]]
    lists_checked: int
    results_emitted: int
    empty_lists: int
    vocabulary: int
    mean_doc_tokens: float


def run_arm(
    corpus: SparseCorpus,
    params: BM25Parameters,
    queries: Sequence[BenchmarkQuery],
    *,
    top_k: int = TOP_K,
) -> ArmRun:
    """Index once, rank every query, and check every list is C3 with C2 ids."""
    index = build_bm25_index(corpus.texts, params)
    rankings: dict[str, tuple[str, ...]] = {}
    emitted = empty = 0
    for query in queries:
        results = rank_query(index, corpus, query.query, params, top_k=top_k)
        if any(result.score_scale != BM25_OKAPI for result in results):  # pragma: no cover
            raise AssertionError("a BM25 result left the bm25_okapi scale")
        rankings[query.query_id] = ranking_from_results(results, require_c2=True)
        emitted += len(results)
        empty += not results
    return ArmRun(
        params=params,
        rankings=rankings,
        lists_checked=len(queries),
        results_emitted=emitted,
        empty_lists=empty,
        vocabulary=len(index.idf),
        mean_doc_tokens=float(index.avgdl),
    )


# ---------------------------------------------------------------------------
# selection — tuning split only
# ---------------------------------------------------------------------------


def _tuning_only(bench: BenchmarkSet) -> BenchmarkSet:
    return BenchmarkSet(
        benchmark_id=bench.benchmark_id,
        generator_version=bench.generator_version,
        corpus_revision=bench.corpus_revision,
        provenance_branch=bench.provenance_branch,
        known_bias=bench.known_bias,
        queries=bench.tuning,
    )


def tuning_score(tuning_bench: BenchmarkSet, rankings: Mapping[str, Sequence[str]]) -> float:
    report = evaluate_benchmark(tuning_bench, rankings, stage=STAGE_CANDIDATE)
    return report.split(SPLIT_TUNING).mean_of(SELECTION_METRIC)


def select_tokenizer(scores: Mapping[str, float]) -> str:
    """Highest tuning score; an exact tie goes to the earlier-declared tokenizer."""
    ordered = [t for t in TOKENIZER_IDS if t in scores]
    best = ordered[0]
    for tokenizer_id in ordered[1:]:
        if scores[tokenizer_id] > scores[best]:
            best = tokenizer_id
    return best


def select_k1_b(
    scores: Mapping[tuple[float, float], float],
    *,
    preferred: tuple[float, float] = (INCUMBENT_BM25.k1, INCUMBENT_BM25.b),
) -> tuple[float, float]:
    """Highest tuning score; ties go to the shipped k1/b, then ascending (k1, b)."""
    ordered = sorted(scores, key=lambda kb: (kb != preferred, kb))
    best = ordered[0]
    for key in ordered[1:]:
        if scores[key] > scores[best]:
            best = key
    return best


def _grid_key(k1: float, b: float) -> str:
    return f"k1={k1:g},b={b:g}"


# ---------------------------------------------------------------------------
# manifests
# ---------------------------------------------------------------------------


def _tokenizer_name(tokenizer_id: str) -> str:
    return tokenizer_id.split("@", 1)[0]


def arm_manifest_name(arm_id: str, params: BM25Parameters) -> str:
    if arm_id == INCUMBENT_ARM:
        return "manifests/sparse.manifest.json"
    name = _tokenizer_name(params.tokenizer_id)
    if (params.k1, params.b) == (INCUMBENT_BM25.k1, INCUMBENT_BM25.b):
        return f"manifests/candidates/sparse.{name}.manifest.json"
    return f"manifests/candidates/sparse.{name}.k1-{params.k1:g}.b-{params.b:g}.manifest.json"


def _manifest_id(shipped_id: str, params: BM25Parameters) -> str:
    base = f"{shipped_id}-candidate-{_tokenizer_name(params.tokenizer_id)}"
    if (params.k1, params.b) == (INCUMBENT_BM25.k1, INCUMBENT_BM25.b):
        return base
    return f"{base}-k1-{params.k1:g}-b-{params.b:g}"


def candidate_manifest_payload(
    shipped: Mapping[str, Any], *, manifest_id: str, params: BM25Parameters
) -> dict[str, Any]:
    """The shipped sparse manifest with only ``manifest_id`` and ``build_parameters`` changed.

    The output pin stays the shipped one truthfully: the derived corpus file is the
    same artifact, and the index is rebuilt from it in process with these parameters.
    """
    payload = json.loads(json.dumps(shipped))  # deep copy, key order preserved
    payload["manifest_id"] = manifest_id
    payload["build_parameters"] = params.as_dict()
    return payload


def write_candidate_manifests(arms: Sequence[tuple[str, BM25Parameters]]) -> list[Path]:
    shipped = json.loads((MANIFEST_DIR / "sparse.manifest.json").read_text(encoding="utf-8"))
    written: list[Path] = []
    for arm_id, params in arms:
        if arm_id == INCUMBENT_ARM:
            continue
        path = _REPO_ROOT / arm_manifest_name(arm_id, params)
        payload = candidate_manifest_payload(
            shipped, manifest_id=_manifest_id(shipped["manifest_id"], params), params=params
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------


def _split_metrics(report: BenchmarkReport) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for split in report.splits:
        out[split.split] = {
            summary.name: {
                "mean": summary.mean,
                "ci_low": summary.ci_low,
                "ci_high": summary.ci_high,
                "n": summary.n,
            }
            for summary in split.summaries
        }
    return out


def run_benchmark(
    corpus: SparseCorpus,
    bench: BenchmarkSet,
    subsets: Sequence[QuerySubset],
    *,
    candidate_tokenizers: Sequence[str] = CANDIDATE_TOKENIZERS,
    k1_grid: Sequence[float] = K1_GRID,
    b_grid: Sequence[float] = B_GRID,
    top_k: int = TOP_K,
) -> dict[str, Any]:
    """Every arm, the tuning-only selection, and the protocol comparisons. Deterministic."""
    queries = bench.queries
    default_kb = (INCUMBENT_BM25.k1, INCUMBENT_BM25.b)

    runs: dict[str, ArmRun] = {INCUMBENT_ARM: run_arm(corpus, INCUMBENT_BM25, queries, top_k=top_k)}
    for tokenizer_id in candidate_tokenizers:
        params = BM25Parameters(tokenizer_id, *default_kb)
        runs[_tokenizer_name(tokenizer_id)] = run_arm(corpus, params, queries, top_k=top_k)

    # --- selection: tuning split only ------------------------------------
    tuning_bench = _tuning_only(bench)
    tuning_queries = bench.tuning
    tokenizer_scores = {
        tokenizer_id: tuning_score(tuning_bench, runs[_tokenizer_name(tokenizer_id)].rankings)
        for tokenizer_id in candidate_tokenizers
    }
    chosen_tokenizer = select_tokenizer(tokenizer_scores)
    grid_scores: dict[tuple[float, float], float] = {}
    for k1, b in itertools.product(k1_grid, b_grid):
        if (k1, b) == default_kb:
            rankings = runs[_tokenizer_name(chosen_tokenizer)].rankings
        else:
            params = BM25Parameters(chosen_tokenizer, k1, b)
            rankings = run_arm(corpus, params, tuning_queries, top_k=top_k).rankings
        grid_scores[(k1, b)] = tuning_score(tuning_bench, rankings)
    chosen_kb = select_k1_b(grid_scores)
    if chosen_kb != default_kb:
        runs[TUNED_ARM] = run_arm(
            corpus, BM25Parameters(chosen_tokenizer, *chosen_kb), queries, top_k=top_k
        )

    # --- evaluation and comparison on each declared subset ----------------
    arm_results: dict[str, dict[str, Any]] = {arm_id: {} for arm_id in runs}
    comparisons: list[dict[str, Any]] = []
    headline: list[dict[str, Any]] = []
    for subset in subsets:
        restricted = subset.restrict(bench)
        reports = {
            arm_id: evaluate_benchmark(restricted, run.rankings, stage=STAGE_CANDIDATE)
            for arm_id, run in runs.items()
        }
        for arm_id, report in reports.items():
            arm_results[arm_id][subset.subset_id] = _split_metrics(report)
        verdicts: dict[str, str] = {}
        for arm_id in runs:
            if arm_id == INCUMBENT_ARM:
                continue
            comparison = compare(
                reports[INCUMBENT_ARM],
                reports[arm_id],
                subset_id=subset.subset_id,
                baseline_label=INCUMBENT_ARM,
                candidate_label=arm_id,
            )
            verdicts[arm_id] = comparison.verdict
            comparisons.append(comparison.as_dict())
        for arm_id in runs:
            row: dict[str, Any] = {
                "subset_id": subset.subset_id,
                "arm_id": arm_id,
                "verdict_vs_incumbent": verdicts.get(arm_id, "baseline"),
            }
            for split in (SPLIT_HELD_OUT, SPLIT_TUNING):
                split_metrics = arm_results[arm_id][subset.subset_id].get(split, {})
                for metric in ("ndcg_at_10", "recall_at_50", "mrr_at_10"):
                    if metric in split_metrics:
                        row[f"{split}.{metric}"] = split_metrics[metric]["mean"]
            headline.append(row)

    on_boundary = chosen_kb[0] in (min(k1_grid), max(k1_grid)) or chosen_kb[1] in (min(b_grid), max(b_grid))
    caveats = [
        BIAS_EXPOSURE,
        "Leg-level only: raw queries, no expansion, no dense leg, no fusion, no reranker. A leg "
        "gain need not survive fusion; that is measured at J1, not here.",
        f"{len(runs) - 1} candidate arms are compared with one incumbent without a multiplicity "
        "correction; each verdict is read on its own interval.",
        "The 44+16@1 held-out split has 16 queries: only large effects can be distinguished there.",
    ]
    if on_boundary:
        caveats.append(
            f"The selected k1/b ({chosen_kb[0]:g}, {chosen_kb[1]:g}) lies on the edge of the declared "
            "grid, so the grid did not bracket the tuning optimum; a wider grid is a later "
            "tuning question, not something to extend after reading held-out numbers."
        )

    arms: list[dict[str, Any]] = []
    for arm_id, run in runs.items():
        role = "incumbent" if arm_id == INCUMBENT_ARM else ("tuned" if arm_id == TUNED_ARM else "candidate")
        arms.append({
            "arm_id": arm_id,
            "role": role,
            "parameters": run.params.as_dict(),
            "manifest": arm_manifest_name(arm_id, run.params),
            "index": {"vocabulary": run.vocabulary, "mean_doc_tokens": run.mean_doc_tokens},
            "c3": {
                "checked_by": "mao.eval.comparison.ranking_from_results(require_c2=True)",
                "score_scale": BM25_OKAPI,
                "retriever_id": RETRIEVER_ID,
                "lists_checked": run.lists_checked,
                "results_emitted": run.results_emitted,
                "empty_lists": run.empty_lists,
            },
            "results": arm_results[arm_id],
        })

    return {
        "schema": REPORT_SCHEMA,
        "task": "W4/A2 (P2-6 sparse retrieval)",
        "stage": STAGE_CANDIDATE,
        "retriever_id": RETRIEVER_ID,
        "top_k": top_k,
        "tie_break": "score descending, then corpus order (ascending corpus index)",
        "corpus": {
            "corpus_revision": corpus.corpus_revision,
            "documents": len(corpus.texts),
            "chunker_id": SPARSE_CHUNKER_ID.encode(),
            "chunk_ids_digest": corpus.chunk_ids_digest,
        },
        "benchmark": {
            "benchmark_id": bench.benchmark_id,
            "fingerprint": bench.fingerprint(),
            "queries": len(bench.queries),
            "split_sizes": {SPLIT_TUNING: len(bench.tuning), SPLIT_HELD_OUT: len(bench.held_out)},
            "known_bias": bench.known_bias,
            "bias_exposure": BIAS_EXPOSURE,
        },
        "query_form": QUERY_FORM,
        "protocol": {
            "version": PROTOCOL_VERSION,
            "deciding_split": DECIDING_SPLIT,
            "deciding_metrics": list(PRIMARY_METRICS),
            "reported_metrics": list(PRIMARY_METRICS + SECONDARY_METRICS),
            "subsets": [
                {"subset_id": s.subset_id, "definition": s.definition, "n_queries": len(s.query_ids)}
                for s in subsets
            ],
        },
        "tokenizers": {
            tokenizer_id: get_tokenizer(tokenizer_id).rule for tokenizer_id in TOKENIZER_IDS
        },
        "stopwords_digest": STOPWORDS_DIGEST,
        "selection": {
            "split": SPLIT_TUNING,
            "population": (
                f"the tuning split of the full set ({len(tuning_queries)} queries); held-out "
                "queries are never ranked by a grid point"
            ),
            "metric": SELECTION_METRIC,
            "tokenizer_scores": tokenizer_scores,
            "chosen_tokenizer": chosen_tokenizer,
            "tokenizer_tie_rule": "exact tie -> earlier-declared tokenizer",
            "grid": {_grid_key(k1, b): {SELECTION_METRIC: score} for (k1, b), score in grid_scores.items()},
            "chosen": {"k1": chosen_kb[0], "b": chosen_kb[1]},
            "chosen_on_grid_boundary": on_boundary,
            "grid_tie_rule": "exact tie -> the shipped k1/b (1.5, 0.75), then ascending (k1, b)",
            "tuned_arm": TUNED_ARM if TUNED_ARM in runs else None,
            "incumbent_k1_b_not_tuned": "the incumbent is held exactly as shipped",
        },
        "arms": arms,
        "comparisons": comparisons,
        "headline": headline,
        "not_taken": list(NOT_TAKEN),
        "caveats": caveats,
    }


def git_sha() -> str:  # pragma: no cover - environment
    sha = subprocess.check_output(  # noqa: S603
        ["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True
    ).strip()
    dirty = subprocess.check_output(  # noqa: S603
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(_REPO_ROOT), text=True
    ).strip()
    return f"{sha}-dirty" if dirty else sha


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - reads the real artifact
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--write-manifests", action="store_true",
                        help="also write manifests/candidates/sparse.*.manifest.json for each non-incumbent arm")
    args = parser.parse_args(argv)

    checksum_before = combined_manifest_checksum()
    corpus = load_whole_document_corpus()
    bench = load_benchmark(BENCHMARK_PATH)
    subsets = [
        QuerySubset.stratified_id_prefix(bench, n_tuning=N_TUNING, n_held_out=N_HELD_OUT),
        QuerySubset.whole_set(bench),
    ]
    report = run_benchmark(corpus, bench, subsets)
    shipped = shipped_index_manifest("sparse")
    report["code_sha"] = git_sha()
    report["generated_utc"] = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()
    report["manifests"] = {
        "combined_manifest_checksum": combined_manifest_checksum(),
        "combined_manifest_checksum_unchanged": combined_manifest_checksum() == checksum_before,
        "shipped_sparse_manifest_id": shipped.manifest_id,
        "shipped_sparse_build_parameters": dict(shipped.build_parameters),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"wrote {args.out}")
    if args.write_manifests:
        for path in write_candidate_manifests([(a["arm_id"], BM25Parameters(
                a["parameters"]["tokenizer_id"], a["parameters"]["k1"], a["parameters"]["b"]))
                for a in report["arms"]]):
            print(f"wrote {path}")
    for row in report["headline"]:
        print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
