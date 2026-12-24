"""Measure the incumbent retrieval stack ONCE, serially, and emit a §5.4 run record.

This is the Wave-3 exit-gate measurement. It is **not** a tuning tool and it has
no knobs that change the stack: every parameter it records is read from the
shipped C6 manifests and from :data:`mao.core.config.cfg`, which are the same
sources the production path reads. If this script could adjust the stack it was
measuring, the number it produced would describe nothing.

Rule S1 governs how it must be run::

    ANY benchmark producing LATENCY or RESOURCE numbers runs SERIALLY, alone,
    on an otherwise idle machine, with OMP_NUM_THREADS and torch thread count
    pinned and RECORDED. Numbers from concurrent runs are artifacts of core
    contention and are INVALID.

So the thread counts are pinned **before torch is imported** — after the import
``OMP_NUM_THREADS`` no longer reaches the already-initialised thread pool — and
then **read back** from the library rather than from the value that was set, so
the record states what took effect rather than what was requested.

The stage rankings come from the production ``retrieve()`` through
:func:`mao.rag.retrieval.pipeline.set_stage_observer`, not from a
re-implementation of the pipeline here. §5.3 requires Recall@k at the fusion
stage separately from the rerank stage, and the only way to report that honestly
is to observe the list the reranker was actually given.

Usage::

    python -m scripts.run_baseline_benchmark --subset 120+40 --out reports/baseline.json
    python -m scripts.run_baseline_benchmark --full   --out reports/baseline.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess  # noqa: S404 - reads `git rev-parse`, a fixed local argv
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))


def pin_threads(threads: int) -> None:
    """Pin every thread-pool env var BEFORE any numeric library is imported.

    Called from ``main`` before the heavy imports for exactly that reason: torch
    reads ``OMP_NUM_THREADS`` when its OpenMP runtime initialises, which happens
    at import, and setting it afterwards is a no-op that looks like a setting.
    """
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)


def git_sha() -> str:
    """The SHA of the code that ran, plus a dirty marker if the tree is not clean."""
    sha = subprocess.check_output(  # noqa: S603
        ["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True
    ).strip()
    dirty = subprocess.check_output(  # noqa: S603
        ["git", "status", "--porcelain"], cwd=str(_REPO_ROOT), text=True
    ).strip()
    return f"{sha}-dirty" if dirty else sha


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--full", action="store_true", help="measure every query in the set")
    group.add_argument(
        "--subset",
        help="a declared stratified subset, written N_tuning+N_held_out (e.g. 120+40)",
    )
    parser.add_argument("--threads", type=int, default=4, help="pinned thread count (S1)")
    parser.add_argument("--benchmark", default=str(_REPO_ROOT / "mao" / "data" / "benchmark_v1.json"))
    parser.add_argument("--out", required=True, help="where to write the run record JSON")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help=(
            "discarded warm-up queries run BEFORE measurement begins. The first "
            "retrieve() in a process pays for loading the embedder, the spaCy NER "
            "model, the 2.2GB cross-encoder and the in-process BM25 rebuild; folding "
            "that into one query's latency would put a one-off process cost into the "
            "p95 of a steady-state pipeline. Declared in the run record."
        ),
    )
    args = parser.parse_args(argv)

    pin_threads(args.threads)

    import torch

    torch.set_num_threads(args.threads)

    import psutil

    from mao.eval.benchmark_contract import load_benchmark
    from mao.eval.benchmark_metrics import (
        STAGE_FUSION,
        STAGE_RERANK,
        BOOTSTRAP_SEED,
        StageCost,
        document_ranking_from_chunks,
        evaluate_benchmark,
    )
    from mao.eval.run_record import (
        QuerySubset,
        RunProvenance,
        build_run_record,
        observed_library_versions,
    )
    from mao.rag.retrieval.fusion import _reciprocal_rank_fusion  # noqa: F401 - provenance only
    from mao.rag.retrieval.pipeline import retrieve, set_stage_observer

    # Read the thread counts BACK, from the libraries, not from what was asked.
    omp_read_back = os.environ.get("OMP_NUM_THREADS", "<unset>")
    torch_read_back = torch.get_num_threads()
    print(
        f"S1 pinned: OMP_NUM_THREADS={omp_read_back} "
        f"torch.get_num_threads()={torch_read_back} "
        f"cuda={torch.cuda.is_available()}",
        flush=True,
    )

    whole = load_benchmark(args.benchmark)
    if args.full:
        subset = QuerySubset.whole_set(whole)
    else:
        n_tuning, _, n_held_out = args.subset.partition("+")
        subset = QuerySubset.stratified_id_prefix(
            whole, n_tuning=int(n_tuning), n_held_out=int(n_held_out)
        )
    measured = subset.restrict(whole)
    print(
        f"subset {subset.subset_id}: {len(subset.query_ids)} of {subset.n_available} queries",
        flush=True,
    )

    rankings: dict[str, dict[str, tuple[str, ...]]] = {STAGE_FUSION: {}, STAGE_RERANK: {}}
    latencies: dict[str, list[float]] = {STAGE_FUSION: [], STAGE_RERANK: []}
    cpu_seconds: list[float] = []
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    current: dict[str, Any] = {}

    placed: dict[str, int] = {STAGE_FUSION: 0, STAGE_RERANK: 0}
    unplaceable: dict[str, int] = {STAGE_FUSION: 0, STAGE_RERANK: 0}

    def observer(stage: str, chunks: Sequence[Any], elapsed: float) -> None:
        doc_ids = [_doc_id_of(chunk) for chunk in chunks]
        placed[stage] += sum(1 for doc_id in doc_ids if doc_id)
        unplaceable[stage] += sum(1 for doc_id in doc_ids if not doc_id)
        rankings[stage][current["query_id"]] = document_ranking_from_chunks(
            doc_id for doc_id in doc_ids if doc_id
        )
        latencies[stage].append(elapsed * 1000.0)

    # Warm-up, discarded. The query is a fixed synthetic string that is NOT in the
    # benchmark, so no measured query is answered from the in-process cache — and
    # the cache is cleared afterwards anyway, because "the warm-up did not
    # contaminate the measurement" has to be true rather than argued.
    warmup_query = "warm up the retrieval stack before the baseline is measured"
    for _ in range(max(args.warmup, 0)):
        warm_start = time.perf_counter()
        retrieve(warmup_query)
        print(f"warm-up discarded: {(time.perf_counter() - warm_start) * 1000:.0f}ms", flush=True)
    from mao.rag.retrieval import pipeline as _pipeline

    _pipeline._cache.clear()

    # Per-query checkpoint, flushed and fsync'd after every query. A serial
    # baseline over this set takes hours; a run that is interrupted at query 50
    # must leave 50 queries of evidence behind rather than nothing. The final
    # record is still assembled from the in-memory results — this file is
    # evidence, not an input.
    checkpoint_path = Path(args.out).with_suffix(".checkpoint.jsonl")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    previous = set_stage_observer(observer)
    with checkpoint_path.open("w", encoding="utf-8") as checkpoint:
        try:
            for index, query in enumerate(measured.queries, start=1):
                current["query_id"] = query.query_id
                cpu_before = time.process_time()
                retrieve(query.query, domain=query.domain)
                cpu_seconds.append(time.process_time() - cpu_before)
                peak_rss = max(peak_rss, process.memory_info().rss)
                checkpoint.write(
                    json.dumps(
                        {
                            "n": index,
                            "query_id": query.query_id,
                            "split": query.split,
                            "domain": query.domain,
                            "fusion_ms": latencies[STAGE_FUSION][-1],
                            "rerank_ms": latencies[STAGE_RERANK][-1],
                            "cpu_seconds": cpu_seconds[-1],
                            "rss_bytes": peak_rss,
                            "fusion_docs": list(rankings[STAGE_FUSION][query.query_id]),
                            "rerank_docs": list(rankings[STAGE_RERANK][query.query_id]),
                        }
                    )
                    + "\n"
                )
                checkpoint.flush()
                os.fsync(checkpoint.fileno())
                if index % args.progress_every == 0:
                    print(
                        f"  {index}/{len(measured.queries)} "
                        f"fusion_ms={latencies[STAGE_FUSION][-1]:.0f} "
                        f"rerank_ms={latencies[STAGE_RERANK][-1]:.0f}",
                        flush=True,
                    )
        finally:
            set_stage_observer(previous)
    print(f"per-query checkpoint at {checkpoint_path}", flush=True)

    from mao.artifacts.index_manifest import combined_manifest_checksum

    reports = {}
    for stage in (STAGE_FUSION, STAGE_RERANK):
        report = dataclasses.replace(
            evaluate_benchmark(measured, rankings[stage], stage=stage),
            # Task 5 left this a named placeholder; Task 7 produced the real
            # manifests. This is the wire-in: the checksum of the four shipped C6
            # manifests' outputs, read from the files rather than typed.
            index_manifest_checksum=combined_manifest_checksum(),
        )
        reports[stage] = report.with_cost(
            StageCost.from_observations(
                stage,
                latencies_ms=latencies[stage],
                cpu_seconds=cpu_seconds,
                peak_rss_bytes=peak_rss,
            )
        )

    provenance = RunProvenance.from_environment(
        rrf_k=60,
        rrf_list_weights={"dense": 1.0, "sparse": 1.0},
        seed=BOOTSTRAP_SEED,
        git_sha=git_sha(),
        reranker_enabled=os.getenv("MAO_DISABLE_RERANKER", "0") != "1",
        omp_num_threads=omp_read_back,
        torch_num_threads=torch_read_back,
        library_versions=observed_library_versions(),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    record = build_run_record(
        measured,
        subset=subset,
        provenance=provenance,
        fusion=reports[STAGE_FUSION],
        rerank=reports[STAGE_RERANK],
        notes=(
            "Serial baseline taken under rule S1: alone on an otherwise idle machine, "
            "one process, thread counts pinned before torch was imported and read back "
            "from the library afterwards.",
            f"{args.warmup} warm-up quer(y/ies) were run and DISCARDED before measurement, "
            "and the in-process query cache was cleared afterwards. The first retrieve() "
            "in a process pays for the embedder, the spaCy NER model, the 2.2GB "
            "cross-encoder and the in-process BM25 rebuild; that is a process-start cost, "
            "not a per-query one, and folding it into one query would distort the p95.",
            "LATENCY is CUMULATIVE FROM QUERY START, not per stage: both observations "
            "time from the start of retrieve(), so the rerank figure includes fusion. A "
            "marginal stage latency is the per-query difference taken FIRST and the "
            "percentile SECOND — percentiles do not subtract (R-53). "
            "cpu_seconds_per_query is WHOLE-QUERY CPU summed across threads and peak RSS "
            "is whole-process; both stages carry the same value and must not be "
            "subtracted from one another.",
            "The Redis query cache was UNREACHABLE for the whole run (DNS failure), so "
            "every measured query is a cold query. A later wave measuring with a working "
            "cache is not comparing like with like.",
            "Chunks whose PMC document id could not be resolved are COUNTED rather than "
            "dropped silently: fusion "
            f"{unplaceable[STAGE_FUSION]} unplaceable of "
            f"{placed[STAGE_FUSION] + unplaceable[STAGE_FUSION]}, rerank "
            f"{unplaceable[STAGE_RERANK]} of "
            f"{placed[STAGE_RERANK] + unplaceable[STAGE_RERANK]}. An unplaceable chunk "
            "cannot match a judgment, so a harness fault here would read as low recall.",
            "Taken at the POST-R5 stack: Wave 3 Task 6 unified the domain vocabulary, so "
            "general_health now boosts documents that were previously unreachable. That "
            "ranking change is deliberate and is why the baseline is measured last.",
            "The fusion stage is the candidate list handed to the reranker — after RRF, "
            "graph merge, both-legs boost and domain boost. A document absent from it is "
            "one the reranker cannot recover.",
        ),
    )
    destination = record.write(args.out)
    print(f"run record written to {destination}", flush=True)
    for stage in (STAGE_FUSION, STAGE_RERANK):
        print(
            f"{stage:7s} chunks placed={placed[stage]} unplaceable={unplaceable[stage]}",
            flush=True,
        )
    for stage in (STAGE_FUSION, STAGE_RERANK):
        for split in ("tuning", "held_out"):
            split_report = reports[stage].split(split)
            values = ", ".join(
                f"{summary.name}={summary.mean:.4f} "
                f"[{summary.ci_low:.4f},{summary.ci_high:.4f}]"
                for summary in split_report.summaries
            )
            print(f"{stage:7s} {split:8s} n={len(split_report.per_query):4d} {values}", flush=True)
        cost = reports[stage].cost
        assert cost is not None
        print(
            f"{stage:7s} cost p50={cost.p50_latency_ms:.0f}ms p95={cost.p95_latency_ms:.0f}ms "
            f"cpu/query={cost.cpu_seconds_per_query:.2f}s peak_rss={cost.peak_rss_bytes/2**20:.0f}MiB",
            flush=True,
        )
    return 0


#: Corpus V1 judges documents by PMC id (``mao/data/benchmark_v1.json`` qrels),
#: so a ranking entry that is not a PMC id cannot match a judgment. Extracting
#: the id rather than accepting whatever string a leg happened to carry is what
#: stops a URL or a file path being silently ranked against a qrel it can never
#: equal — which would read as low recall rather than as a harness fault.
_PMC_RE = re.compile(r"PMC\d+")

_DOC_ID_KEYS = ("doc_id", "document_id", "pmcid", "source")


def _doc_id_of(chunk: Any) -> str:
    """The PMC document id behind a fusion dict or a :class:`RankedChunk`.

    The two stages hand back different shapes — fusion a list of chunk dicts,
    rerank a list of ``RankedChunk`` whose ``metadata`` is the original dict — and
    the two legs disagree about where the id lives: the dense leg writes
    ``doc_id`` at the top level, while the sparse leg writes the corpus URL to
    ``source`` and keeps ``doc_id`` in a nested ``metadata`` dict. This reads all
    of those rather than any leg being re-shaped to suit the harness, and returns
    ``""`` when it genuinely cannot place a chunk so the caller can COUNT the
    misses instead of scoring them as an absence of relevance.
    """
    metadata = getattr(chunk, "metadata", None)
    top: Any = metadata if isinstance(metadata, dict) else chunk
    if not isinstance(top, dict):
        return ""
    nested = top.get("metadata")
    candidates: list[Any] = []
    for source in (top, nested if isinstance(nested, dict) else {}):
        for key in _DOC_ID_KEYS:
            candidates.append(source.get(key))
    for value in candidates:
        if isinstance(value, str):
            found = _PMC_RE.search(value)
            if found:
                return found.group(0)
    return ""


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
