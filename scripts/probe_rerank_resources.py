"""P2-9 (Wave 6, C2): what each registered reranker costs on this host - S1, serial, alone.

Run with nothing else on the machine. Threads are pinned before torch loads and
read back. For each reranker, one fresh process (so load time and RSS are its own):

* load time and RSS after load;
* rerank latency per query at top_n 10 / 20 / 30 / 50 over the first
  ``--queries`` queries of ``sorted-id-prefix/44+16@1``, on the FROZEN fusion
  candidates (a discarded warm-up query first); p50/p95 and CPU-seconds per query;
* throughput (pairs/s) at batch sizes 1, 8 and 32 on one fixed set of 32 pairs
  (batchability);
* peak RSS over the whole run.

Cost/query: every reranker here is local, so the marginal API cost is 0; the
cost is CPU-seconds per query on this host, recorded as such.

Usage (primary checkout, machine otherwise idle)::

    python -m scripts.probe_rerank_resources --threads 4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess  # noqa: S404 - re-invokes this module with a fixed argv
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

SCHEMA = "mao.reports.w6.rerank_resource_probe/1.0.0"
TOP_N_GRID: tuple[int, ...] = (10, 20, 30, 50)
BATCH_GRID: tuple[int, ...] = (1, 8, 32)
BATCHABILITY_PAIRS = 16
DEFAULT_OUT = _REPO_ROOT / "reports" / "w6" / "rerank" / "resource_probe.json"


def _rss() -> int:
    import psutil

    return int(psutil.Process().memory_info().rss)


def _percentile(values: Sequence[float], fraction: float) -> float:
    from mao.eval.benchmark_metrics import percentile

    return percentile(values, fraction)


def measure_one(spec_id: str, threads: int, n_queries: int) -> dict[str, Any]:
    """Runs inside a fresh process: pin, load, time."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch

    torch.set_num_threads(threads)
    from mao.eval.benchmark_contract import load_benchmark
    from mao.eval.run_record import QuerySubset
    from scripts import fusion_legs
    from scripts.rerank_encoders import load_reranker
    from scripts.run_rerank_benchmark import DEFAULT_BENCHMARK, DEFAULT_FROZEN, frozen_candidates

    benchmark = load_benchmark(DEFAULT_BENCHMARK)
    subset = QuerySubset.stratified_id_prefix(benchmark, n_tuning=44, n_held_out=16).restrict(benchmark)
    _, _, lists, identity = frozen_candidates(DEFAULT_FROZEN, benchmark)
    texts = fusion_legs.text_for(identity)
    queries = list(subset.queries)[: n_queries + 1]
    rss_before = _rss()
    started = time.perf_counter()
    reranker = load_reranker(spec_id)
    load_s = time.perf_counter() - started
    rss_loaded = _rss()
    peak = rss_loaded

    def passages(query_id: str, top_n: int) -> list[str]:
        return [texts[(r.chunk_id, r.doc_id)] for r in lists[query_id][:top_n]]

    warm = queries[0]
    reranker.score(warm.query, passages(warm.query_id, 10))  # discarded
    latency: dict[str, Any] = {}
    for top_n in TOP_N_GRID:
        wall, cpu = [], []
        for q in queries[1:]:
            c0, t0 = time.process_time(), time.perf_counter()
            reranker.score(q.query, passages(q.query_id, top_n), batch_size=16)
            wall.append((time.perf_counter() - t0) * 1000.0)
            cpu.append(time.process_time() - c0)
            peak = max(peak, _rss())
        latency[str(top_n)] = {"n": len(wall), "p50_ms": _percentile(wall, 0.5), "p95_ms": _percentile(wall, 0.95),
                               "mean_cpu_seconds": sum(cpu) / len(cpu), "pairs_per_query": top_n}
    fixed = passages(queries[1].query_id, BATCHABILITY_PAIRS)
    throughput: dict[str, float] = {}
    for batch in BATCH_GRID:
        t0 = time.perf_counter()
        reranker.score(queries[1].query, fixed, batch_size=batch)
        throughput[str(batch)] = len(fixed) / (time.perf_counter() - t0)
        peak = max(peak, _rss())
    return {
        "spec_id": spec_id,
        "threads": {"OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"], "torch": torch.get_num_threads()},
        "load_seconds": load_s,
        "rss_before_load_mib": rss_before / 2**20,
        "rss_after_load_mib": rss_loaded / 2**20,
        "peak_rss_mib": peak / 2**20,
        "latency_by_top_n": latency,
        "pairs_per_second_by_batch": throughput,
        "queries_timed": [q.query_id for q in queries[1:]],
        "api_cost_per_query_usd": 0.0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--queries", type=int, default=3)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.one:
        print("RESULT " + json.dumps(measure_one(args.one, args.threads, args.queries)), flush=True)
        return 0

    from mao.rag.reranker_registry import REGISTRY
    from scripts.run_baseline_benchmark import git_sha

    specs: dict[str, Any] = {}
    for spec_id in REGISTRY:  # one fresh process each, serially (S1)
        out = subprocess.run(  # noqa: S603
            [sys.executable, "-m", "scripts.probe_rerank_resources", "--one", spec_id, "--threads", str(args.threads),
             "--queries", str(args.queries)],
            cwd=str(_REPO_ROOT), check=True, capture_output=True, text=True,
        )
        line = next(ln for ln in out.stdout.splitlines() if ln.startswith("RESULT "))
        specs[spec_id] = json.loads(line[len("RESULT "):])
        print(spec_id, json.dumps(specs[spec_id]["latency_by_top_n"]), flush=True)
    report = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "git_sha": git_sha(),
        "S1": "serial, one fresh process per reranker, machine otherwise idle, threads pinned and read back",
        "device": "cpu",
        "candidates": "the frozen fusion candidate's lists (manifests/candidates/fusion.candidate.json)",
        "cost_note": "local models: API cost 0; the cost is CPU-seconds per query on this host",
        "specs": specs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
