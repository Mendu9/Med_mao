"""S1 resource probe (Wave 7, E7): rerank cost at the SELECTED identity, one fresh process per reranker.

Run ALONE on an otherwise idle machine (S1). For every registered reranker a child process
loads it from its byte-verified snapshot, records load time and peak RSS, then reranks the
selected fusion list's top_n=20 for the 60 queries of sorted-id-prefix/44+16@1 (one warm-up
query first), recording per-query wall latency. Threads are pinned and recorded. The
no-reranker fallback costs nothing measurable here (a list cut).

Usage (primary checkout, nothing else running)::

    python -m scripts.probe_package_resources --threads 4
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_DIR = _REPO_ROOT / "reports" / "w7" / "eval"
TOP_N = 20


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def one(spec_id: str, directory: Path, threads: int) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import psutil
    import torch

    torch.set_num_threads(threads)
    from mao.eval.benchmark_contract import load_benchmark
    from mao.eval.run_record import QuerySubset
    from scripts.rerank_encoders import load_reranker
    from scripts.run_package_evaluation import DEFAULT_BENCHMARK, load_selected, texts_for_selected

    benchmark = load_benchmark(DEFAULT_BENCHMARK)
    subset = QuerySubset.stratified_id_prefix(benchmark, n_tuning=44, n_held_out=16).restrict(benchmark)
    payload, lists = load_selected(directory)
    texts = texts_for_selected(payload["identity"])
    process = psutil.Process()
    rss_before = process.memory_info().rss
    started = time.perf_counter()
    reranker = load_reranker(spec_id)
    load_s = time.perf_counter() - started
    peak = process.memory_info().rss

    def run(query: Any) -> float:
        passages = [texts[(r.chunk_id, r.doc_id)] for r in lists[query.query_id][:TOP_N]]
        t = time.perf_counter()
        reranker.score(query.query, passages, batch_size=TOP_N)
        return (time.perf_counter() - t) * 1000.0

    queries = list(subset.queries)
    run(queries[0])  # warm-up, not recorded
    latencies = []
    for query in queries:
        latencies.append(run(query))
        peak = max(peak, process.memory_info().rss)
    return {
        "spec": spec_id, "top_n": TOP_N, "queries": len(latencies), "load_s": round(load_s, 3),
        "p50_ms": round(statistics.median(latencies), 1), "p95_ms": round(_percentile(latencies, 0.95), 1),
        "mean_ms": round(statistics.fmean(latencies), 1), "pairs_per_s": round(TOP_N * 1000.0 / statistics.fmean(latencies), 2),
        "peak_rss_mib": round(peak / 2 ** 20, 1), "rss_before_load_mib": round(rss_before / 2 ** 20, 1),
        "threads": {"OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"], "torch": torch.get_num_threads()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--one", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--specs", default=None, help="comma-separated specs to measure (default: all)")
    parser.add_argument("--import-w6", type=Path, default=None,
                        help="W6 resource_probe.json whose top_n-20 numbers are imported for specs not measured "
                             "here - valid only when the selected lists ARE the W6 frozen candidate lists")
    args = parser.parse_args(argv)
    if args.one:
        print("RESULT " + json.dumps(one(args.one, args.dir, args.threads)), flush=True)
        return 0
    from mao.rag.reranker_registry import REGISTRY
    from scripts.run_baseline_benchmark import git_sha

    selected = json.loads((args.dir / "selected_lists.json").read_text(encoding="utf-8"))
    measured = [s for s in REGISTRY if args.specs is None or s in args.specs.split(",")]
    results: dict[str, Any] = {}
    if args.import_w6 is not None:
        w6 = json.loads(args.import_w6.read_text(encoding="utf-8"))
        w6_lists = json.loads((_REPO_ROOT / "manifests" / "candidates" / "fusion.candidate.json")
                              .read_text(encoding="utf-8"))["candidate_lists_sha256"]
        if selected["lists_sha256"] != w6_lists:
            raise SystemExit("the selected lists are not the W6 frozen lists; W6 latencies do not transfer")
        for spec_id in (s for s in REGISTRY if s not in measured and s in w6["specs"]):
            row = w6["specs"][spec_id]["latency_by_top_n"][str(TOP_N)]
            results[spec_id] = {"spec": spec_id, "top_n": TOP_N, "p50_ms": row["p50_ms"], "p95_ms": row.get("p95_ms"),
                                "queries": row.get("n"),
                                "peak_rss_mib": w6["specs"][spec_id].get("peak_rss_mib"),
                                "source": f"imported from {args.import_w6.as_posix()} (W6 S1, same lists, same top_n)"}
    for spec_id in measured:  # serial: one child at a time (S1)
        proc = subprocess.run([sys.executable, "-m", "scripts.probe_package_resources", "--one", spec_id,
                               "--threads", str(args.threads), "--dir", str(args.dir)],
                              cwd=_REPO_ROOT, capture_output=True, text=True, check=True)
        line = next(x for x in proc.stdout.splitlines() if x.startswith("RESULT "))
        results[spec_id] = json.loads(line[len("RESULT "):])
        print(f"{spec_id}: p50 {results[spec_id]['p50_ms']} ms, peak RSS {results[spec_id]['peak_rss_mib']} MiB", flush=True)
    record = {
        "schema": "mao.reports.w7.resource_probe/1.0.0",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "git_sha": git_sha(),
        "S1": "serial, one fresh process per reranker, machine otherwise idle, threads pinned",
        "selected_fusion": {k: selected[k] for k in ("label", "identity", "lists_sha256")},
        "top_n": TOP_N,
        "rerankers": results,
        "fallback": {"p50_ms": 0.0, "note": "the fusion order cut to top_k; no model"},
        "host": {"cpu_count": os.cpu_count(), "platform": sys.platform},
    }
    (args.dir / "resource_probe.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
