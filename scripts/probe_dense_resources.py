"""P2-5: the S1 resource probe — encode throughput, query latency and memory per registered encoder.

S1: run ALONE on an otherwise idle machine. Threads are pinned before torch
loads and read back from the library; each encoder is measured in its own fresh
subprocess, one at a time (S3), so peak RSS is that encoder's and not the sum.

Per encoder, on a fixed sample (the first N section-aware chunks of Corpus V1,
and the first M benchmark queries):

* load seconds (weights verified against their pinned sha256 first);
* document-encode throughput (texts/s and tokens/s) at the benchmark batch size,
  after one warm-up batch;
* single-query encode latency p50/p95 over M queries, one at a time;
* peak RSS of the process.

Usage::

    python -m scripts.probe_dense_resources --threads 12 --out reports/w5/dense/resource_probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess  # noqa: S404 - re-invokes this script with a fixed argv
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

N_DOCS = 256
N_QUERIES = 100
BATCH_SIZE = 32


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))]


def probe_one(spec_id: str, threads: int, hf_cache: Path) -> dict[str, Any]:
    """Measure one encoder in THIS process. Called in a fresh subprocess by :func:`main`."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    import psutil
    import torch

    torch.set_num_threads(threads)
    from mao.corpus.source import load_corpus_documents
    from mao.eval.benchmark_contract import load_benchmark
    from mao.rag.chunking import DEFAULT_CHUNKERS
    from mao.rag.embedding_registry import resolver_at
    from scripts.dense_encoders import load_encoder

    def refuse(**kwargs: object) -> None:
        raise RuntimeError(f"attempted to download the corpus ({kwargs})")

    documents = load_corpus_documents(fetch=refuse)
    texts = {d.pmcid: d.text for d in documents}
    section_aware = next(c for c in DEFAULT_CHUNKERS if c.chunker_id.name == "section-aware")
    sample: list[str] = []
    for document in documents:
        for chunk in section_aware.chunk(document):
            sample.append(chunk.text_from(texts[chunk.doc_id]))
            if len(sample) == N_DOCS + BATCH_SIZE:
                break
        if len(sample) == N_DOCS + BATCH_SIZE:
            break
    warmup, measured = sample[:BATCH_SIZE], sample[BATCH_SIZE:]
    queries = [q.query for q in load_benchmark(_REPO_ROOT / "mao" / "data" / "benchmark_v1.json").queries][:N_QUERIES]
    process = psutil.Process()

    started = time.perf_counter()
    encoder = load_encoder(spec_id, resolve=resolver_at(hf_cache))
    load_seconds = time.perf_counter() - started
    encoder.encode_documents(warmup, batch_size=BATCH_SIZE)
    tokens = sum(min(n, encoder.spec.max_seq_length) for n in encoder.count_document_tokens(measured))
    started = time.perf_counter()
    encoder.encode_documents(measured, batch_size=BATCH_SIZE)
    encode_seconds = time.perf_counter() - started
    encoder.encode_queries(queries[:5])
    latencies = []
    for query in queries:
        started = time.perf_counter()
        encoder.encode_queries([query])
        latencies.append((time.perf_counter() - started) * 1000.0)
    memory = process.memory_info()
    peak = getattr(memory, "peak_wset", None) or getattr(memory, "rss", 0)
    return {
        "spec_id": spec_id,
        "torch_num_threads_read_back": torch.get_num_threads(),
        "load_seconds": round(load_seconds, 2),
        "documents": len(measured),
        "document_tokens_encoded": tokens,
        "documents_per_second": round(len(measured) / encode_seconds, 3),
        "tokens_per_second": round(tokens / encode_seconds, 1),
        "projected_hours_for_18581_section_aware_chunks": round(18581 / (len(measured) / encode_seconds) / 3600, 2),
        "query_latency_ms": {"n": len(latencies), "p50": round(_percentile(latencies, 0.5), 2),
                             "p95": round(_percentile(latencies, 0.95), 2), "max": round(max(latencies), 2)},
        "peak_rss_mib": round(peak / 2**20, 1),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--hf-cache", type=Path, default=Path.home() / ".cache" / "huggingface" / "hub")
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "reports" / "w5" / "dense" / "resource_probe.json")
    parser.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.one:
        print(json.dumps(probe_one(args.one, args.threads, args.hf_cache)))
        return 0
    import platform

    import psutil

    from mao.rag.embedding_registry import REGISTRY

    rows = []
    for spec_id in REGISTRY:
        out = subprocess.run(  # noqa: S603 - this script, fixed argv
            [sys.executable, "-m", "scripts.probe_dense_resources", "--threads", str(args.threads),
             "--hf-cache", str(args.hf_cache), "--one", spec_id],
            cwd=str(_REPO_ROOT), capture_output=True, text=True, check=True,
            env={**os.environ, "OMP_NUM_THREADS": str(args.threads), "HF_HUB_OFFLINE": "1"},
        )
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
    report = {
        "schema": "mao.reports.w5.dense_resource_probe/1.0.0",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "s1": "run alone, serially, one encoder per fresh subprocess; threads pinned before torch import and read back",
        "host": {"cpu_logical": psutil.cpu_count(), "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
                 "platform": platform.platform(), "device": "cpu"},
        "threads": args.threads,
        "sample": {"documents": f"first {N_DOCS} section-aware chunks of Corpus V1 after a {BATCH_SIZE}-chunk warm-up",
                   "queries": f"first {N_QUERIES} benchmark_v1 queries, encoded one at a time", "batch_size": BATCH_SIZE},
        "encoders": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    for row in rows:
        print(json.dumps(row))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
