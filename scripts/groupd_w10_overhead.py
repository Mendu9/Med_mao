"""Group-D Join / W10 in the serial measurement window: what RE-1 emission and the W7-R10 re-check cost.

DECLARED BEFORE MEASUREMENT (the commit adding this file):

* retrieval with emission: ``pipeline.retrieve`` (semantic cache off) on the in-process replica of
  mao-retrieval@1.0.0 (scripts.w9_common; no cluster read), per question with and without the RE-1 retrieval observer
  installed AND a recorder bound, interleaved (order alternating) after a warm-up pass; p50/p95 of each and of the
  paired difference; the ranked lists must be identical in both conditions (bit-identity re-checked at scale).
* request-thread emission: ``emit_trace_run`` (run construction + validation + queue submit) for a request-shaped
  trace with the recorded retrieval events, timed on the calling thread; the background write is not on the
  request path and is timed separately.
* W7-R10 re-check: one read-only ``get_aliases`` against the served cluster (what a forced re-check costs), N times;
  amortised over the 300 s default TTL it is reported per query at 1 query/s as an upper bound.
* W10-R2 (explorer cost vs run-directory size): ``explorer.load_run_set`` + ``latency_percentiles`` over 100, 1,000
  and 5,000 request runs in a temporary directory.
* no bound was declared for these numbers (W10 contract: report from the window); nothing here decides a promotion.

``python -m scripts.groupd_w10_overhead run``  -> reports/groupd/w10_overhead.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO_ROOT / ".env")

OUT = _REPO_ROOT / "reports" / "groupd"
RECHECK_N = 30
SIZES = (100, 1000, 5000)


def _pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, int(round(p / 100 * len(ordered) + 0.5)) - 1))]


def _stats(ms: list[float]) -> dict[str, Any]:
    return {"n": len(ms), "p50_ms": round(statistics.median(ms), 4), "p95_ms": round(_pct(ms, 95), 4),
            "mean_ms": round(statistics.fmean(ms), 4)}


def _questions() -> list[str]:
    from scripts.w9_common import w7s1_set, w9_set

    return [q["question"] for data in (w9_set(), w7s1_set()) for q in data["questions"]]


def retrieval_overhead() -> dict[str, Any]:
    from mao.observability import retrieval_observer
    from mao.observability.recorder import RunRecorder, bind
    from scripts.w9_common import served_retrieve

    retrieve = served_retrieve()  # in-process replica, semantic cache off
    questions = _questions()
    for q in questions[:10]:
        retrieve(q)

    def plain(q: str) -> tuple[float, list[Any]]:
        t0 = time.perf_counter()
        out = retrieve(q)
        return (time.perf_counter() - t0) * 1000, [(c.text, c.score) for c in out]

    def observed(q: str) -> tuple[float, list[Any], int]:
        uninstall = retrieval_observer.install()
        try:
            recorder = RunRecorder(kind="request")
            with bind(recorder):
                t0 = time.perf_counter()
                out = retrieve(q)
                ms = (time.perf_counter() - t0) * 1000
            return ms, [(c.text, c.score) for c in out], len(recorder.events)
        finally:
            uninstall()

    off, on, diff, events, mismatches = [], [], [], [], 0
    for i, q in enumerate(questions):
        if i % 2 == 0:
            a_ms, a = plain(q)
            b_ms, b, n = observed(q)
        else:
            b_ms, b, n = observed(q)
            a_ms, a = plain(q)
        off.append(a_ms)
        on.append(b_ms)
        diff.append(b_ms - a_ms)
        events.append(n)
        mismatches += a != b
    return {"questions": len(questions), "without_emission": _stats(off), "with_observer_and_recorder": _stats(on),
            "paired_difference": _stats(diff), "events_per_request": {"min": min(events), "max": max(events)},
            "ranked_lists_identical": mismatches == 0, "mismatches": mismatches}


def emission_cost() -> dict[str, Any]:
    from mao.observability.recorder import RunRecorder, bind, record_event
    from mao.observability.sink import RunSink, emit_trace_run
    from mao.schemas.trace import RetrievalTrace, TraceSchema

    def trace(i: int) -> TraceSchema:
        return TraceSchema(trace_id=f"{i:032x}", workflow="graphrag", risk_level="low", provider="groq", model_id="m",
                           model_role="GENERAL_SYNTHESIS", prompt_ref="", policy_version="p", latency_ms=1000.0,
                           retrieval=RetrievalTrace(index_version="v", k=5, hits=5), tool_calls=[], safety_flags=[])

    def recorder() -> RunRecorder:
        rec = RunRecorder(kind="request")
        with bind(rec):
            results = [{"doc_id": f"PMC{1000 + r}", "rank": r + 1, "raw_score": 1.0 / (r + 1),
                        "score_scale": "dbsf"} for r in range(100)]
            record_event("retrieval.started", {"retriever_id": "fusion.dbsf", "k": 100}, stage_id="retrieve.fusion")
            record_event("retrieval.completed", {"retriever_id": "fusion.dbsf", "n_results": 100, "latency_ms": 700.0,
                                                 "results": results}, stage_id="retrieve.fusion")
        return rec

    with tempfile.TemporaryDirectory() as tmp:
        written: list[float] = []

        def writer(directory: Path, run: Any) -> None:
            from mao.observability.writer import write_run

            t0 = time.perf_counter()
            write_run(directory, run)
            written.append((time.perf_counter() - t0) * 1000)

        sink = RunSink(Path(tmp), writer=writer)
        for i in range(20):
            emit_trace_run(trace(i), recorder=recorder(), identities={}, sink=sink)
        sink.flush()
        ms = []
        for i in range(20, 520):
            rec = recorder()
            t0 = time.perf_counter()
            emit_trace_run(trace(i), recorder=rec, identities={}, sink=sink)
            ms.append((time.perf_counter() - t0) * 1000)
            if i % 50 == 0:
                sink.flush()
        sink.flush()
        return {"request_thread_emit_trace_run": _stats(ms), "background_write_per_run": _stats(written),
                "sink_stats": {k: getattr(sink.stats, k) for k in ("written", "dropped_full", "failed_write",
                                                                    "failed_build", "disabled")}}


def recheck_cost() -> dict[str, Any]:
    from mao.rag.retrieval import pipeline
    from mao.rag.retrieval.hybrid import _read_client, check_serving, serving_recheck_ttl

    package = pipeline.promoted_package()
    client = _read_client()
    check_serving(client, package, force=True)
    ms = []
    for _ in range(RECHECK_N):
        t0 = time.perf_counter()
        check_serving(client, package, force=True)  # read-only: one get_aliases call
        ms.append((time.perf_counter() - t0) * 1000)
    stats = _stats(ms)
    ttl = serving_recheck_ttl()
    return {"forced_recheck": stats, "ttl_s": ttl,
            "amortised_per_query_at_1_qps_ms": round(stats["p50_ms"] / ttl, 6),
            "note": "read-only alias listing on the served cluster; no collection, alias or payload changed"}


def explorer_cost() -> dict[str, Any]:
    from mao.observability import explorer
    from mao.observability.adapters import trace_to_run
    from mao.observability.writer import utc_now, write_run
    from mao.schemas.trace import RetrievalTrace, TraceSchema

    out = {}
    from mao.observability.environment import observed_environment

    code = {"git_sha": "0" * 40, "dirty": False}
    env = observed_environment()
    for size in SIZES:
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(size):
                now = utc_now()
                trace = TraceSchema(trace_id=f"{i:032x}", workflow="graphrag", risk_level="low", provider="groq",
                                    model_id="m", model_role="GENERAL_SYNTHESIS", prompt_ref="", policy_version="p",
                                    latency_ms=1000.0, retrieval=RetrievalTrace(index_version="v", k=5, hits=5),
                                    tool_calls=[], safety_flags=[])
                write_run(Path(tmp), trace_to_run(trace, started_at=now, finished_at=now, code=code, environment=env))
            t0 = time.perf_counter()
            runs, refused = explorer.load_run_set(Path(tmp))
            explorer.latency_percentiles(runs)
            out[str(size)] = {"list_and_stats_ms": round((time.perf_counter() - t0) * 1000, 2),
                              "loaded": len(runs), "refused": len(refused)}
    return out


def run() -> dict[str, Any]:
    import torch

    result = {"schema": "mao.groupd.w10_overhead/1.0.0",
              "window": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
                         "torch_num_threads": torch.get_num_threads(),
                         "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
              # the cluster re-check first: the in-process replica below rebinds this process's hybrid read path
              "w7_r10_recheck": recheck_cost(), "request_thread_emission": emission_cost(),
              "explorer_vs_run_dir_size": explorer_cost(), "retrieval_emission": retrieval_overhead()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "w10_overhead.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                           newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "schema"}, indent=1)[:3000])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("run",))
    parser.parse_args(argv)
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
