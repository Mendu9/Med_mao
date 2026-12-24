"""P2-9 (Wave 6, C2): rerankers against the FROZEN fusion candidate.

Input
-----
``manifests/candidates/fusion.candidate.json`` - frozen by C1 before any reranker
ran. The harness re-derives its digest (``load_frozen``), rebuilds the two legs
with the same code C1 used (``scripts.fusion_legs``), fuses them with the frozen
config and refuses to run unless the candidate lists hash to the value frozen
with it. Fusion is read, never tuned, here (S4).

What is scored (W6 resolution R9, amended A1)
---------------------------------------------
* every registered reranker scores the frozen top-50 of the 60 queries of
  ``sorted-id-prefix/44+16@1``; top_n 10/20/30/50 are prefixes of that one pass;
* ``--full`` specs also score the frozen top-20 of every query (the full set).

Scores are checkpointed per (reranker, query, candidate) in
``reports/w6/rerank/scores/<spec>.jsonl``; a rerun scores only what is missing.
Scoring records no latency (S2 - two scoring processes may run at once);
latency, memory and throughput come only from ``scripts/probe_rerank_resources.py``
run alone (S1).

Stages are reported separately (the wave plan: "report Recall@k at the FUSION
stage separately from the RERANK stage"). At a given top_n the no-reranker
baseline is the fusion order cut to the same top_n - the deterministic fallback -
so a reranker is judged on reordering one candidate set, never on recall it
cannot create.

Usage::

    python -m scripts.run_rerank_benchmark score --spec bge-reranker-v2-m3 --threads 6
    python -m scripts.run_rerank_benchmark score --spec medcpt-cross-encoder --full --threads 6
    python -m scripts.run_rerank_benchmark report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from mao.eval.benchmark_contract import SPLIT_HELD_OUT, SPLIT_TUNING, BenchmarkSet, load_benchmark  # noqa: E402
from mao.eval.benchmark_metrics import (  # noqa: E402
    PRIMARY_METRICS,
    SECONDARY_METRICS,
    STAGE_FUSION,
    STAGE_RERANK,
    BenchmarkReport,
    evaluate_benchmark,
)
from mao.eval.comparison import PROTOCOL_VERSION, compare, ranking_from_results  # noqa: E402
from mao.eval.run_record import QuerySubset  # noqa: E402
from mao.rag.contracts import CROSS_ENCODER, RetrievalResult  # noqa: E402
from mao.rag.reranker_registry import DECLINED, REGISTRY, REGISTRY_VERSION, INCUMBENT_SPEC_ID, get_spec  # noqa: E402
from mao.rag.retrieval.fusion_config import NATIVE_METHODS, FusionConfig, fuse, load_frozen  # noqa: E402

REPORT_SCHEMA = "mao.reports.w6.rerank_benchmark/1.0.0"
N_TUNING, N_HELD_OUT = 44, 16
SUBSET_DEPTH = 50
FULL_DEPTH = 20
TOP_N_GRID: tuple[int, ...] = (10, 20, 30, 50)
INCUMBENT_TOP_N = 20  # .env RERANKER_TOP_N, the measured baseline's value
NDCG = "ndcg_at_10"
SELECTION_BAND = 0.01
FALLBACK = "fallback"

DEFAULT_BENCHMARK = _REPO_ROOT / "mao" / "data" / "benchmark_v1.json"
DEFAULT_FROZEN = _REPO_ROOT / "manifests" / "candidates" / "fusion.candidate.json"
DEFAULT_DIR = _REPO_ROOT / "reports" / "w6" / "rerank"


class FrozenInputError(RuntimeError):
    """The candidate lists are not the ones frozen by C1."""


# --------------------------------------------------------------------------- inputs


def frozen_candidates(frozen_path: Path, benchmark: BenchmarkSet) -> tuple[FusionConfig, dict[str, Any], dict[str, tuple[RetrievalResult, ...]], Any]:
    """The frozen config and its candidate lists, rebuilt and checked against the frozen digest."""
    from scripts import fusion_legs

    config, payload = load_frozen(frozen_path)
    identity = fusion_legs.load_common_identity()
    query_ids = [q.query_id for q in benchmark.queries]
    expanded = fusion_legs.expand_queries([q.query for q in benchmark.queries])
    if fusion_legs.expansion_record([q.query for q in benchmark.queries], expanded)["expanded_sha256"] != \
            payload["query_expansion"]["expanded_sha256"]:
        raise FrozenInputError("the query expansion differs from the one the candidate was frozen with")
    vectors = fusion_legs.encode_queries(expanded)
    if config.method in NATIVE_METHODS:
        # The same local-mode index and query code C1 measured and froze.
        from scripts.run_fusion_benchmark import NativeHybrid

        native = NativeHybrid(identity)
        lists = {q: native.search(config.method, expanded[i], vectors[i], config.depth) for i, q in enumerate(query_ids)}
    else:
        dense = fusion_legs.dense_lists(identity, query_ids, vectors)
        sparse = fusion_legs.sparse_lists(identity, query_ids, expanded)
        lists = {q: fuse(config, dense[q], sparse[q]) for q in query_ids}
    digest = fusion_legs.lists_digest(lists)
    if digest != payload["candidate_lists_sha256"]:
        raise FrozenInputError(
            f"rebuilt candidate lists hash to {digest}, the frozen candidate records "
            f"{payload['candidate_lists_sha256']}; refusing to rerank anything but the frozen lists"
        )
    return config, payload, lists, identity


def plan(subset: BenchmarkSet, benchmark: BenchmarkSet, *, full: bool) -> dict[str, int]:
    """query_id -> how deep into its frozen list this reranker scores."""
    depth = {q.query_id: FULL_DEPTH for q in benchmark.queries} if full else {}
    for q in subset.queries:
        depth[q.query_id] = SUBSET_DEPTH
    return depth


# --------------------------------------------------------------------------- scoring (checkpointed)


def _key(query_id: str, result: RetrievalResult) -> tuple[str, str, str]:
    return (query_id, result.chunk_id, result.doc_id)


def read_scores(path: Path) -> dict[tuple[str, str, str], float]:
    scores: dict[tuple[str, str, str], float] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                scores[(row["query_id"], row["chunk_id"], row["doc_id"])] = float(row["score"])
    return scores


def score_spec(spec_id: str, lists: Mapping[str, Sequence[RetrievalResult]], depth: Mapping[str, int],
               queries: Mapping[str, str], texts: Mapping[tuple[str, str], str], out: Path,
               *, batch_size: int) -> int:
    """Score every planned (query, candidate) not yet in the checkpoint. Returns the number scored now."""
    from scripts.rerank_encoders import load_reranker

    done = read_scores(out)
    todo = {q: [r for r in lists[q][: depth[q]] if _key(q, r) not in done] for q in depth}
    todo = {q: rs for q, rs in todo.items() if rs}
    if not todo:
        return 0
    reranker = load_reranker(spec_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    scored = 0
    with out.open("a", encoding="utf-8", newline="\n") as handle:
        for n, (query_id, results) in enumerate(sorted(todo.items()), start=1):
            values = reranker.score(queries[query_id], [texts[(r.chunk_id, r.doc_id)] for r in results],
                                    batch_size=batch_size)
            for result, value in zip(results, values, strict=True):
                handle.write(json.dumps({"query_id": query_id, "chunk_id": result.chunk_id, "doc_id": result.doc_id,
                                         "fusion_rank": result.rank, "score": value}) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            scored += len(results)
            print(f"  [{spec_id}] {n}/{len(todo)} queries, {scored} pairs", flush=True)
    return scored


# --------------------------------------------------------------------------- evaluation


def reranked(query_id: str, candidates: Sequence[RetrievalResult], scores: Mapping[tuple[str, str, str], float],
             spec_id: str, top_n: int) -> tuple[RetrievalResult, ...]:
    """The top_n candidates reordered by reranker score; ties keep the fusion order."""
    pool = list(candidates[:top_n])
    missing = [r for r in pool if _key(query_id, r) not in scores]
    if missing:
        raise KeyError(f"{spec_id}: {len(missing)} candidate(s) of {query_id} were never scored")
    order = sorted(pool, key=lambda r: (-scores[_key(query_id, r)], r.rank))
    return tuple(
        RetrievalResult(chunk_id=r.chunk_id, doc_id=r.doc_id, score=min(1.0, max(0.0, scores[_key(query_id, r)])),
                        score_scale=CROSS_ENCODER, retriever_id=f"rerank.{spec_id}", rank=i)
        for i, r in enumerate(order, start=1)
    )


def fallback(candidates: Sequence[RetrievalResult], top_n: int) -> tuple[RetrievalResult, ...]:
    """The deterministic no-reranker fallback: the frozen fusion order, cut to top_n."""
    return tuple(candidates[:top_n])


def _report(bench: BenchmarkSet, lists: Mapping[str, Sequence[RetrievalResult]], stage: str) -> BenchmarkReport:
    rankings = {q.query_id: ranking_from_results(lists[q.query_id], require_c2=True) for q in bench.queries}
    return evaluate_benchmark(bench, rankings, stage=stage)


def _means(report: BenchmarkReport) -> dict[str, dict[str, float]]:
    return {split: {m: round(report.split(split).mean_of(m), 6) for m in PRIMARY_METRICS + SECONDARY_METRICS}
            for split in (SPLIT_TUNING, SPLIT_HELD_OUT)}


def select(tuning_ndcg: Mapping[str, float], latency_p50_ms: Mapping[str, float]) -> dict[str, Any]:
    """R12 (C2): within SELECTION_BAND of the best tuning nDCG@10, the lowest serial p50 latency; ties -> smaller top_n."""
    best = max(tuning_ndcg.values())
    eligible = sorted(label for label, v in tuning_ndcg.items() if v >= best - SELECTION_BAND)

    def top_n(label: str) -> int:
        return int(label.rsplit("@", 1)[1])

    chosen = sorted(eligible, key=lambda label: (latency_p50_ms[label], top_n(label), label))[0]
    return {
        "rule": f"among the no-reranker fallback and every (reranker, top_n), keep tuning nDCG@10 >= best - "
                f"{SELECTION_BAND}; choose the lowest serial p50 rerank latency; ties -> smaller top_n",
        "split_read": SPLIT_TUNING,
        "best_tuning_ndcg_at_10": best,
        "eligible": eligible,
        "latency_p50_ms": {label: latency_p50_ms[label] for label in eligible},
        "selected": chosen,
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    from scripts.run_baseline_benchmark import git_sha

    benchmark = load_benchmark(args.benchmark)
    subset_obj = QuerySubset.stratified_id_prefix(benchmark, n_tuning=N_TUNING, n_held_out=N_HELD_OUT)
    full_obj = QuerySubset.whole_set(benchmark)
    subset, full = subset_obj.restrict(benchmark), full_obj.restrict(benchmark)
    config, payload, lists, _ = frozen_candidates(args.frozen, benchmark)
    probe = json.loads((args.dir / "resource_probe.json").read_text(encoding="utf-8"))
    scores = {spec: read_scores(args.dir / "scores" / f"{spec}.jsonl") for spec in REGISTRY}

    arms: dict[str, dict[str, Any]] = {}
    reports: dict[tuple[str, str], BenchmarkReport] = {}
    fusion_report = _report(subset, {q: lists[q][:SUBSET_DEPTH] for q in lists}, STAGE_FUSION)
    for top_n in TOP_N_GRID:
        label = f"{FALLBACK}@{top_n}"
        reports[(label, subset_obj.subset_id)] = _report(subset, {q: fallback(lists[q], top_n) for q in lists}, STAGE_RERANK)
        for spec in REGISTRY:
            label = f"{spec}@{top_n}"
            reports[(label, subset_obj.subset_id)] = _report(
                subset, {q.query_id: reranked(q.query_id, lists[q.query_id], scores[spec], spec, top_n)
                         for q in subset.queries}, STAGE_RERANK)
    full_specs = [s for s in REGISTRY if all(_key(q.query_id, r) in scores[s]
                                             for q in full.queries for r in lists[q.query_id][:FULL_DEPTH])]
    reports[(f"{FALLBACK}@{FULL_DEPTH}", full_obj.subset_id)] = _report(
        full, {q: fallback(lists[q], FULL_DEPTH) for q in lists}, STAGE_RERANK)
    for spec in full_specs:
        reports[(f"{spec}@{FULL_DEPTH}", full_obj.subset_id)] = _report(
            full, {q.query_id: reranked(q.query_id, lists[q.query_id], scores[spec], spec, FULL_DEPTH)
                   for q in full.queries}, STAGE_RERANK)
    for (label, subset_id), report in reports.items():
        arms.setdefault(label, {})[subset_id] = _means(report)

    latency = {f"{FALLBACK}@{n}": 0.0 for n in TOP_N_GRID}
    for spec in REGISTRY:
        for n in TOP_N_GRID:
            latency[f"{spec}@{n}"] = float(probe["specs"][spec]["latency_by_top_n"][str(n)]["p50_ms"])
    tuning = {label: reports[(label, subset_obj.subset_id)].split(SPLIT_TUNING).mean_of(NDCG)
              for label, sid in reports if sid == subset_obj.subset_id}
    selection = select(tuning, latency)

    comparisons: list[dict[str, Any]] = []

    def add(purpose: str, base: str, cand: str, subset_id: str) -> None:
        if (base, subset_id) in reports and (cand, subset_id) in reports and base != cand:
            result = compare(reports[(base, subset_id)], reports[(cand, subset_id)], subset_id=subset_id,
                             baseline_label=base, candidate_label=cand)
            comparisons.append({"purpose": purpose, **result.as_dict()})

    sid, fid = subset_obj.subset_id, full_obj.subset_id
    incumbent_config = f"{INCUMBENT_SPEC_ID}@{INCUMBENT_TOP_N}"
    add("decision: selected vs the incumbent reranker configuration", incumbent_config, selection["selected"], sid)
    add("decision: selected vs the no-reranker fallback at the incumbent depth", f"{FALLBACK}@{INCUMBENT_TOP_N}",
        selection["selected"], sid)
    for n in TOP_N_GRID:
        for spec in REGISTRY:
            add(f"reordering effect: {spec} vs fallback at top_n {n}", f"{FALLBACK}@{n}", f"{spec}@{n}", sid)
            if spec != INCUMBENT_SPEC_ID:
                add(f"challenger vs incumbent at top_n {n}", f"{INCUMBENT_SPEC_ID}@{n}", f"{spec}@{n}", sid)
    for spec in full_specs:
        add(f"full set: {spec} vs fallback at top_n {FULL_DEPTH}", f"{FALLBACK}@{FULL_DEPTH}", f"{spec}@{FULL_DEPTH}", fid)

    return {
        "schema": REPORT_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "git_sha": git_sha(),
        "task": "MAO-P2-W6C C2 (P2-9 reranking) - CANDIDATES, no production default changed",
        "protocol": PROTOCOL_VERSION,
        "benchmark_id": benchmark.benchmark_id,
        "benchmark_fingerprint": benchmark.fingerprint(),
        "known_bias": benchmark.known_bias,
        "bias_exposed": True,
        "frozen_fusion": {"path": args.frozen.relative_to(_REPO_ROOT).as_posix(), "config": config.as_dict(),
                          "config_digest": config.digest(), "candidate_lists_sha256": payload["candidate_lists_sha256"],
                          "verified": "rebuilt with scripts.fusion_legs + fuse(); digest equal"},
        "registry": {"version": REGISTRY_VERSION, "specs": [get_spec(s).as_dict() for s in REGISTRY],
                     "declined": list(DECLINED)},
        "bound": {"subset": f"{subset_obj.subset_id}, top-{SUBSET_DEPTH} per query, every reranker",
                  "full": f"full set, top-{FULL_DEPTH} per query, for {full_specs}",
                  "not_run": "the incumbent on the full set (~11 h on this CPU); W6 resolution A1"},
        "stages": {
            "fusion": {"subset_id": sid, "depth": SUBSET_DEPTH, "splits": _means(fusion_report),
                       "note": "the frozen candidate's own ranking: what the reranker is handed"},
            "rerank": "each arm below; at top_n the fallback is the fusion order cut to top_n, so rerank-stage "
                      "Recall@50 can never exceed fusion-stage recall within top_n (a reranker creates no recall)",
        },
        "arms": arms,
        "latency_source": "reports/w6/rerank/resource_probe.json (S1, serial)",
        "selection": selection,
        "comparisons": comparisons,
        "scores_sha256": {s: hashlib.sha256((args.dir / "scores" / f"{s}.jsonl").read_bytes()).hexdigest()
                          for s in REGISTRY if (args.dir / "scores" / f"{s}.jsonl").exists()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("score", "report"))
    parser.add_argument("--spec", default=None)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args(argv)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import torch

    torch.set_num_threads(args.threads)
    if args.mode == "report":
        report = build_report(args)
        (args.dir / "rerank_benchmark.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                        encoding="utf-8", newline="\n")
        print(json.dumps(report["selection"], indent=1))
        for c in report["comparisons"]:
            print(f"{c['purpose']:<70s} {c['subset_id']:<28s} {c['verdict']}")
        return 0
    if args.spec is None:
        parser.error("score needs --spec")
    from scripts import fusion_legs

    benchmark = load_benchmark(args.benchmark)
    subset = QuerySubset.stratified_id_prefix(benchmark, n_tuning=N_TUNING, n_held_out=N_HELD_OUT).restrict(benchmark)
    _, _, lists, identity = frozen_candidates(args.frozen, benchmark)
    queries = {q.query_id: q.query for q in benchmark.queries}  # the reranker reads the user's query, as production does
    n = score_spec(args.spec, lists, plan(subset, benchmark, full=args.full), queries, fusion_legs.text_for(identity),
                   args.dir / "scores" / f"{args.spec}.jsonl", batch_size=args.batch_size)
    print(f"{args.spec}: scored {n} new pairs")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
