"""GraphRAG fusion-stage ablation (P2-11, Wave-4 A3): measure what each leg buys.

Each ARM is a context manager that patches ``mao.rag.retrieval.pipeline``
module attributes and restores the identical objects on exit. Nothing in the
production path is edited; the arms exist only inside this process, only while
the arm runs:

``incumbent``     no patch — the shipped pipeline.
``no_graph``      ``pipeline.load_graph`` -> an empty MultiDiGraph: no traversal
                  (step 6) and therefore no entity search (step 7). Query
                  expansion is untouched: ``retrieval.graph._expand_query`` reads
                  its own ``load_graph`` binding, not the pipeline's.
``graph_1hop``    ``pipeline.expand_via_graph`` forced to ``hops=1``; ``max_nodes``
                  unchanged (the pipeline passes 30).
``no_expansion``  ``pipeline._expand_query`` -> identity (no fast-path synonyms,
                  no ontology synonym-map terms).
``dense_only``    ``pipeline._bm25_search`` -> ``[]``: no sparse leg, so RRF is
                  skipped and the both-legs boost never fires.

Every query runs the REAL ``retrieve()`` with an observer that captures the
FUSION list (the candidates the reranker would be given) and then raises a
private sentinel. That stops the query before step 9: the 2.2GB reranker is
never loaded and no cache entry is ever written (the cache write follows the
rerank). Only that sentinel is caught; any other exception fails the run. A
query that returns without reaching the fusion observation (a cache hit) fails
the run too, because a cached answer recorded as a measurement is silent garbage.

Rule S1 applies (latency is recorded): run SERIALLY, alone, threads pinned before
torch is imported and read back. The fusion latency is CUMULATIVE FROM QUERY
START (R-53), and because the reranker never loads in this harness it is not
comparable with the baseline record's process state; compare arms with each
other, not with reports/baseline.json latencies.

R-52: only the primary checkout addresses the populated vector collection; a
linked worktree resolves a suffixed (empty) collection. The CLI refuses to run
outside the primary checkout unless ``--allow-non-primary`` is given.

Usage (from the primary checkout, nothing else running)::

    python -m scripts.run_fusion_ablation                       # 44+16, all five arms
    python -m scripts.run_fusion_ablation --full --arms incumbent,no_graph
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from mao.eval.benchmark_contract import load_benchmark  # noqa: E402
from scripts.run_baseline_benchmark import _doc_id_of, git_sha, pin_threads  # noqa: E402

ABLATION_SCHEMA = "mao.eval.fusion_ablation/1.0.0"
DISABLE_RERANKER_ENV = "MAO_DISABLE_RERANKER"
RUN_ID_ENV = "MAO_RUN_ID"
RUN_ID_PREFIX = "w4a3"
WARMUP_QUERY = "warm up the retrieval stack before the fusion ablation is measured"
DEFAULT_BASELINE_CHECKPOINT = _REPO_ROOT / "reports" / "baseline.checkpoint.jsonl"
DEFAULT_BASELINE_RECORD = _REPO_ROOT / "reports" / "baseline.json"
DEFAULT_OUT_DIR = _REPO_ROOT / "reports" / "w4" / "graph" / "ablation"


class AblationRefused(ValueError):
    """The request cannot be measured honestly; nothing was run."""


class HarnessError(RuntimeError):
    """The harness observed something other than a clean fusion capture."""


class _FusionCaptured(Exception):  # noqa: N818 - a control-flow sentinel, not an error
    """Private: raised by the observer to stop a query right after fusion."""

    def __init__(self, chunks: list[Any], elapsed_seconds: float) -> None:
        super().__init__("fusion captured")
        self.chunks = chunks
        self.elapsed_seconds = elapsed_seconds


# --------------------------------------------------------------------------- arms


def _empty_graph(original: Callable[..., Any]) -> Callable[..., Any]:
    def load_empty_graph(*args: Any, **kwargs: Any) -> Any:
        import networkx as nx

        return nx.MultiDiGraph()

    return load_empty_graph


def _one_hop(original: Callable[..., Any]) -> Callable[..., Any]:
    def expand_one_hop(G: Any, seed_entities: list[str], hops: int = 2, max_nodes: int = 50,
                       max_depth: int | None = None) -> list[str]:
        return original(G, seed_entities, hops=1, max_nodes=max_nodes, max_depth=None)

    return expand_one_hop


def _identity_expansion(original: Callable[..., Any]) -> Callable[..., Any]:
    def no_expansion(query: str) -> str:
        return query

    return no_expansion


def _no_sparse(original: Callable[..., Any]) -> Callable[..., Any]:
    def no_bm25(query: str, n: int = 0, **kwargs: Any) -> list[Any]:
        return []

    return no_bm25


_REPLACEMENTS: Mapping[str, Callable[[Callable[..., Any]], Callable[..., Any]]] = {
    "empty_multidigraph": _empty_graph,
    "force_hops_1": _one_hop,
    "identity": _identity_expansion,
    "empty_list": _no_sparse,
}


@dataclass(frozen=True)
class ArmSpec:
    name: str
    description: str
    patches: tuple[tuple[str, str], ...]  # (pipeline attribute, replacement id)


ARMS: Mapping[str, ArmSpec] = {
    "incumbent": ArmSpec("incumbent", "the shipped pipeline, unpatched", ()),
    "no_graph": ArmSpec(
        "no_graph",
        "pipeline.load_graph returns an empty MultiDiGraph: no graph traversal (step 6) and no entity "
        "search (step 7); query expansion untouched",
        (("load_graph", "empty_multidigraph"),),
    ),
    "graph_1hop": ArmSpec(
        "graph_1hop",
        "pipeline.expand_via_graph forced to hops=1 (incumbent 2); max_nodes unchanged",
        (("expand_via_graph", "force_hops_1"),),
    ),
    "no_expansion": ArmSpec(
        "no_expansion",
        "pipeline._expand_query is the identity: no fast-path synonym and no ontology synonym-map terms",
        (("_expand_query", "identity"),),
    ),
    "dense_only": ArmSpec(
        "dense_only",
        "pipeline._bm25_search returns []: dense leg only, RRF skipped, both-legs boost never fires",
        (("_bm25_search", "empty_list"),),
    ),
}
ARM_ORDER: tuple[str, ...] = ("incumbent", "no_graph", "graph_1hop", "no_expansion", "dense_only")

#: (baseline, candidate) comparisons, taken when both arms ran.
COMPARISON_PAIRS: tuple[tuple[str, str], ...] = (
    ("incumbent", "no_graph"),
    ("incumbent", "graph_1hop"),
    ("incumbent", "no_expansion"),
    ("incumbent", "dense_only"),
    ("no_graph", "graph_1hop"),
    ("no_graph", "incumbent"),
)


def arm_specs(arms: Sequence[str]) -> list[dict[str, Any]]:
    """The arm definitions, including the source of each replacement function."""
    specs = []
    for name in arms:
        spec = ARMS[name]
        specs.append({
            "name": spec.name,
            "description": spec.description,
            "patches": [
                {
                    "attribute": f"mao.rag.retrieval.pipeline.{attribute}",
                    "replacement": replacement,
                    "replacement_source_sha256": hashlib.sha256(
                        inspect.getsource(_REPLACEMENTS[replacement]).encode("utf-8")
                    ).hexdigest(),
                }
                for attribute, replacement in spec.patches
            ],
        })
    return specs


def fingerprint_specs(specs: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(list(specs), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def arm_fingerprint(arms: Sequence[str]) -> str:
    return fingerprint_specs(arm_specs(arms))


@contextlib.contextmanager
def apply_arm(name: str, module: ModuleType) -> Iterator[ArmSpec]:
    """Patch *module* for arm *name*; restore the identical objects on exit."""
    spec = ARMS[name]
    originals = {attribute: getattr(module, attribute) for attribute, _ in spec.patches}
    try:
        for attribute, replacement in spec.patches:
            setattr(module, attribute, _REPLACEMENTS[replacement](originals[attribute]))
        yield spec
    finally:
        for attribute, original in originals.items():
            setattr(module, attribute, original)
        leaked = [a for a, original in originals.items() if getattr(module, a) is not original]
        if leaked:  # pragma: no cover - setattr cannot fail to restore a plain module attribute
            raise HarnessError(f"arm {name} did not restore {leaked}")


# --------------------------------------------------------------------------- capture


@dataclass(frozen=True)
class FusionObservation:
    ranking: tuple[str, ...]
    n_chunks: int
    n_unplaceable: int
    elapsed_ms: float


def capture_fusion(module: ModuleType, query: str, *, domain: str, top_n: int) -> FusionObservation:
    """Run the real ``retrieve()`` up to the fusion observation, then stop it."""
    from mao.eval.benchmark_metrics import document_ranking_from_chunks

    def observer(stage: str, chunks: Sequence[Any], elapsed: float) -> None:
        if stage != "fusion":
            raise HarnessError(f"stage {stage!r} was observed; the query should have stopped at fusion")
        raise _FusionCaptured(list(chunks), elapsed)

    previous = module.set_stage_observer(observer)
    try:
        module.retrieve_incumbent(query, domain=domain, top_n=top_n)
    except _FusionCaptured as captured:
        chunks, elapsed = captured.chunks, captured.elapsed_seconds
    else:
        raise HarnessError(
            "retrieve() returned without reaching the fusion observation (a cache hit?); "
            "a cached answer is not a measurement"
        )
    finally:
        module.set_stage_observer(previous)
    doc_ids = [_doc_id_of(chunk) for chunk in chunks]
    return FusionObservation(
        ranking=document_ranking_from_chunks(d for d in doc_ids if d),
        n_chunks=len(chunks),
        n_unplaceable=sum(1 for d in doc_ids if not d),
        elapsed_ms=elapsed * 1000.0,
    )


@contextlib.contextmanager
def isolated_cache(module: ModuleType, label: str, token: str) -> Iterator[str]:
    """A per-arm Redis namespace (MAO_RUN_ID) and an empty in-process cache."""
    run_id = f"{RUN_ID_PREFIX}-{label}-{token}"[:32]
    previous = os.environ.get(RUN_ID_ENV)
    os.environ[RUN_ID_ENV] = run_id
    module._cache.clear()
    try:
        yield run_id
    finally:
        module._cache.clear()
        if previous is None:
            os.environ.pop(RUN_ID_ENV, None)
        else:
            os.environ[RUN_ID_ENV] = previous


# --------------------------------------------------------------------------- running


@dataclass
class ArmRun:
    rankings: dict[str, tuple[str, ...]]
    latencies_ms: list[float]
    cpu_seconds: list[float]
    placed: int = 0
    unplaceable: int = 0
    peak_rss_bytes: int = 1


def _rss() -> int:
    import psutil

    return int(psutil.Process().memory_info().rss)


def run_arm(arm: str, queries: Sequence[Any], *, module: ModuleType, top_n: int, checkpoint_path: Path,
            token: str, progress_every: int = 10) -> ArmRun:
    result = ArmRun(rankings={}, latencies_ms=[], cpu_seconds=[], peak_rss_bytes=_rss())
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with isolated_cache(module, arm, token), apply_arm(arm, module), \
            checkpoint_path.open("w", encoding="utf-8") as checkpoint:
        for index, query in enumerate(queries, start=1):
            cpu_before = time.process_time()
            obs = capture_fusion(module, query.query, domain=query.domain, top_n=top_n)
            result.cpu_seconds.append(time.process_time() - cpu_before)
            result.peak_rss_bytes = max(result.peak_rss_bytes, _rss())
            result.rankings[query.query_id] = obs.ranking
            result.latencies_ms.append(obs.elapsed_ms)
            result.placed += obs.n_chunks - obs.n_unplaceable
            result.unplaceable += obs.n_unplaceable
            checkpoint.write(json.dumps({
                "n": index, "arm": arm, "query_id": query.query_id, "split": query.split,
                "domain": query.domain, "fusion_ms": obs.elapsed_ms, "cpu_seconds": result.cpu_seconds[-1],
                "n_chunks": obs.n_chunks, "n_unplaceable": obs.n_unplaceable,
                "fusion_docs": list(obs.ranking),
            }) + "\n")
            checkpoint.flush()
            os.fsync(checkpoint.fileno())
            if progress_every and index % progress_every == 0:
                print(f"  [{arm}] {index}/{len(queries)} fusion_ms={obs.elapsed_ms:.0f}", flush=True)
    return result


def reproduction_check(rankings: Mapping[str, Sequence[str]], baseline_checkpoint: Path) -> dict[str, Any]:
    """The incumbent arm's fusion lists against the baseline checkpoint's, per query."""
    baseline: dict[str, list[str]] = {}
    for line in baseline_checkpoint.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            baseline[row["query_id"]] = list(row["fusion_docs"])
    common = sorted(set(rankings) & set(baseline))
    exact = 0
    jaccards: list[float] = []
    divergent: list[str] = []
    first: dict[str, Any] | None = None
    for query_id in common:
        run, base = list(rankings[query_id]), baseline[query_id]
        union = set(run) | set(base)
        jaccards.append(len(set(run) & set(base)) / len(union) if union else 1.0)
        if run == base:
            exact += 1
            continue
        divergent.append(query_id)
        if first is None:
            position = next((i for i, (a, b) in enumerate(zip(run, base, strict=False)) if a != b),
                            min(len(run), len(base)))
            first = {
                "query_id": query_id,
                "position": position,
                "run_doc": run[position] if position < len(run) else None,
                "baseline_doc": base[position] if position < len(base) else None,
            }
    only_run = sorted(set(rankings) - set(baseline))
    only_base = sorted(set(baseline) - set(rankings))
    return {
        "baseline_checkpoint": _display(baseline_checkpoint),
        "n_compared": len(common),
        "exact_list_matches": exact,
        "mean_jaccard": sum(jaccards) / len(jaccards) if jaccards else 0.0,
        "min_jaccard": min(jaccards) if jaccards else 0.0,
        "first_divergence": first,
        "divergent_query_ids": divergent,
        "only_in_run": only_run,
        "only_in_baseline": only_base,
        "reproduced": bool(common) and exact == len(common) and not only_run and not only_base,
    }


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def validate_request(arms: Sequence[str], env: Mapping[str, str]) -> tuple[str, ...]:
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise AblationRefused(f"unknown arm(s) {unknown}; declared arms are {list(ARM_ORDER)}")
    if len(set(arms)) != len(arms):
        raise AblationRefused(f"duplicate arm in {list(arms)}")
    if not arms:
        raise AblationRefused("no arms requested")
    if DISABLE_RERANKER_ENV in env:
        raise AblationRefused(
            f"{DISABLE_RERANKER_ENV} is set ({env[DISABLE_RERANKER_ENV]!r}); it silently changes the "
            "default top_n from cfg.reranker_top_n to 40 and the cache fingerprint. Unset it."
        )
    return tuple(arms)


def _latency(run: ArmRun) -> dict[str, Any]:
    from mao.eval.benchmark_metrics import percentile

    return {
        "measure": "fusion observation, CUMULATIVE from retrieve() start (R-53); the reranker never "
                   "loaded in this harness, so compare arms with each other, not with the baseline",
        "p50_ms": percentile(run.latencies_ms, 0.50),
        "p95_ms": percentile(run.latencies_ms, 0.95),
        "n": len(run.latencies_ms),
    }


def _results_and_reports(measured: Any, runs: Mapping[str, ArmRun], out_dir: Path) -> tuple[dict, dict]:
    from mao.eval.benchmark_metrics import STAGE_FUSION, StageCost, evaluate_benchmark

    reports: dict[str, Any] = {}
    results: dict[str, Any] = {}
    for arm, run in runs.items():
        report = evaluate_benchmark(measured, run.rankings, stage=STAGE_FUSION)
        report = report.with_cost(StageCost.from_observations(
            STAGE_FUSION, latencies_ms=run.latencies_ms, cpu_seconds=run.cpu_seconds,
            peak_rss_bytes=run.peak_rss_bytes,
        ))
        reports[arm] = report
        results[arm] = {
            "report": report.as_dict(),
            "latency": _latency(run),
            "chunks": {"placed": run.placed, "unplaceable": run.unplaceable},
            "checkpoint": _display(out_dir / f"{arm}.checkpoint.jsonl"),
        }
    return results, reports


def run_ablation(
    arms: Sequence[str],
    measured: Any,
    subset: Any,
    *,
    module: ModuleType,
    out_dir: Path,
    top_n: int,
    warmup: int,
    provenance: Mapping[str, Any],
    baseline_checkpoint: Path | None,
    generated_utc: str,
) -> dict[str, Any]:
    """Run *arms* serially over *measured*, write checkpoints and ``ablation.json``."""
    from mao.domains import UNSCOPED
    from mao.eval.comparison import compare

    arms = validate_request(arms, os.environ)
    token = hashlib.sha256(f"{generated_utc}|{time.time_ns()}".encode()).hexdigest()[:8]
    out_dir.mkdir(parents=True, exist_ok=True)
    with isolated_cache(module, "warmup", token):
        for _ in range(max(warmup, 0)):
            started = time.perf_counter()
            capture_fusion(module, WARMUP_QUERY, domain=UNSCOPED, top_n=top_n)
            print(f"warm-up discarded: {(time.perf_counter() - started) * 1000:.0f}ms", flush=True)
    runs: dict[str, ArmRun] = {}
    for arm in arms:
        print(f"arm {arm}: {len(measured.queries)} queries", flush=True)
        runs[arm] = run_arm(arm, measured.queries, module=module, top_n=top_n,
                            checkpoint_path=out_dir / f"{arm}.checkpoint.jsonl", token=token)
    results, reports = _results_and_reports(measured, runs, out_dir)
    comparisons = [
        compare(reports[base], reports[cand], subset_id=subset.subset_id, baseline_label=base,
                candidate_label=cand).as_dict()
        for base, cand in COMPARISON_PAIRS if base in reports and cand in reports
    ]
    reproduction = None
    if "incumbent" in runs and baseline_checkpoint is not None and baseline_checkpoint.exists():
        reproduction = reproduction_check(runs["incumbent"].rankings, baseline_checkpoint)
    record = {
        "schema": ABLATION_SCHEMA,
        "generated_utc": generated_utc,
        "arm_fingerprint": arm_fingerprint(arms),
        "arms": arm_specs(arms),
        "subset": subset.as_dict(),
        "benchmark": {"benchmark_id": measured.benchmark_id, "fingerprint": measured.fingerprint()},
        "known_bias": measured.known_bias,
        "provenance": {
            **dict(provenance),
            "top_n": top_n,
            "warmup_queries_discarded": max(warmup, 0),
            "reranker": "never loaded: every query stopped at the fusion observation (private sentinel)",
            "cache_isolation": (
                f"{RUN_ID_ENV}={RUN_ID_PREFIX}-<arm>-{token} per arm and the in-process cache cleared "
                "before and after each arm; no cache write can occur because the query stops before step 9"
            ),
            DISABLE_RERANKER_ENV: "unset (refused otherwise)",
        },
        "results": results,
        "comparisons": comparisons,
        "reproduction_check": reproduction,
        "notes": [
            "Fusion stage = the candidate list handed to the reranker: after RRF, graph merge, "
            "both-legs boost and domain boost.",
            "Held-out decides every comparison (mao.eval.comparison); tuning never decides.",
            "Arms patch module attributes of mao.rag.retrieval.pipeline inside this process only; "
            "no production file or default changes.",
            "Entity-linking precision/recall is not measured (no independent gold set; P2-14).",
        ],
    }
    (out_dir / "ablation.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return record


# --------------------------------------------------------------------------- CLI


def _pin_and_read_threads(threads: int) -> tuple[str, int, str]:
    """S1: pin before torch is imported, then read the values back from the library."""
    pin_threads(threads)
    import torch

    torch.set_num_threads(threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return os.environ.get("OMP_NUM_THREADS", "<unset>"), torch.get_num_threads(), device


def _workspace_kind() -> str:
    from mao.core.workspace import describe_workspace

    return describe_workspace().kind


def _baseline_top_n(record: Path) -> int | None:
    if not record.exists():
        return None
    return int(json.loads(record.read_text(encoding="utf-8"))["provenance"]["reranker"]["top_n"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true", help="every query in the benchmark")
    group.add_argument("--subset", default="44+16", help="declared subset N_tuning+N_held_out (default 44+16)")
    parser.add_argument("--arms", default=",".join(ARM_ORDER))
    parser.add_argument("--threads", type=int, default=4, help="pinned thread count (S1)")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--benchmark", default=str(_REPO_ROOT / "mao" / "data" / "benchmark_v1.json"))
    parser.add_argument("--baseline-checkpoint", default=str(DEFAULT_BASELINE_CHECKPOINT))
    parser.add_argument("--allow-non-primary", action="store_true",
                        help="run outside the primary checkout (R-52: a worktree's collection is empty)")
    args = parser.parse_args(argv)

    try:
        arms = validate_request([a.strip() for a in args.arms.split(",") if a.strip()], os.environ)
    except AblationRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    omp, torch_threads, device = _pin_and_read_threads(args.threads)
    print(f"S1 pinned: OMP_NUM_THREADS={omp} torch.get_num_threads()={torch_threads} device={device}", flush=True)

    from mao.core.config import cfg
    from mao.eval.comparison import DECLARED_SUBSETS
    from mao.eval.run_record import QuerySubset, observed_library_versions
    from mao.rag.retrieval import pipeline

    try:
        validate_request(arms, os.environ)  # .env is loaded by mao.core.config; check again
        kind = _workspace_kind()
        if kind != "primary" and not args.allow_non_primary:
            raise AblationRefused(
                f"workspace is {kind!r}; only the primary checkout addresses the populated collection "
                "(R-52). Run from the primary checkout, or pass --allow-non-primary knowingly."
            )
        whole = load_benchmark(args.benchmark)
        if args.full:
            subset = QuerySubset.whole_set(whole)
        else:
            n_tuning, _, n_held_out = args.subset.partition("+")
            subset = QuerySubset.stratified_id_prefix(whole, n_tuning=int(n_tuning), n_held_out=int(n_held_out))
        if subset.subset_id not in DECLARED_SUBSETS:
            raise AblationRefused(f"subset {subset.subset_id!r} is not declared {sorted(DECLARED_SUBSETS)}")
    except AblationRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    measured = subset.restrict(whole)
    top_n = cfg.reranker_top_n
    baseline_top_n = _baseline_top_n(DEFAULT_BASELINE_RECORD)
    provenance = {
        "git_sha": git_sha(),
        "workspace_kind": kind,
        "threads": {"OMP_NUM_THREADS": omp, "torch_num_threads": torch_threads},
        "device": device,
        "library_versions": dict(observed_library_versions()),
        "top_k": cfg.reranker_top_k,
        "subset_id": subset.subset_id,
        "baseline_top_n": baseline_top_n,
        "top_n_matches_baseline": baseline_top_n == top_n,
    }
    generated = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    checkpoint = Path(args.baseline_checkpoint)
    record = run_ablation(
        arms, measured, subset, module=pipeline, out_dir=Path(args.out_dir), top_n=top_n,
        warmup=args.warmup, provenance=provenance,
        baseline_checkpoint=checkpoint if checkpoint.exists() else None, generated_utc=generated,
    )
    for comparison in record["comparisons"]:
        print(f"{comparison['baseline']:>10s} -> {comparison['candidate']:<12s} {comparison['verdict']}", flush=True)
    if record["reproduction_check"] is not None:
        check = record["reproduction_check"]
        print(f"incumbent reproduction: {check['exact_list_matches']}/{check['n_compared']} exact, "
              f"mean Jaccard {check['mean_jaccard']:.4f}", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
