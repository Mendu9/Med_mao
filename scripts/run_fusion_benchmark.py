"""P2-8 (Wave 6, C1): fusion arms over one common C2 chunk identity, then one frozen candidate.

What is measured
----------------
Both legs AS SHIPPED over ``whole-document@1.0.0`` (``scripts.fusion_legs``: the
accepted J2 dense artifact, exact cosine; the shipped BM25), each fed the
production query expansion, each read to depth 200 once. Every arm is a
:class:`mao.rag.retrieval.fusion_config.FusionConfig` applied to those lists:

``incumbent``      RRF k=60, dense:sparse 1:1, depth 20 - the shipped pipeline's
                   candidate generation (``RERANKER_TOP_N=20``), without the graph.
``rrf``            weighted RRF: k in {10, 30, 60, 100} x dense weight in
                   {0.25, 0.5, 1, 2, 4} (sparse 1) x depth in {20, 50, 100}.
                   P2-8: "do not choose k or weights by folklore".
``minmax``         score-normalised CombSUM, each leg min-max normalised within
                   itself, dense weight in {0.1..0.9} (sparse 1 - w) x depth.
``zscore``         the same with distribution-based normalisation (Qdrant's DBSF).
``native_rrf``     Qdrant Query API prefetch (dense + native sparse) fused
``native_dbsf``    server-side, local mode, x depth. Their sparse leg is Qdrant's
                   native BM25 (W5 B2), not rank_bm25: a leg-plus-fusion bundle.
``dense`` /        each leg alone (a fusion of one list), depth 200, for reference.
``sparse``

No arm consumes graph-derived candidates (W6 resolution R4), so nothing here is a
claim about the graph leg.

How one is chosen (W6 resolution R12, declared before the run)
---------------------------------------------------------------
On the TUNING split of the full set only (n=420): maximise fusion-stage
Recall@50 subject to tuning nDCG@10 >= incumbent tuning nDCG@10 - 0.005; ties
within 0.002 Recall@50 -> higher tuning nDCG@10 -> family order -> smaller depth ->
k nearest 60 -> dense weight nearest 1. The held-out split then decides the
comparison with the incumbent under ``mao.eval.comparison`` (R-55), and the whole
grid's held-out numbers are reported as sensitivity.

The selected configuration is FROZEN to ``manifests/candidates/fusion.candidate.json``
with its digest, the leg identities, the dense-search rule (W60 R6) and the digest
of its candidate lists. No latency is recorded (S1): fusion arithmetic over <= 400
items is not what costs time, and the legs are unchanged from Wave 5.

Usage (primary checkout)::

    python -m scripts.run_fusion_benchmark --freeze
    python -m scripts.run_fusion_benchmark --out <other.json> --check-against reports/w6/fusion/fusion_benchmark.json
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    BenchmarkReport,
    evaluate_benchmark,
)
from mao.eval.comparison import PROTOCOL_VERSION, compare, ranking_from_results  # noqa: E402
from mao.eval.run_record import QuerySubset  # noqa: E402
from mao.rag.contracts import UNCALIBRATED, RetrievalResult  # noqa: E402
from mao.rag.retrieval.fusion_config import (  # noqa: E402
    DENSE,
    MINMAX_METHOD,
    NATIVE_DBSF_METHOD,
    NATIVE_METHODS,
    NATIVE_RRF_METHOD,
    RRF_METHOD,
    SPARSE,
    ZSCORE_METHOD,
    FusionConfig,
    frozen_payload,
    fuse,
)

REPORT_SCHEMA = "mao.reports.w6.fusion_benchmark/1.0.0"
N_TUNING, N_HELD_OUT = 44, 16
RECALL = "recall_at_50"
NDCG = "ndcg_at_10"
NDCG_GUARD = 0.005
RECALL_TIE = 0.002
FAMILY_ORDER: tuple[str, ...] = (RRF_METHOD, MINMAX_METHOD, ZSCORE_METHOD, NATIVE_RRF_METHOD, NATIVE_DBSF_METHOD)
RRF_K_GRID: tuple[int, ...] = (10, 30, 60, 100)
RRF_DENSE_WEIGHTS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
NORM_DENSE_WEIGHTS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DEPTH_GRID: tuple[int, ...] = (20, 50, 100)
LEG_DEPTH = 200
INCUMBENT = FusionConfig(method=RRF_METHOD, depth=20, weights={DENSE: 1.0, SPARSE: 1.0}, rrf_k=60)
INCUMBENT_LABEL = "incumbent"
DENSE_ONLY = FusionConfig(method=RRF_METHOD, depth=LEG_DEPTH, weights={DENSE: 1.0, SPARSE: 0.0}, rrf_k=60)
SPARSE_ONLY = FusionConfig(method=RRF_METHOD, depth=LEG_DEPTH, weights={DENSE: 0.0, SPARSE: 1.0}, rrf_k=60)

DEFAULT_BENCHMARK = _REPO_ROOT / "mao" / "data" / "benchmark_v1.json"
DEFAULT_OUT = _REPO_ROOT / "reports" / "w6" / "fusion" / "fusion_benchmark.json"
DEFAULT_FROZEN = _REPO_ROOT / "manifests" / "candidates" / "fusion.candidate.json"
DEFAULT_ANN_DEPTH = _REPO_ROOT / "reports" / "w6" / "w60" / "ann_depth.json"

JUSTIFICATIONS: Mapping[str, str] = {
    RRF_METHOD: "the incumbent family; P2-8 requires k and per-list weights tuned on development data, not "
                "folklore (k=60 and 1:1 were never tuned, F-14)",
    MINMAX_METHOD: "the simplest score-normalised fusion (CombSUM over per-leg min-max); P2-8 'score-normalized "
                   "fusion'. Uses the score magnitudes RRF discards",
    ZSCORE_METHOD: "distribution-based normalisation (mean +/- 3 sd), the algorithm behind Qdrant's DBSF, run "
                   "client-side over the SAME legs so it is attributable to fusion alone",
    NATIVE_RRF_METHOD: "Qdrant-native hybrid (P2-8 'native hybrid'): server-side RRF over a dense and a native "
                       "sparse prefetch. Bundles Qdrant's sparse leg (W5 B2), so not attributable to fusion alone",
    NATIVE_DBSF_METHOD: "Qdrant-native DBSF over the same prefetches; same bundling caveat",
    "legs": "each leg alone, for reference: fusion must beat both of its inputs to earn its place",
}


# --------------------------------------------------------------------------- grid


def grid() -> list[tuple[str, FusionConfig]]:
    """Every arm, labelled. Deterministic order: incumbent, legs, then the families."""
    arms: list[tuple[str, FusionConfig]] = [(INCUMBENT_LABEL, INCUMBENT), ("dense", DENSE_ONLY), ("sparse", SPARSE_ONLY)]
    seen = {INCUMBENT.digest()}
    for k, weight, depth in itertools.product(RRF_K_GRID, RRF_DENSE_WEIGHTS, DEPTH_GRID):
        config = FusionConfig(method=RRF_METHOD, depth=depth, weights={DENSE: weight, SPARSE: 1.0}, rrf_k=k)
        if config.digest() not in seen:
            seen.add(config.digest())
            arms.append((config.label, config))
    for method in (MINMAX_METHOD, ZSCORE_METHOD):
        for weight, depth in itertools.product(NORM_DENSE_WEIGHTS, DEPTH_GRID):
            config = FusionConfig(method=method, depth=depth, weights={DENSE: weight, SPARSE: round(1.0 - weight, 10)})
            arms.append((config.label, config))
    for method, depth in itertools.product((NATIVE_RRF_METHOD, NATIVE_DBSF_METHOD), DEPTH_GRID):
        config = FusionConfig(method=method, depth=depth, weights={DENSE: 1.0, SPARSE: 1.0})
        arms.append((config.label, config))
    return arms


# --------------------------------------------------------------------------- native hybrid (local mode)


class NativeHybrid:
    """A Qdrant local-mode collection holding the J2 artifact's dense vectors and native BM25 sparse vectors."""

    NAME = "w6_native_hybrid_local"

    def __init__(self, identity: Any) -> None:
        from collections import Counter

        from qdrant_client import models

        from mao.rag.vector_topology import local_qdrant_client
        from scripts.run_native_sparse_benchmark import B, K1, tokenize

        artifact = identity.artifact
        text_of = {(c, d): t for c, d, t in zip(identity.corpus.chunk_ids, identity.corpus.doc_ids,
                                                  identity.corpus.texts, strict=True)}
        self.refs = artifact.refs
        tokenized = [tokenize(text_of[(ref.chunk_id, ref.doc_id)]) for ref in self.refs]
        self.vocabulary = {t: i for i, t in enumerate(sorted({t for doc in tokenized for t in doc}))}
        self._tokenize = tokenize
        avgdl = statistics.fmean(len(doc) for doc in tokenized)
        self.client = local_qdrant_client()
        self.client.create_collection(
            self.NAME,
            vectors_config={"dense": models.VectorParams(size=artifact.vectors.shape[1], distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        points = []
        for row, doc in enumerate(tokenized):
            counts = Counter(doc)
            norm = K1 * (1 - B + B * len(doc) / avgdl)
            terms = sorted(counts, key=self.vocabulary.__getitem__)
            points.append(models.PointStruct(id=row, vector={
                "dense": artifact.vectors[row].tolist(),
                "bm25": models.SparseVector(indices=[self.vocabulary[t] for t in terms],
                                            values=[counts[t] * (K1 + 1) / (counts[t] + norm) for t in terms]),
            }))
        self.client.upsert(self.NAME, points=points)

    def search(self, method: str, query_text: str, query_vector: Any, depth: int) -> tuple[RetrievalResult, ...]:
        from collections import Counter

        from qdrant_client import models

        counts = Counter(t for t in self._tokenize(query_text) if t in self.vocabulary)
        ids = sorted(self.vocabulary[t] for t in counts)
        by_id = {self.vocabulary[t]: float(n) for t, n in counts.items()}
        prefetch = [models.Prefetch(query=[float(x) for x in query_vector], using="dense", limit=depth)]
        if ids:
            prefetch.append(models.Prefetch(query=models.SparseVector(indices=ids, values=[by_id[i] for i in ids]),
                                            using="bm25", limit=depth))
        fusion = models.Fusion.RRF if method == NATIVE_RRF_METHOD else models.Fusion.DBSF
        hits = self.client.query_points(self.NAME, prefetch=prefetch, query=models.FusionQuery(fusion=fusion),
                                        limit=2 * depth).points
        ordered = sorted(hits, key=lambda h: (-h.score, int(h.id)))  # Qdrant does not specify tie order
        return tuple(
            RetrievalResult.for_chunk(self.refs[int(h.id)], score=float(h.score), score_scale=UNCALIBRATED,
                                      retriever_id=f"fusion.{method}", rank=rank)
            for rank, h in enumerate(ordered, start=1)
        )


# --------------------------------------------------------------------------- measurement


@dataclass
class Arm:
    label: str
    config: FusionConfig
    rankings: dict[str, tuple[str, ...]]
    lists_sha256: str
    reports: dict[str, BenchmarkReport]


def _rankings_sha256(rankings: Mapping[str, Sequence[str]]) -> str:
    return hashlib.sha256(json.dumps({q: list(r) for q, r in sorted(rankings.items())},
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def run_arms(
    arms: Sequence[tuple[str, FusionConfig]],
    dense: Mapping[str, Sequence[RetrievalResult]],
    sparse: Mapping[str, Sequence[RetrievalResult]],
    subsets: Mapping[str, BenchmarkSet],
    *,
    native: NativeHybrid | None = None,
    native_inputs: Mapping[str, tuple[str, Any]] | None = None,
) -> tuple[list[Arm], dict[str, dict[str, tuple[RetrievalResult, ...]]]]:
    """Fuse every query for every arm; C3-check each list; score each declared subset at the fusion stage."""
    from scripts.fusion_legs import lists_digest

    measured: list[Arm] = []
    lists_by_label: dict[str, dict[str, tuple[RetrievalResult, ...]]] = {}
    for label, config in arms:
        lists: dict[str, tuple[RetrievalResult, ...]] = {}
        for query_id in dense:
            if config.method in NATIVE_METHODS:
                if native is None or native_inputs is None:
                    raise RuntimeError(f"{label} needs the native hybrid index")
                text, vector = native_inputs[query_id]
                lists[query_id] = native.search(config.method, text, vector, config.depth)
            else:
                lists[query_id] = fuse(config, dense[query_id], sparse[query_id])
        rankings = {q: ranking_from_results(r, require_c2=True) for q, r in lists.items()}  # the C3 check
        reports = {
            subset_id: evaluate_benchmark(bench, {q.query_id: rankings[q.query_id] for q in bench.queries},
                                          stage=STAGE_FUSION)
            for subset_id, bench in subsets.items()
        }
        measured.append(Arm(label, config, rankings, lists_digest(lists), reports))
        lists_by_label[label] = lists
    return measured, lists_by_label


# --------------------------------------------------------------------------- selection (tuning only)


def _mean(report: BenchmarkReport, split: str, metric: str) -> float:
    return report.split(split).mean_of(metric)


def select(arms: Sequence[Arm], *, full_subset_id: str) -> tuple[Arm, dict[str, Any]]:
    """The R12 rule, reading the full set's TUNING split only."""
    by_label = {a.label: a for a in arms}
    incumbent_ndcg = _mean(by_label[INCUMBENT_LABEL].reports[full_subset_id], SPLIT_TUNING, NDCG)
    floor = incumbent_ndcg - NDCG_GUARD
    scored = [
        (a, _mean(a.reports[full_subset_id], SPLIT_TUNING, RECALL), _mean(a.reports[full_subset_id], SPLIT_TUNING, NDCG))
        for a in arms
    ]
    eligible = [s for s in scored if s[2] >= floor]
    best_recall = max(s[1] for s in eligible)
    tied = [s for s in eligible if s[1] >= best_recall - RECALL_TIE]

    def order(item: tuple[Arm, float, float]) -> tuple[Any, ...]:
        arm, _, ndcg = item
        c = arm.config
        family = FAMILY_ORDER.index(c.method) + (len(FAMILY_ORDER) if arm.label in ("dense", "sparse") else 0)
        k_distance = abs(c.rrf_k - 60) if c.rrf_k is not None else 0
        return (-round(ndcg, 12), family, c.depth, k_distance, abs(c.weights[DENSE] - 1.0), arm.label)

    chosen = sorted(tied, key=order)[0][0]
    return chosen, {
        "rule": "max tuning Recall@50 s.t. tuning nDCG@10 >= incumbent - 0.005; ties within 0.002 -> higher "
                "tuning nDCG@10 -> family order rrf<minmax<zscore<native_rrf<native_dbsf (single legs last) -> "
                "smaller depth -> k nearest 60 -> dense weight nearest 1 -> label",
        "split_read": SPLIT_TUNING,
        "subset_read": full_subset_id,
        "incumbent_tuning_ndcg_at_10": incumbent_ndcg,
        "ndcg_floor": floor,
        "eligible": len(eligible),
        "best_tuning_recall_at_50": best_recall,
        "tied_within_0.002": sorted(s[0].label for s in tied),
        "selected": chosen.label,
    }


# --------------------------------------------------------------------------- sensitivity


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for m in range(i, j + 1):
                out[order[m]] = (i + j) / 2.0
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def _neighbours(chosen: FusionConfig, arms: Sequence[Arm]) -> list[Arm]:
    """Arms of the same method differing from *chosen* by one grid step in exactly one parameter."""
    def steps(config: FusionConfig) -> dict[str, Any]:
        return {"k": config.rrf_k, "w": config.weights[DENSE], "d": config.depth}

    grids = {"k": RRF_K_GRID, "w": RRF_DENSE_WEIGHTS if chosen.method == RRF_METHOD else NORM_DENSE_WEIGHTS,
             "d": DEPTH_GRID}
    base = steps(chosen)
    out = []
    for arm in arms:
        if arm.config.method != chosen.method or arm.label in ("dense", "sparse", INCUMBENT_LABEL):
            continue
        other = steps(arm.config)
        diff = [p for p in base if base[p] != other[p]]
        if len(diff) != 1:
            continue
        p = diff[0]
        grid_p = grids[p]
        if base[p] in grid_p and other[p] in grid_p and abs(grid_p.index(base[p]) - grid_p.index(other[p])) == 1:
            out.append(arm)
    return out


def sensitivity(arms: Sequence[Arm], chosen: Arm, *, full_subset_id: str) -> dict[str, Any]:
    table = []
    for arm in arms:
        report = arm.reports[full_subset_id]
        table.append({
            "label": arm.label,
            "tuning": {m: round(_mean(report, SPLIT_TUNING, m), 6) for m in PRIMARY_METRICS},
            "held_out": {m: round(_mean(report, SPLIT_HELD_OUT, m), 6) for m in PRIMARY_METRICS},
        })
    correlation = {
        m: round(_spearman([r["tuning"][m] for r in table], [r["held_out"][m] for r in table]), 4) for m in PRIMARY_METRICS
    }
    held_recall = sorted((r["held_out"][RECALL] for r in table), reverse=True)
    chosen_row = next(r for r in table if r["label"] == chosen.label)
    neighbourhood = [next(r for r in table if r["label"] == n.label) for n in _neighbours(chosen.config, arms)]
    return {
        "subset_id": full_subset_id,
        "note": "descriptive: held-out numbers for every arm, read AFTER selection; they did not and could not "
                "change it (select() reads the tuning split only)",
        "tuning_vs_held_out_spearman": correlation,
        "selected_held_out_rank_by_recall_at_50": held_recall.index(chosen_row["held_out"][RECALL]) + 1,
        "arms": len(table),
        "selected": chosen_row,
        "neighbourhood": neighbourhood,
        "table": table,
    }


# --------------------------------------------------------------------------- report


def _split_means(report: BenchmarkReport) -> dict[str, dict[str, float]]:
    return {split: {m: round(report.split(split).mean_of(m), 6) for m in PRIMARY_METRICS + SECONDARY_METRICS}
            for split in (SPLIT_TUNING, SPLIT_HELD_OUT)}


def comparisons(arms: Sequence[Arm], chosen: Arm, subset_ids: Sequence[str], full_subset_id: str) -> list[dict[str, Any]]:
    by_label = {a.label: a for a in arms}
    incumbent = by_label[INCUMBENT_LABEL]
    pairs: list[tuple[str, Arm, Arm, Sequence[str]]] = [("decision: selected vs incumbent", incumbent, chosen, subset_ids)]
    same_depth = FusionConfig(method=RRF_METHOD, depth=chosen.config.depth, weights={DENSE: 1.0, SPARSE: 1.0}, rrf_k=60)
    at_depth = next((a for a in arms if a.config.digest() == same_depth.digest()), None)
    if at_depth is not None and at_depth.label not in (chosen.label, INCUMBENT_LABEL):
        pairs.append(("attribution: depth alone (incumbent k/weights at the selected depth) vs incumbent",
                      incumbent, at_depth, (full_subset_id,)))
        pairs.append(("attribution: selected vs incumbent k/weights at the same depth", at_depth, chosen,
                      (full_subset_id,)))
    for leg in ("dense", "sparse"):
        pairs.append((f"reference: {leg} leg alone vs incumbent", incumbent, by_label[leg], (full_subset_id,)))
    out = []
    for purpose, base, cand, subsets in pairs:
        for subset_id in subsets:
            result = compare(base.reports[subset_id], cand.reports[subset_id], subset_id=subset_id,
                             baseline_label=base.label, candidate_label=cand.label)
            out.append({"purpose": purpose, **result.as_dict()})
    return out


def sparse_leg_identity(config: FusionConfig, identity: Any) -> str:
    """The sparse leg the configuration actually reads - Qdrant's native one for the native methods."""
    params = identity.sparse_params
    if config.method in NATIVE_METHODS:
        return (f"qdrant-native-sparse|modifier=IDF|{params.tokenizer_id}|client-tf k1={params.k1} b={params.b}"
                "|scripts.run_native_sparse_benchmark (W5 B2)")
    return f"{identity.as_dict()['sparse']['manifest_id']}|{params.tokenizer_id}|k1={params.k1}|b={params.b}"


NATIVE_NOTE = (
    "A native method runs inside Qdrant: a dense prefetch and a native-sparse prefetch, each to `depth`, fused "
    "server-side (unweighted - the weights field is nominal). It was measured in Qdrant LOCAL mode "
    "(qdrant_client's in-process reimplementation); a served deployment must show the server's fusion "
    "reproduces these lists before promotion, and adopting it replaces the rank_bm25 leg with Qdrant's native "
    "sparse leg (P2-12)."
)


def dense_search_rule(ann_depth_path: Path, depth: int) -> dict[str, Any]:
    """W60 R6 for the selected depth: how a served collection must be searched to reproduce these lists."""
    data = json.loads(ann_depth_path.read_text(encoding="utf-8"))
    whole = data["collections"]["whole_document"]
    chunked = data["collections"]["section_aware"]
    rule_depth = min((d for d in data["depths"] if d >= depth), default=max(data["depths"]))
    return {
        "mode": "exact",
        "measured_as": "exact cosine over the artifact (C1); a served replay must reproduce it",
        "whole_document_identity": {
            "collection": whole["collection"],
            "indexed_vectors": whole["indexed_vectors"],
            "rule_R6": whole["rule_R6"][f"depth_{rule_depth}"],
            "note": "584 points sit below Qdrant's full-scan threshold: search is exhaustive at any hnsw_ef",
        },
        "chunked_identity_requirement": {
            "collection": chunked["collection"],
            "depth_checked": rule_depth,
            "hnsw_ef": chunked["rule_R6"][f"depth_{rule_depth}"],
            "note": "if P2-12 promotes a >=10k-point chunked index, the dense leg must be searched at this hnsw_ef "
                    "(or exactly) to keep ANN recall@depth >= 0.999",
        },
        "source": ann_depth_path.relative_to(_REPO_ROOT).as_posix(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--freeze", action="store_true", help="write the frozen candidate")
    parser.add_argument("--frozen-out", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--ann-depth", type=Path, default=DEFAULT_ANN_DEPTH)
    parser.add_argument("--check-against", type=Path, default=None,
                        help="a previous report: exit 1 unless every arm's list digest is identical")
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import torch

    torch.set_num_threads(args.threads)
    from scripts import fusion_legs
    from scripts.run_baseline_benchmark import git_sha

    identity = fusion_legs.load_common_identity()
    benchmark = load_benchmark(args.benchmark)
    subset_objs = (QuerySubset.stratified_id_prefix(benchmark, n_tuning=N_TUNING, n_held_out=N_HELD_OUT),
                   QuerySubset.whole_set(benchmark))
    subsets = {s.subset_id: s.restrict(benchmark) for s in subset_objs}
    full_id = subset_objs[1].subset_id
    query_ids = [q.query_id for q in benchmark.queries]
    raw = [q.query for q in benchmark.queries]
    expanded = fusion_legs.expand_queries(raw)
    vectors = fusion_legs.encode_queries(expanded)
    dense = fusion_legs.dense_lists(identity, query_ids, vectors)
    sparse = fusion_legs.sparse_lists(identity, query_ids, expanded)
    native = NativeHybrid(identity)
    native_inputs = {q: (expanded[i], vectors[i]) for i, q in enumerate(query_ids)}
    arms, lists = run_arms(grid(), dense, sparse, subsets, native=native, native_inputs=native_inputs)
    chosen, selection = select(arms, full_subset_id=full_id)
    comps = comparisons(arms, chosen, list(subsets), full_id)

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "git_sha": git_sha(),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "<unset: randomised>"),
        "task": "MAO-P2-W6C C1 (P2-8 fusion) - CANDIDATES, no production default changed",
        "protocol": PROTOCOL_VERSION,
        "stage": STAGE_FUSION,
        "benchmark_id": benchmark.benchmark_id,
        "benchmark_fingerprint": benchmark.fingerprint(),
        "known_bias": benchmark.known_bias,
        "bias_exposed": True,
        "common_identity": identity.as_dict(),
        "query_expansion": fusion_legs.expansion_record(raw, expanded),
        "leg_lists_sha256": {"dense": fusion_legs.lists_digest(dense), "sparse": fusion_legs.lists_digest(sparse)},
        "families": dict(JUSTIFICATIONS),
        "native": {"mode": "Qdrant local mode (in-process), nothing written to any server",
                   "rrf": "Qdrant's server-side RRF constant (not configurable in this client)",
                   "sparse_leg": "W5 B2 native BM25 (IDF modifier), not rank_bm25"},
        "graph": "no arm consumes graph-derived candidates (W6 resolution R4); no graph claim",
        "subsets": [s.as_dict() | ({"query_ids": None} if s.is_full else {}) for s in subset_objs],
        "arms": [
            {"label": a.label, "config": a.config.as_dict(), "config_digest": a.config.digest(),
             "lists_sha256": a.lists_sha256,
             "runs": {sid: _split_means(r) for sid, r in a.reports.items()}}
            for a in arms
        ],
        "selection": selection,
        "comparisons": comps,
        "sensitivity": sensitivity(arms, chosen, full_subset_id=full_id),
        "latency": "not recorded (S1); fusion arithmetic is not the cost, and the legs are unchanged from Wave 5",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    if args.freeze:
        frozen_config = FusionConfig(
            method=chosen.config.method, depth=chosen.config.depth, weights=chosen.config.weights,
            rrf_k=chosen.config.rrf_k, dense_search={"mode": "exact"},
            legs={"dense": identity.artifact.identity.digest, "sparse": sparse_leg_identity(chosen.config, identity)},
            chunker_id=identity.artifact.identity.chunks.chunker_id,
        )
        frozen_lists = {q: fuse(frozen_config, dense[q], sparse[q]) for q in query_ids} \
            if frozen_config.method not in NATIVE_METHODS else lists[chosen.label]
        payload = frozen_payload(
            frozen_config,
            status="candidate (Wave 6 C1) - frozen before any reranker is scored; not read by any production loader",
            selected_arm=chosen.label,
            selection=selection,
            dense_search_rule=dense_search_rule(args.ann_depth, frozen_config.depth),
            candidate_lists_sha256=fusion_legs.lists_digest(frozen_lists),
            leg_lists_sha256=report["leg_lists_sha256"],
            query_expansion=report["query_expansion"],
            benchmark={"benchmark_id": benchmark.benchmark_id, "fingerprint": benchmark.fingerprint()},
            common_identity=identity.as_dict(),
            report=args.out.relative_to(_REPO_ROOT).as_posix() if args.out.is_relative_to(_REPO_ROOT) else str(args.out),
            git_sha=report["git_sha"],
            execution=NATIVE_NOTE if frozen_config.method in NATIVE_METHODS else "client-side fuse()",
        )
        args.frozen_out.parent.mkdir(parents=True, exist_ok=True)
        args.frozen_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"FROZEN {chosen.label} digest={frozen_config.digest()}")

    print(json.dumps(selection, indent=1))
    for c in comps:
        print(f"{c['purpose']:<70s} {c['subset_id']:<28s} {c['verdict']}")
    if args.check_against is not None:
        previous = {a["label"]: a["lists_sha256"] for a in json.loads(args.check_against.read_text(encoding="utf-8"))["arms"]}
        current = {a.label: a.lists_sha256 for a in arms}
        differ = sorted(k for k in set(previous) | set(current) if previous.get(k) != current.get(k))
        print(f"check-against {args.check_against.name}: {len(current) - len(differ)}/{len(current)} arms identical")
        if differ:
            print("DIFFERENT:", differ)
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
