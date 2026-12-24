"""P2-12 (Wave 7, E7): the declared retrieval packages, measured under rules fixed before any W7 number.

Packages (W7 resolution R4)
---------------------------
``P-INC``  the incumbent configuration: RRF k60 1:1 at depth 20 (the W6 ``incumbent`` arm);
``P-WD``   whole-document@1.0.0, fusion chosen by RULE-FUSION;
``P-CH``   section-aware@1.0.0 (the incumbent model's accepted-model artifact dx_9b2c6e5a and
           rank_bm25 with the shipped tokenizer/k1/b over the SAME C2 chunk set), fusion chosen by
           RULE-CHUNK.

Rules (verbatim from W7_RESOLVED_EXECUTION.yaml)
------------------------------------------------
RULE-FUSION  the W6 R12 rule applied to the client-side arms of the W6 grid (tuning split of the full
             set only) gives S_wd; S_wd replaces the frozen native DBSF candidate iff
             compare(native_dbsf -> S_wd) is not WORSE on the full set and on 44+16@1.
RULE-CHUNK   R12 over the declared section-aware arms (guard: P-INC's tuning nDCG@10 - 0.005) gives
             S_ch; P-CH is promoted over P-WD iff compare(P-WD -> P-CH) on the full set is BETTER on
             at least one primary metric and WORSE on none, and 44+16@1 is not WORSE.
RULE-RERANK  scored by ``score`` / decided by ``report`` (latency from the S1 probe).

The selection functions read the TUNING split only; held-out numbers are read after selection
and decide only the pre-declared comparisons.

Usage (primary checkout)::

    python -m scripts.run_package_evaluation fusion            # RULE-FUSION + RULE-CHUNK, writes selected lists
    python -m scripts.run_package_evaluation fusion --out <other> --check-against reports/w7/eval/fusion_stage.json
    python -m scripts.run_package_evaluation score --spec minilm-l6-msmarco --full
    python -m scripts.run_package_evaluation report            # RULE-RERANK + decision record
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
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
    STAGE_RERANK,
    BenchmarkReport,
    evaluate_benchmark,
)
from mao.eval.comparison import BETTER, PROTOCOL_VERSION, WORSE, compare, ranking_from_results  # noqa: E402
from mao.eval.run_record import QuerySubset  # noqa: E402
from mao.rag.contracts import RetrievalResult  # noqa: E402
from mao.rag.retrieval.fusion_config import (  # noqa: E402
    CLIENT_METHODS,
    DENSE,
    MINMAX_METHOD,
    NATIVE_DBSF_METHOD,
    RRF_METHOD,
    SPARSE,
    ZSCORE_METHOD,
    FusionConfig,
    fuse,
)

REPORT_SCHEMA = "mao.reports.w7.package_evaluation/1.0.0"
N_TUNING, N_HELD_OUT = 44, 16
RECALL = "recall_at_50"
NDCG = "ndcg_at_10"
NDCG_GUARD = 0.005
RECALL_TIE = 0.002
FAMILY_ORDER: tuple[str, ...] = (RRF_METHOD, MINMAX_METHOD, ZSCORE_METHOD, "native_rrf", NATIVE_DBSF_METHOD)

SECTION_AWARE_DIRECTORY = "dx_9b2c6e5ac06763af7fd410fd572c1412eed1fa4532b367d1a1912131e4112c85"
SECTION_AWARE_CHUNK_MANIFEST = _REPO_ROOT / "manifests" / "candidates" / "chunk.section-aware.manifest.json"
CH_RRF_K: tuple[int, ...] = (30, 60)
CH_NORM_WEIGHTS: tuple[float, ...] = (0.3, 0.5, 0.7)
CH_DEPTHS: tuple[int, ...] = (100, 200, 400)
CH_LEG_DEPTH = max(CH_DEPTHS)
NATIVE_LABEL = "native_dbsf|w1:1|d100"

RERANK_TOP_N = 20
SELECTION_BAND = 0.01
FALLBACK = "fallback"

DEFAULT_BENCHMARK = _REPO_ROOT / "mao" / "data" / "benchmark_v1.json"
DEFAULT_DIR = _REPO_ROOT / "reports" / "w7" / "eval"
W6_FUSION_REPORT = _REPO_ROOT / "reports" / "w6" / "fusion" / "fusion_benchmark.json"


# --------------------------------------------------------------------------- arms


@dataclass
class Arm:
    label: str
    identity: str  # "whole-document" | "section-aware"
    config: FusionConfig
    lists: dict[str, tuple[RetrievalResult, ...]]
    lists_sha256: str
    reports: dict[str, BenchmarkReport]


def section_aware_grid(chunker_id: str, dense_identity: str, sparse_leg: str) -> list[tuple[str, FusionConfig]]:
    """RULE-CHUNK's declared arms, in a deterministic order."""
    legs = {"dense": dense_identity, "sparse": sparse_leg}
    arms: list[tuple[str, FusionConfig]] = []
    for k, depth in itertools.product(CH_RRF_K, CH_DEPTHS):
        arms.append(("ch|", FusionConfig(method=RRF_METHOD, depth=depth, weights={DENSE: 1.0, SPARSE: 1.0}, rrf_k=k,
                                          legs=legs, chunker_id=chunker_id)))
    for method in (MINMAX_METHOD, ZSCORE_METHOD):
        for weight, depth in itertools.product(CH_NORM_WEIGHTS, CH_DEPTHS):
            arms.append(("ch|", FusionConfig(method=method, depth=depth,
                                              weights={DENSE: weight, SPARSE: round(1.0 - weight, 10)},
                                              legs=legs, chunker_id=chunker_id)))
    return [(prefix + config.label, config) for prefix, config in arms]


def _mean(report: BenchmarkReport, split: str, metric: str) -> float:
    return report.split(split).mean_of(metric)


def select_r12(arms: Sequence[Any], *, full_subset_id: str, guard_ndcg: float,
               single_legs: frozenset[str] = frozenset({"dense", "sparse"})) -> tuple[Any, dict[str, Any]]:
    """The W6 R12 rule with an explicit nDCG guard; reads the TUNING split of *full_subset_id* only.

    ``scripts.run_fusion_benchmark.select`` is this rule with the guard taken from its own
    ``incumbent`` arm; a test proves the two agree on the W6 grid.
    """
    floor = guard_ndcg - NDCG_GUARD
    scored = [(a, _mean(a.reports[full_subset_id], SPLIT_TUNING, RECALL),
               _mean(a.reports[full_subset_id], SPLIT_TUNING, NDCG)) for a in arms]
    eligible = [s for s in scored if s[2] >= floor]
    if not eligible:
        raise ValueError(f"no arm meets the nDCG guard {floor:.6f}")
    best_recall = max(s[1] for s in eligible)
    tied = [s for s in eligible if s[1] >= best_recall - RECALL_TIE]

    def order(item: tuple[Any, float, float]) -> tuple[Any, ...]:
        arm, _, ndcg = item
        c = arm.config
        family = FAMILY_ORDER.index(c.method) + (len(FAMILY_ORDER) if arm.label.split("|")[-1] in single_legs
                                                 or arm.label in single_legs else 0)
        k_distance = abs(c.rrf_k - 60) if c.rrf_k is not None else 0
        return (-round(ndcg, 12), family, c.depth, k_distance, abs(c.weights[DENSE] - 1.0), arm.label)

    chosen = sorted(tied, key=order)[0][0]
    return chosen, {
        "rule": "W6 R12: max tuning Recall@50 s.t. tuning nDCG@10 >= guard - 0.005; ties within 0.002 -> higher "
                "tuning nDCG@10 -> family order rrf<minmax<zscore<native_rrf<native_dbsf (single legs last) -> "
                "smaller depth -> k nearest 60 -> dense weight nearest 1 -> label",
        "split_read": SPLIT_TUNING,
        "subset_read": full_subset_id,
        "guard_tuning_ndcg_at_10": guard_ndcg,
        "ndcg_floor": floor,
        "candidates": len(arms),
        "eligible": len(eligible),
        "best_tuning_recall_at_50": best_recall,
        "tied_within_0.002": sorted(s[0].label for s in tied),
        "selected": chosen.label,
    }


def _split_means(report: BenchmarkReport) -> dict[str, dict[str, float]]:
    return {split: {m: round(report.split(split).mean_of(m), 6) for m in PRIMARY_METRICS + SECONDARY_METRICS}
            for split in (SPLIT_TUNING, SPLIT_HELD_OUT)}


def _compare(purpose: str, base: Any, cand: Any, subset_id: str, subset: QuerySubset) -> dict[str, Any]:
    result = compare(base.reports[subset_id], cand.reports[subset_id], subset_id=subset_id,
                     baseline_label=base.label, candidate_label=cand.label, subset=subset)
    return {"purpose": purpose, **result.as_dict()}


def _primary_verdicts(comparison: Mapping[str, Any]) -> dict[str, str]:
    return {d["metric"]: d["verdict"] for d in comparison["deltas"]
            if d["split"] == SPLIT_HELD_OUT and d["metric"] in PRIMARY_METRICS}


def not_worse(comparison: Mapping[str, Any]) -> bool:
    return WORSE not in _primary_verdicts(comparison).values()


def better_and_not_worse(comparison: Mapping[str, Any]) -> bool:
    verdicts = _primary_verdicts(comparison).values()
    return BETTER in verdicts and WORSE not in verdicts


def lists_digest(lists: Mapping[str, Sequence[RetrievalResult]]) -> str:
    canonical = {q: [[r.chunk_id, r.doc_id, r.rank] for r in results] for q, results in sorted(lists.items())}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def score_arm(label: str, identity: str, config: FusionConfig, lists: dict[str, tuple[RetrievalResult, ...]],
              subsets: Mapping[str, BenchmarkSet], stage: str = STAGE_FUSION) -> Arm:
    rankings = {q: ranking_from_results(r, require_c2=True) for q, r in lists.items()}  # the C3 check
    reports = {sid: evaluate_benchmark(bench, {q.query_id: rankings[q.query_id] for q in bench.queries}, stage=stage)
               for sid, bench in subsets.items()}
    return Arm(label, identity, config, lists, lists_digest(lists), reports)


# --------------------------------------------------------------------------- the section-aware identity


@dataclass(frozen=True)
class ChunkedIdentity:
    artifact: Any
    corpus: Any  # scripts.run_sparse_benchmark.SparseCorpus over the section-aware chunks
    chunker_id: str
    chunk_ids_digest: str


def load_section_aware_identity(artifact_root: Path, whole_document_corpus: Any) -> ChunkedIdentity:
    """Both legs over ONE section-aware C2 chunk set, refused unless every digest agrees."""
    from mao.artifacts.index_manifest import digest_of_items, load_index_manifest
    from mao.rag.dense_index import load_artifact
    from scripts.run_sparse_benchmark import SparseCorpus

    artifact = load_artifact(artifact_root / SECTION_AWARE_DIRECTORY)
    manifest = load_index_manifest(SECTION_AWARE_CHUNK_MANIFEST)
    if artifact.identity.chunks.chunk_digest != manifest.output.sha256:
        raise SystemExit("the section-aware artifact's chunk set is not the candidate chunk manifest's; refusing")
    if artifact.identity.embedding.revision != "b79526d6ef3645e0df4530322e266f24c829f5ef":
        raise SystemExit("the section-aware artifact is not the incumbent model revision; refusing (R-21/R-22)")
    text_of_doc = dict(zip(whole_document_corpus.doc_ids, whole_document_corpus.texts, strict=True))
    texts = tuple(ref.text_from(text_of_doc[ref.doc_id]) for ref in artifact.refs)  # verifies doc_sha256
    corpus = SparseCorpus(texts=texts, chunk_ids=tuple(r.chunk_id for r in artifact.refs),
                          doc_ids=tuple(r.doc_id for r in artifact.refs),
                          corpus_revision=whole_document_corpus.corpus_revision)
    if digest_of_items(tuple(sorted(corpus.chunk_ids))) != manifest.output.sha256:
        raise SystemExit("the sparse chunk ids do not re-derive the candidate chunk manifest digest; refusing")
    return ChunkedIdentity(artifact, corpus, artifact.identity.chunks.chunker_id, manifest.output.sha256)


def chunked_leg_lists(identity: ChunkedIdentity, query_ids: Sequence[str], vectors: Any,
                      expanded: Sequence[str]) -> tuple[dict[str, tuple[RetrievalResult, ...]],
                                                         dict[str, tuple[RetrievalResult, ...]]]:
    from mao.rag.retrieval.sparse import INCUMBENT_BM25, build_bm25_index
    from scripts.run_dense_benchmark import search as dense_search
    from scripts.run_sparse_benchmark import rank_query

    dense = {q: dense_search(identity.artifact, vectors[i], "dense.pubmedbert-base", min_docs=10 ** 9,
                             max_chunks=CH_LEG_DEPTH) for i, q in enumerate(query_ids)}
    index = build_bm25_index(identity.corpus.texts, INCUMBENT_BM25)
    sparse = {q: rank_query(index, identity.corpus, expanded[i], INCUMBENT_BM25, top_k=CH_LEG_DEPTH)
              for i, q in enumerate(query_ids)}
    return dense, sparse


# --------------------------------------------------------------------------- fusion stage (RULE-FUSION, RULE-CHUNK)


def run_fusion_stage(args: argparse.Namespace) -> dict[str, Any]:
    from mao.rag.retrieval.sparse import INCUMBENT_BM25
    from scripts import fusion_legs
    from scripts.run_baseline_benchmark import git_sha
    from scripts.run_fusion_benchmark import INCUMBENT_LABEL, NativeHybrid, grid, run_arms, select

    benchmark = load_benchmark(args.benchmark)
    subset_objs = (QuerySubset.stratified_id_prefix(benchmark, n_tuning=N_TUNING, n_held_out=N_HELD_OUT),
                   QuerySubset.whole_set(benchmark))
    subsets = {s.subset_id: s.restrict(benchmark) for s in subset_objs}
    by_id = {s.subset_id: s for s in subset_objs}
    sid, fid = subset_objs[0].subset_id, subset_objs[1].subset_id
    query_ids = [q.query_id for q in benchmark.queries]
    raw = [q.query for q in benchmark.queries]
    expanded = fusion_legs.expand_queries(raw)
    vectors = fusion_legs.encode_queries(expanded)

    # --- whole-document: the W6 grid re-run at this head (must reproduce every W6 arm digest)
    wd = fusion_legs.load_common_identity()
    dense = fusion_legs.dense_lists(wd, query_ids, vectors)
    sparse = fusion_legs.sparse_lists(wd, query_ids, expanded)
    native = NativeHybrid(wd)
    native_inputs = {q: (expanded[i], vectors[i]) for i, q in enumerate(query_ids)}
    w6_arms, w6_lists = run_arms(grid(), dense, sparse, subsets, native=native, native_inputs=native_inputs)
    w6_recorded = {a["label"]: a["lists_sha256"] for a in json.loads(W6_FUSION_REPORT.read_text(encoding="utf-8"))["arms"]}
    reproduced = sorted(a.label for a in w6_arms if w6_recorded.get(a.label) == a.lists_sha256)
    differ = sorted(a.label for a in w6_arms if w6_recorded.get(a.label) != a.lists_sha256)

    wd_arms = {a.label: Arm(a.label, "whole-document", a.config, w6_lists[a.label], a.lists_sha256, a.reports)
               for a in w6_arms}
    incumbent = wd_arms[INCUMBENT_LABEL]
    native_arm = wd_arms[NATIVE_LABEL]
    w6_selected, _ = select(w6_arms, full_subset_id=fid)

    client_side = [a for a in wd_arms.values() if a.config.method in CLIENT_METHODS]
    s_wd, fusion_selection = select_r12(client_side, full_subset_id=fid,
                                        guard_ndcg=_mean(incumbent.reports[fid], SPLIT_TUNING, NDCG))
    rule_fusion = [_compare("RULE-FUSION: frozen native_dbsf -> S_wd", native_arm, s_wd, s, by_id[s]) for s in (fid, sid)]
    substitute = all(not_worse(c) for c in rule_fusion)
    p_wd = s_wd if substitute else native_arm

    # --- section-aware: RULE-CHUNK
    ch = load_section_aware_identity(fusion_legs.DEFAULT_ARTIFACT_ROOT, wd.corpus)
    ch_dense, ch_sparse = chunked_leg_lists(ch, query_ids, vectors, expanded)
    sparse_leg = f"rank_bm25|{INCUMBENT_BM25.tokenizer_id}|k1={INCUMBENT_BM25.k1}|b={INCUMBENT_BM25.b}|{ch.chunker_id}"
    ch_arms: list[Arm] = []
    for label, config in section_aware_grid(ch.chunker_id, ch.artifact.identity.digest, sparse_leg):
        lists = {q: fuse(config, ch_dense[q], ch_sparse[q]) for q in query_ids}
        ch_arms.append(score_arm(label, "section-aware", config, lists, subsets))
    ch_legs = {name: score_arm(f"ch|{name}", "section-aware",
                               FusionConfig(method=RRF_METHOD, depth=CH_LEG_DEPTH, rrf_k=60, chunker_id=ch.chunker_id,
                                            weights={DENSE: float(name == "dense"), SPARSE: float(name == "sparse")}),
                               {q: fuse(FusionConfig(method=RRF_METHOD, depth=CH_LEG_DEPTH, rrf_k=60,
                                                     weights={DENSE: float(name == "dense"),
                                                              SPARSE: float(name == "sparse")}),
                                        ch_dense[q], ch_sparse[q]) for q in query_ids}, subsets)
               for name in ("dense", "sparse")}
    s_ch, chunk_selection = select_r12(ch_arms, full_subset_id=fid,
                                       guard_ndcg=_mean(incumbent.reports[fid], SPLIT_TUNING, NDCG))
    rule_chunk = [_compare("RULE-CHUNK: P-WD -> P-CH", p_wd, s_ch, s, by_id[s]) for s in (fid, sid)]
    promote_chunked = better_and_not_worse(rule_chunk[0]) and not_worse(rule_chunk[1])
    selected = s_ch if promote_chunked else p_wd

    reference = [
        _compare("reference: P-INC -> selected package (fusion stage)", incumbent, selected, s, by_id[s])
        for s in (fid, sid)
    ] + [_compare("reference: P-INC -> P-WD", incumbent, p_wd, fid, by_id[fid]),
         _compare("reference: P-INC -> S_ch", incumbent, s_ch, fid, by_id[fid]),
         _compare("reference: W6 selected (native) -> S_ch", native_arm, s_ch, fid, by_id[fid])] + [
        _compare(f"reference: section-aware {leg} leg alone -> S_ch", ch_legs[leg], s_ch, fid, by_id[fid])
        for leg in ("dense", "sparse")
    ]

    def arm_row(a: Arm) -> dict[str, Any]:
        lengths = [len({r.doc_id for r in lst}) for lst in a.lists.values()]
        return {"label": a.label, "identity": a.identity, "config": a.config.as_dict(), "config_digest": a.config.digest(),
                "lists_sha256": a.lists_sha256, "mean_distinct_docs": round(sum(lengths) / len(lengths), 3),
                "runs": {s: _split_means(r) for s, r in a.reports.items()}}

    args.dir.mkdir(parents=True, exist_ok=True)
    selected_payload = {
        "schema": "mao.reports.w7.selected_lists/1.0.0",
        "label": selected.label, "identity": selected.identity, "config": selected.config.as_dict(),
        "config_digest": selected.config.digest(), "lists_sha256": selected.lists_sha256,
        "lists": {q: [[r.chunk_id, r.doc_id, r.score, r.score_scale, r.retriever_id, r.rank] for r in lst]
                  for q, lst in sorted(selected.lists.items())},
    }
    return {
        "schema": REPORT_SCHEMA,
        "stage": STAGE_FUSION,
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "git_sha": git_sha(),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "<unset: randomised>"),
        "task": "MAO-P2-W7D1 E7 (P2-12 promotion evaluation) - no production default changed",
        "protocol": PROTOCOL_VERSION,
        "benchmark_id": benchmark.benchmark_id,
        "benchmark_fingerprint": benchmark.fingerprint(),
        "known_bias": benchmark.known_bias,
        "bias_exposed": True,
        "query_expansion": fusion_legs.expansion_record(raw, expanded),
        "subsets": [s.as_dict() | ({"query_ids": None} if s.is_full else {}) for s in subset_objs],
        "identities": {
            "whole-document": wd.as_dict(),
            "section-aware": {"chunker_id": ch.chunker_id, "chunk_ids_digest": ch.chunk_ids_digest,
                              "chunks": ch.artifact.n_rows,
                              "dense": {"artifact": ch.artifact.directory.name, "identity": ch.artifact.identity.digest,
                                        "model": f"{ch.artifact.identity.embedding.model_id}@"
                                                 f"{ch.artifact.identity.embedding.revision}",
                                        "vectors_sha256": ch.artifact.vectors_sha256,
                                        "search": "exact cosine over unit float32 vectors, ties by artifact row order"},
                              "sparse": sparse_leg,
                              "leg_depth_read": CH_LEG_DEPTH},
        },
        "w6_reproduction": {"arms": len(w6_arms), "identical": len(reproduced), "different": differ,
                            "w6_selected_reselected": w6_selected.label},
        "rule_fusion": {"selection": fusion_selection, "comparisons": rule_fusion,
                        "S_wd": s_wd.label, "substitutes_for_native": substitute, "P_WD": p_wd.label},
        "rule_chunk": {"selection": chunk_selection, "comparisons": rule_chunk, "S_ch": s_ch.label,
                       "promote_chunked": promote_chunked},
        "selected_fusion": {"label": selected.label, "identity": selected.identity,
                            "config_digest": selected.config.digest(), "lists_sha256": selected.lists_sha256},
        "reference_comparisons": reference,
        "arms": [arm_row(a) for a in wd_arms.values() if a.label in {INCUMBENT_LABEL, NATIVE_LABEL, s_wd.label, "dense",
                                                                      "sparse"}]
                + [arm_row(a) for a in ch_arms] + [arm_row(a) for a in ch_legs.values()],
        "graph": "no arm consumes graph-derived candidates (RULE-GRAPH); no graph claim",
        "latency": "not recorded here (S1); see scripts/probe_package_resources.py",
        "_selected_payload": selected_payload,
    }


# --------------------------------------------------------------------------- rerank stage (RULE-RERANK)


def load_selected(directory: Path) -> tuple[dict[str, Any], dict[str, tuple[RetrievalResult, ...]]]:
    payload = json.loads((directory / "selected_lists.json").read_text(encoding="utf-8"))
    lists = {q: tuple(RetrievalResult(chunk_id=c, doc_id=d, score=s, score_scale=scale, retriever_id=rid, rank=rank)
                      for c, d, s, scale, rid, rank in rows) for q, rows in payload["lists"].items()}
    if lists_digest(lists) != payload["lists_sha256"]:
        raise SystemExit("selected_lists.json does not hash to its recorded digest; refusing")
    return payload, lists


def texts_for_selected(identity: str) -> Mapping[tuple[str, str], str]:
    from scripts import fusion_legs
    from scripts.run_sparse_benchmark import load_whole_document_corpus

    if identity == "whole-document":
        return fusion_legs.text_for(fusion_legs.load_common_identity())
    ch = load_section_aware_identity(fusion_legs.DEFAULT_ARTIFACT_ROOT, load_whole_document_corpus())
    return {(c, d): t for c, d, t in zip(ch.corpus.chunk_ids, ch.corpus.doc_ids, ch.corpus.texts, strict=True)}


def rerank_plan(benchmark: BenchmarkSet, subset: BenchmarkSet, *, full: bool) -> dict[str, int]:
    ids = [q.query_id for q in (benchmark.queries if full else subset.queries)]
    return {q: RERANK_TOP_N for q in ids}


def decide_reranker(tuning_ndcg: Mapping[str, float], latency_p50_ms: Mapping[str, float],
                    full_comparisons: Mapping[str, Mapping[str, Any]], licence_verified: Mapping[str, bool]) -> dict[str, Any]:
    """RULE-RERANK: the W6 C2 rule, then the two promotion conditions (held-out BETTER, licence verified)."""
    from scripts.run_rerank_benchmark import select as c2_select

    by_rule = c2_select(tuning_ndcg, latency_p50_ms)
    chosen = by_rule["selected"]
    spec = chosen.rsplit("@", 1)[0]
    reasons: list[str] = []
    if spec != FALLBACK:
        verdict = _primary_verdicts(full_comparisons[spec]).get(NDCG) if spec in full_comparisons else None
        if verdict != BETTER:
            reasons.append(f"{spec}: held-out nDCG@10 vs no reranker on the full set is {verdict}, not BETTER")
        if not licence_verified.get(spec, False):
            reasons.append(f"{spec}: licence unverified")
    promoted = f"{FALLBACK}@{RERANK_TOP_N}" if reasons else chosen
    return {**by_rule, "promotion_conditions_failed": reasons, "promoted": promoted}


def build_rerank_report(args: argparse.Namespace) -> dict[str, Any]:
    from mao.rag.reranker_registry import REGISTRY, get_spec
    from scripts.run_rerank_benchmark import fallback, read_scores, reranked

    benchmark = load_benchmark(args.benchmark)
    subset_obj = QuerySubset.stratified_id_prefix(benchmark, n_tuning=N_TUNING, n_held_out=N_HELD_OUT)
    full_obj = QuerySubset.whole_set(benchmark)
    subset, full = subset_obj.restrict(benchmark), full_obj.restrict(benchmark)
    payload, lists = load_selected(args.dir)
    scores = {spec: read_scores(args.dir / "scores" / f"{spec}.jsonl") for spec in REGISTRY}
    probe_path = args.dir / "resource_probe.json"
    probe = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.exists() else None

    def report(bench: BenchmarkSet, ranked: Mapping[str, Sequence[RetrievalResult]]) -> BenchmarkReport:
        return evaluate_benchmark(bench, {q.query_id: ranking_from_results(ranked[q.query_id], require_c2=True)
                                          for q in bench.queries}, stage=STAGE_RERANK)

    def covered(spec: str, bench: BenchmarkSet) -> bool:
        return all((q.query_id, r.chunk_id, r.doc_id) in scores[spec]
                   for q in bench.queries for r in lists[q.query_id][:RERANK_TOP_N])

    reports: dict[tuple[str, str], BenchmarkReport] = {}
    fb = f"{FALLBACK}@{RERANK_TOP_N}"
    for sid_obj, bench in ((subset_obj, subset), (full_obj, full)):
        reports[(fb, sid_obj.subset_id)] = report(bench, {q: fallback(lists[q], RERANK_TOP_N) for q in lists})
        for spec in REGISTRY:
            if covered(spec, bench):
                reports[(f"{spec}@{RERANK_TOP_N}", sid_obj.subset_id)] = report(
                    bench, {q.query_id: reranked(q.query_id, lists[q.query_id], scores[spec], spec, RERANK_TOP_N)
                            for q in bench.queries})
    sid, fid = subset_obj.subset_id, full_obj.subset_id
    comparisons: dict[str, dict[str, Any]] = {}
    listed: list[dict[str, Any]] = []
    for (label, subset_id) in sorted(reports):
        if label == fb:
            continue
        result = compare(reports[(fb, subset_id)], reports[(label, subset_id)], subset_id=subset_id,
                         baseline_label=fb, candidate_label=label,
                         subset=subset_obj if subset_id == sid else full_obj).as_dict()
        listed.append({"purpose": f"reordering effect: {label} vs no reranker", **result})
        if subset_id == fid:
            comparisons[label.rsplit("@", 1)[0]] = result
    # Selection reads the tuning split of the widest subset every candidate was scored on: 44+16@1.
    tuning = {label: reports[(label, sid)].split(SPLIT_TUNING).mean_of(NDCG) for (label, s) in reports if s == sid}
    latency = {fb: 0.0}
    if probe is not None:
        latency.update({f"{spec}@{RERANK_TOP_N}": float(probe["rerankers"][spec]["p50_ms"])
                        for spec in probe.get("rerankers", {})})
    missing_latency = sorted(label for label in tuning if label not in latency)
    decision = decide_reranker(tuning, {k: latency.get(k, float("inf")) for k in tuning}, comparisons,
                               {spec: get_spec(spec).license.startswith("apache") for spec in REGISTRY})
    return {
        "schema": REPORT_SCHEMA,
        "stage": STAGE_RERANK,
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "selected_fusion": {k: payload[k] for k in ("label", "identity", "config_digest", "lists_sha256")},
        "top_n": RERANK_TOP_N,
        "bound": {"44+16@1": "every reranker", "full": "every reranker except bge-reranker-v2-m3 (cost; W6 A1)"},
        "arms": {f"{label}|{s}": _split_means(r) for (label, s), r in sorted(reports.items())},
        "comparisons": listed,
        "latency_source": str(probe_path.relative_to(_REPO_ROOT).as_posix()) if probe else None,
        "latency_missing_for": missing_latency,
        "decision": decision,
        "uncertainty": "benchmark_v1 is title-derived with positive qrels only (W5-B1-1); no independent gold "
                       "set exists before P2-14, so a reranker's value on clinician queries is NOT measured here",
        "scores_sha256": {s: hashlib.sha256((args.dir / "scores" / f"{s}.jsonl").read_bytes()).hexdigest()
                          for s in REGISTRY if (args.dir / "scores" / f"{s}.jsonl").exists()},
    }


# --------------------------------------------------------------------------- Pareto (RULE-PARETO)


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {"p50": round(ordered[len(ordered) // 2], 1), "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 1),
            "n": len(ordered)}


def build_pareto(args: argparse.Namespace, *, incumbent_dir: Path) -> dict[str, Any]:
    """The incumbent re-measured on the verified replay (P2-12-REQ-W5-1) against the promoted package."""
    benchmark = load_benchmark(args.benchmark)
    subset_obj = QuerySubset.stratified_id_prefix(benchmark, n_tuning=N_TUNING, n_held_out=N_HELD_OUT)
    full_obj = QuerySubset.whole_set(benchmark)
    payload, lists = load_selected(args.dir)
    promoted = {q: ranking_from_results(lst, require_c2=True) for q, lst in lists.items()}
    fusion_rows = [json.loads(line) for line in (incumbent_dir / "fusion" / "incumbent.checkpoint.jsonl")
                   .read_text(encoding="utf-8").splitlines() if line.strip()]
    incumbent_fusion = {r["query_id"]: tuple(r["fusion_docs"]) for r in fusion_rows}
    rerank = json.loads((incumbent_dir / "rerank" / "incumbent_rerank.json").read_text(encoding="utf-8"))
    incumbent_served = {r["query_id"]: tuple(r["rerank_docs"]) for r in rerank["queries"]}
    top_k = int(rerank["top_k"])

    comparisons = []
    for subset in (full_obj, subset_obj):
        bench = subset.restrict(benchmark)
        base = evaluate_benchmark(bench, {q.query_id: incumbent_fusion[q.query_id] for q in bench.queries}, stage=STAGE_FUSION)
        cand = evaluate_benchmark(bench, {q.query_id: promoted[q.query_id] for q in bench.queries}, stage=STAGE_FUSION)
        comparisons.append({"purpose": "fusion stage: incumbent on the verified replay (production path, graph) -> "
                                       "promoted package",
                            **compare(base, cand, subset_id=subset.subset_id, baseline_label="P-INC@replay",
                                      candidate_label="P-WD (promoted)", subset=subset).as_dict()})
    bench = subset_obj.restrict(benchmark)
    base = evaluate_benchmark(bench, {q.query_id: incumbent_served[q.query_id] for q in bench.queries}, stage=STAGE_RERANK)
    cand = evaluate_benchmark(bench, {q.query_id: promoted[q.query_id][:top_k] for q in bench.queries}, stage=STAGE_RERANK)
    comparisons.append({"purpose": f"served top_k={top_k}: incumbent (bge-reranker-v2-m3) -> promoted (no reranker)",
                        **compare(base, cand, subset_id=subset_obj.subset_id, baseline_label="P-INC served",
                                  candidate_label="P-WD served", subset=subset_obj).as_dict()})
    probe = json.loads((args.dir / "resource_probe.json").read_text(encoding="utf-8"))
    ablation = json.loads((incumbent_dir / "fusion" / "ablation.json").read_text(encoding="utf-8"))
    inc_cost = ablation["results"]["incumbent"]["report"]["cost"]
    return {
        "schema": "mao.reports.w7.pareto/1.0.0",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "requirement": "RULE-PARETO + P2-12-REQ-W5-1 (incumbent re-measured on the verified replay)",
        "selected_fusion": {k: payload[k] for k in ("label", "identity", "lists_sha256")},
        "comparisons": comparisons,
        "cost_S1": {
            "P-INC fusion stage (production path on the replay, reranker never loaded, full set)": {
                "p50_ms": round(inc_cost["p50_latency_ms"], 1), "p95_ms": round(inc_cost["p95_latency_ms"], 1),
                "cpu_s_per_query": round(inc_cost["cpu_seconds_per_query"], 2),
                "peak_rss_mib": round(inc_cost["peak_rss_bytes"] / 2 ** 20, 1)},
            "P-INC end to end with bge-reranker-v2-m3 (44+16@1)": _percentiles([r["total_ms"] for r in rerank["queries"]]),
            "rerankers at top_n 20 on the promoted lists": {s: {k: v.get(k) for k in ("p50_ms", "p95_ms", "peak_rss_mib", "source")}
                                                           for s, v in probe["rerankers"].items()},
            "P-WD promoted end to end": "measured on the served path at P7 (reports/w7/promotion/request_path_reproduction.json)",
        },
        "components": {"P-INC": ["dense leg (Qdrant)", "rank_bm25 leg", "RRF", "NER", "graph traversal", "entity search",
                                 "boosts", "cross-encoder reranker", "MMR"],
                       "P-WD": ["one Qdrant hybrid query (dense + native sparse, DBSF)", "MMR"]},
        "known_bias": benchmark.known_bias,
    }


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("fusion", "score", "report", "pareto"))
    parser.add_argument("--spec", default=None)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check-against", type=Path, default=None)
    args = parser.parse_args(argv)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import torch

    torch.set_num_threads(args.threads)

    if args.mode == "fusion":
        report = run_fusion_stage(args)
        selected = report.pop("_selected_payload")
        out = args.out or args.dir / "fusion_stage.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        if args.out is None:
            (args.dir / "selected_lists.json").write_text(json.dumps(selected, sort_keys=True) + "\n",
                                                          encoding="utf-8", newline="\n")
        print(json.dumps({k: report[k] for k in ("w6_reproduction", "selected_fusion")}, indent=1))
        print("RULE-FUSION", report["rule_fusion"]["S_wd"], "substitutes:", report["rule_fusion"]["substitutes_for_native"])
        print("RULE-CHUNK", report["rule_chunk"]["S_ch"], "promote chunked:", report["rule_chunk"]["promote_chunked"])
        if args.check_against is not None:
            previous = {a["label"]: a["lists_sha256"] for a in json.loads(args.check_against.read_text(encoding="utf-8"))["arms"]}
            current = {a["label"]: a["lists_sha256"] for a in report["arms"]}
            differ = sorted(k for k in set(previous) | set(current) if previous.get(k) != current.get(k))
            print(f"check-against: {len(current) - len(differ)}/{len(current)} arms identical")
            return 1 if differ else 0
        return 0 if not report["w6_reproduction"]["different"] else 1

    if args.mode == "score":
        if args.spec is None:
            parser.error("score needs --spec")
        from scripts.run_rerank_benchmark import score_spec

        benchmark = load_benchmark(args.benchmark)
        subset = QuerySubset.stratified_id_prefix(benchmark, n_tuning=N_TUNING, n_held_out=N_HELD_OUT).restrict(benchmark)
        payload, lists = load_selected(args.dir)
        queries = {q.query_id: q.query for q in benchmark.queries}  # the reranker reads the user's query
        n = score_spec(args.spec, lists, rerank_plan(benchmark, subset, full=args.full), queries,
                       texts_for_selected(payload["identity"]), args.dir / "scores" / f"{args.spec}.jsonl",
                       batch_size=args.batch_size)
        print(f"{args.spec}: scored {n} new pairs")
        return 0

    if args.mode == "pareto":
        pareto = build_pareto(args, incumbent_dir=_REPO_ROOT / "reports" / "w7" / "incumbent")
        (args.dir / "pareto.json").write_text(json.dumps(pareto, indent=2, sort_keys=True) + chr(10), encoding="utf-8",
                                              newline=chr(10))
        for c in pareto["comparisons"]:
            print(f"{c['purpose'][:80]:<80s} {c['subset_id']:<28s} {c['verdict']}")
        print(json.dumps(pareto["cost_S1"], indent=1))
        return 0

    report = build_rerank_report(args)
    (args.dir / "rerank_stage.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                encoding="utf-8", newline="\n")
    print(json.dumps(report["decision"], indent=1))
    for c in report["comparisons"]:
        print(f"{c['purpose']:<60s} {c['subset_id']:<28s} {c['verdict']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
