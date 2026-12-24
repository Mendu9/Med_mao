"""Declared regression-history points: WHERE each incumbent number lives, never the number itself.

Each entry names an arena, stage, the incumbent's label, the benchmark it was measured on, the metric
and a selector into a pinned source. The importer resolves the selector (unique matches only) and
stores the value with its concrete JSON pointer; a selector that does not resolve is reported as
unresolved. Numbers from different benchmarks (title-derived benchmark_v1 vs the independent W7-S1
set) sit in one arena's history but are never compared with each other.
"""
from __future__ import annotations

from typing import Any

BV1 = "benchmark_v1 44+16@1 held_out (title-derived; lexical bias)"
BV1_FULL = "benchmark_v1 full held_out n=157 (title-derived; lexical bias)"
W7S1 = "w7s1-evalset@1.0.0 held_out (independent; document level)"

HO = {"split": "held_out"}


def _delta(metric: str) -> dict[str, str]:
    return {"split": "held_out", "metric": metric}


def _points() -> list[dict[str, Any]]:
    pts: list[dict[str, Any]] = []
    for metric in ("ndcg_at_10", "recall_at_50"):
        pts += [
            {"arena": "retrieval", "stage": "baseline", "incumbent": "P-INC (RRF k60 1:1 d20, graph, boosts)",
             "benchmark": BV1, "metric": metric, "source": "reports/baseline.json",
             "select": ["stages", "fusion", "splits", HO, "metrics", {"metric": metric}, "mean"]},
            {"arena": "retrieval", "stage": "W4", "incumbent": "P-INC (W4 re-measure)", "benchmark": BV1,
             "metric": metric, "source": "reports/w4/graph/ablation/ablation.json",
             "select": ["comparisons", {"baseline": "incumbent", "candidate": "no_graph"}, "deltas", _delta(metric),
                        "baseline_mean"]},
            {"arena": "retrieval", "stage": "W6", "incumbent": "P-INC (W6 re-measure)", "benchmark": BV1,
             "metric": metric, "source": "reports/w6/fusion/fusion_benchmark.json",
             "select": ["comparisons", {"baseline": "incumbent", "candidate": "native_dbsf|w1:1|d100",
                                        "subset_id": "sorted-id-prefix/44+16@1"}, "deltas", _delta(metric),
                        "baseline_mean"]},
            {"arena": "retrieval", "stage": "W7", "incumbent": "mao-retrieval@1.0.0 (P-WD, promoted)",
             "benchmark": BV1, "metric": metric, "source": "reports/w7/eval/pareto.json",
             "select": ["comparisons", {"baseline": "P-INC@replay", "subset_id": "sorted-id-prefix/44+16@1"},
                        "deltas", _delta(metric), "candidate_mean"]},
            {"arena": "fusion", "stage": "W6", "incumbent": "RRF k60 1:1 depth 20 (served)", "benchmark": BV1_FULL,
             "metric": metric, "source": "reports/w6/fusion/fusion_benchmark.json",
             "select": ["comparisons", {"baseline": "incumbent", "candidate": "native_dbsf|w1:1|d100",
                                        "subset_id": "full"}, "deltas", _delta(metric), "baseline_mean"]},
            {"arena": "fusion", "stage": "W7", "incumbent": "native DBSF depth 100 (mao-retrieval@1.0.0)",
             "benchmark": BV1_FULL, "metric": metric, "source": "reports/w7/eval/pareto.json",
             "select": ["comparisons", {"baseline": "P-INC@replay", "subset_id": "full"}, "deltas", _delta(metric),
                        "candidate_mean"]},
            {"arena": "sparse", "stage": "W4", "incumbent": "rank_bm25 BM25Okapi (lowercase-whitespace)",
             "benchmark": BV1, "metric": metric, "source": "reports/w4/sparse/sparse_benchmark.json",
             "select": ["headline", {"arm_id": "incumbent", "subset_id": "sorted-id-prefix/44+16@1"},
                        f"held_out.{metric}"]},
            {"arena": "embeddings", "stage": "W5", "incumbent": "pubmedbert-base | whole-document",
             "benchmark": BV1, "metric": metric, "source": "reports/w5/dense/dense_benchmark.json",
             "select": ["headline", {"cell": "pubmedbert-base|whole-document", "subset_id":
                                     "sorted-id-prefix/44+16@1"}, f"held_out.{metric}"]},
            {"arena": "chunking", "stage": "W4", "incumbent": "whole-document@1.0.0", "benchmark": BV1,
             "metric": metric, "source": "reports/w4/chunking/chunking_benchmark.json",
             "select": ["headline", {"chunker": "whole-document", "subset_id": "sorted-id-prefix/44+16@1"},
                        f"held_out.{metric}"]},
            {"arena": "reranking", "stage": "baseline", "incumbent": "bge-reranker-v2-m3 (served, rerank stage)",
             "benchmark": BV1, "metric": metric, "source": "reports/baseline.json",
             "select": ["stages", "rerank", "splits", HO, "metrics", {"metric": metric}, "mean"]},
            {"arena": "reranking", "stage": "W6", "incumbent": "bge-reranker-v2-m3 @20", "benchmark": BV1,
             "metric": metric, "source": "reports/w6/rerank/rerank_benchmark.json",
             "select": ["comparisons", {"baseline": "bge-reranker-v2-m3@20", "candidate": "fallback@10"}, "deltas",
                        _delta(metric), "baseline_mean"]},
            {"arena": "reranking", "stage": "W7", "incumbent": "no reranker (fallback@20; mao-retrieval@1.0.0)",
             "benchmark": BV1, "metric": metric, "source": "reports/w7/eval/rerank_stage.json",
             "select": ["comparisons", {"baseline": "fallback@20", "candidate": "bge-reranker-v2-m3@20"}, "deltas",
                        _delta(metric), "baseline_mean"]},
        ]
    for metric in ("ndcg_at_10", "hop_recall_at_10", "multihop_success_at_10", "recall_at_50"):
        pts.append({"arena": "retrieval", "stage": "W7-S1", "incumbent": "mao-retrieval@1.0.0 (arm A, frozen control)",
                    "benchmark": W7S1, "metric": metric, "source": "reports/w7/promotion/retrieval_decision_matrix.json",
                    "select": ["rows", {"component": "A - frozen control"}, "metrics_held_out", metric]})
        pts.append({"arena": "graph", "stage": "W7-S1", "incumbent": "no graph (arm A)", "benchmark": W7S1,
                    "metric": metric, "source": "reports/w7s1/ablation/ablation_scores.json",
                    "select": ["summary", "A", "held_out", metric]})
        pts.append({"arena": "ontology", "stage": "W7-S1", "incumbent": "no ontology normalisation / linking (arm A)",
                    "benchmark": W7S1, "metric": metric, "source": "reports/w7s1/ablation/ablation_scores.json",
                    "select": ["summary", "A", "held_out", metric]})
    for metric in ("ndcg_at_10", "hop_recall_at_10", "mrr_at_10"):
        pts.append({"arena": "reranking", "stage": "W7-S1", "incumbent": "no reranker (arm A)", "benchmark": W7S1,
                    "metric": metric, "source": "reports/w7s1/rerank/rerank_diagnostic.json",
                    "select": ["held_out", metric, "base"]})
    pts.append({"arena": "graph", "stage": "W4", "incumbent": "legacy graph expansion (incumbent pipeline)",
                "benchmark": BV1, "metric": "ndcg_at_10", "source": "reports/w4/graph/ablation/ablation.json",
                "select": ["comparisons", {"baseline": "incumbent", "candidate": "no_graph"}, "deltas",
                           _delta("ndcg_at_10"), "baseline_mean"]})
    for metric, direction in (("false_sufficient_rate", "lower"), ("fallback_rate", "lower")):
        pts.append({"arena": "sufficiency", "stage": "W7-S1",
                    "incumbent": "always-fallback (PROMOTED_POLICY None, owner decision S1-E1)",
                    "benchmark": W7S1, "metric": metric, "direction": direction,
                    "source": "reports/w7s1/sufficiency/calibration.json",
                    "select": ["held_out", "always_fallback", metric]})
    return pts


HISTORY_SPEC: tuple[dict[str, Any], ...] = tuple(_points())

__all__ = ["HISTORY_SPEC"]
