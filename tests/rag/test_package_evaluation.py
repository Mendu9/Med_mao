"""E7 (P2-12): the package-evaluation rules are the declared ones, and read tuning data only."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import pytest

from mao.eval.benchmark_metrics import STAGE_FUSION, evaluate_benchmark
from mao.eval.run_record import FULL_SET
from mao.rag.retrieval.fusion_config import DENSE, SPARSE, FusionConfig
from scripts import run_package_evaluation as pe
from scripts.run_fusion_benchmark import INCUMBENT, select as w6_select
from tests.eval.test_run_record import _benchmark

FILLER = tuple(f"PMC9{i:06d}" for i in range(60))


@dataclass
class _Arm:
    label: str
    config: FusionConfig
    reports: dict[str, Any]


def _ranked(benchmark, tuning_rank: int, held_out_rank: int, extra_hits: int = 0):
    rankings = {}
    for query in benchmark.queries:
        rank = tuning_rank if query.split == "tuning" else held_out_rank
        ranking = list(FILLER)
        ranking.insert(rank - 1, query.qrels[0].doc_id)
        rankings[query.query_id] = tuple(ranking)
    return {FULL_SET: evaluate_benchmark(benchmark, rankings, stage=STAGE_FUSION)}


@pytest.fixture()
def benchmark():
    return _benchmark(n_tuning=6, n_held_out=4)


def _arms(benchmark, held_out_ranks: dict[str, int]):
    configs = {
        "incumbent": INCUMBENT,
        "rrf|k30|w1:1|d100": FusionConfig(method="rrf", depth=100, weights={DENSE: 1.0, SPARSE: 1.0}, rrf_k=30),
        "minmax|w0.5:0.5|d100": FusionConfig(method="minmax", depth=100, weights={DENSE: 0.5, SPARSE: 0.5}),
        "zscore|w0.5:0.5|d50": FusionConfig(method="zscore", depth=50, weights={DENSE: 0.5, SPARSE: 0.5}),
    }
    tuning = {"incumbent": 3, "rrf|k30|w1:1|d100": 2, "minmax|w0.5:0.5|d100": 1, "zscore|w0.5:0.5|d50": 1}
    return [_Arm(label, config, _ranked(benchmark, tuning[label], held_out_ranks.get(label, 3)))
            for label, config in configs.items()]


def test_r12_with_the_incumbent_guard_is_the_w6_rule(benchmark) -> None:
    arms = _arms(benchmark, {})
    ours, record = pe.select_r12(arms, full_subset_id=FULL_SET,
                                 guard_ndcg=arms[0].reports[FULL_SET].split("tuning").mean_of("ndcg_at_10"))
    theirs, _ = w6_select(arms, full_subset_id=FULL_SET)
    assert ours.label == theirs.label
    assert record["split_read"] == "tuning"


def test_held_out_results_cannot_change_a_selection(benchmark) -> None:
    guard = 0.0
    first, _ = pe.select_r12(_arms(benchmark, {}), full_subset_id=FULL_SET, guard_ndcg=guard)
    flipped, _ = pe.select_r12(_arms(benchmark, {first.label: 50, "incumbent": 1}), full_subset_id=FULL_SET,
                               guard_ndcg=guard)
    assert first.label == flipped.label


def test_ties_go_to_higher_ndcg_then_family_before_depth(benchmark) -> None:
    """Every arm finds its document within 50, so all tie on Recall@50; nDCG and family then decide."""
    chosen, record = pe.select_r12(_arms(benchmark, {}), full_subset_id=FULL_SET, guard_ndcg=0.0)
    assert len(record["tied_within_0.002"]) == 4
    assert chosen.label == "minmax|w0.5:0.5|d100"  # rank-1 arms tie on nDCG; minmax < zscore precedes depth


def test_a_guard_nothing_meets_is_refused(benchmark) -> None:
    with pytest.raises(ValueError, match="guard"):
        pe.select_r12(_arms(benchmark, {}), full_subset_id=FULL_SET, guard_ndcg=2.0)


def _comparison(ndcg: str, recall: str) -> dict[str, Any]:
    return {"deltas": [{"split": "held_out", "metric": "ndcg_at_10", "verdict": ndcg},
                       {"split": "held_out", "metric": "recall_at_50", "verdict": recall},
                       {"split": "tuning", "metric": "ndcg_at_10", "verdict": "worse"}]}


@pytest.mark.parametrize("ndcg, recall, not_worse, better", [
    ("inconclusive", "inconclusive", True, False),
    ("better", "inconclusive", True, True),
    ("better", "worse", False, False),
    ("worse", "better", False, False),
])
def test_the_rule_predicates_read_held_out_primary_metrics_only(ndcg, recall, not_worse, better) -> None:
    comparison = _comparison(ndcg, recall)
    assert pe.not_worse(comparison) is not_worse
    assert pe.better_and_not_worse(comparison) is better


def test_the_declared_section_aware_grid() -> None:
    arms = pe.section_aware_grid("section-aware@1.0.0/x", "e" * 64, "rank_bm25")
    assert len(arms) == 2 * 3 + 2 * 3 * 3
    assert {c.method for _, c in arms} == {"rrf", "minmax", "zscore"}
    assert {c.depth for _, c in arms} == set(pe.CH_DEPTHS)
    assert all(label.startswith("ch|") and c.chunker_id == "section-aware@1.0.0/x" for label, c in arms)


class TestRerankDecision:
    LATENCY: ClassVar[dict[str, float]] = {"fallback@20": 0.0, "minilm@20": 900.0, "ettin@20": 1200.0}

    def test_the_fallback_wins_when_it_is_within_the_band(self) -> None:
        d = pe.decide_reranker({"fallback@20": 0.70, "minilm@20": 0.705, "ettin@20": 0.709}, self.LATENCY, {}, {})
        assert d["selected"] == d["promoted"] == "fallback@20"

    def test_a_reranker_selected_by_the_band_still_needs_a_held_out_better_and_a_licence(self) -> None:
        tuning = {"fallback@20": 0.60, "minilm@20": 0.70, "ettin@20": 0.71}
        inconclusive = {"ettin": _comparison("inconclusive", "inconclusive"),
                        "minilm": _comparison("inconclusive", "inconclusive")}
        d = pe.decide_reranker(tuning, self.LATENCY, inconclusive, {"minilm": True, "ettin": True})
        assert d["selected"] == "minilm@20" and d["promoted"] == "fallback@20"
        better = {"minilm": _comparison("better", "inconclusive")}
        assert pe.decide_reranker(tuning, self.LATENCY, better, {"minilm": True})["promoted"] == "minilm@20"
        assert pe.decide_reranker(tuning, self.LATENCY, better, {"minilm": False})["promoted"] == "fallback@20"
