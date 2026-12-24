"""The Wave-4 comparison protocol (R-55): paired, per query, held-out decides."""
from __future__ import annotations

import dataclasses
import json

import pytest

from mao.eval.benchmark_metrics import STAGE_CANDIDATE, STAGE_FUSION, evaluate_benchmark
from mao.eval.comparison import (
    BETTER,
    INCONCLUSIVE,
    INCUMBENT_SUBSET_ID,
    PROTOCOL_VERSION,
    WORSE,
    ComparisonError,
    compare,
    ranking_from_results,
)
from mao.eval.run_record import FULL_SET
from mao.rag.contracts import BM25_OKAPI, COSINE, ChunkerId, ChunkRef, ContractError, RetrievalResult
from tests.eval.test_run_record import _benchmark

FILLER = tuple(f"PMC9{i:06d}" for i in range(4))


def _report(benchmark, *, tuning_rank: int, held_out_rank: int, stage: str = STAGE_CANDIDATE):
    rankings = {}
    for query in benchmark.queries:
        relevant = query.qrels[0].doc_id
        rank = tuning_rank if query.split == "tuning" else held_out_rank
        ranking = list(FILLER)
        ranking.insert(rank - 1, relevant)
        rankings[query.query_id] = tuple(ranking)
    return evaluate_benchmark(benchmark, rankings, stage=stage)


@pytest.fixture()
def benchmark():
    return _benchmark(n_tuning=4, n_held_out=4)


def test_identical_runs_are_inconclusive_with_zero_deltas(benchmark) -> None:
    base = _report(benchmark, tuning_rank=3, held_out_rank=3)
    result = compare(base, base, subset_id=FULL_SET, baseline_label="inc", candidate_label="inc")
    assert result.verdict == INCONCLUSIVE
    assert all(d.mean_delta == 0.0 and d.n_tied == d.n for d in result.deltas)
    assert {d.split for d in result.deltas} == {"tuning", "held_out"}


def test_better_on_every_held_out_query_is_better(benchmark) -> None:
    base = _report(benchmark, tuning_rank=5, held_out_rank=5)
    cand = _report(benchmark, tuning_rank=1, held_out_rank=1)
    result = compare(base, cand, subset_id=FULL_SET, baseline_label="a", candidate_label="b")
    assert result.verdict == BETTER
    held = result.delta("held_out", "ndcg_at_10")
    assert held.ci_low > 0 and held.n_improved == held.n


def test_the_held_out_split_decides_not_tuning(benchmark) -> None:
    base = _report(benchmark, tuning_rank=5, held_out_rank=1)
    cand = _report(benchmark, tuning_rank=1, held_out_rank=5)
    assert compare(base, cand, subset_id=FULL_SET, baseline_label="a", candidate_label="b").verdict == WORSE
    tuning_only = _report(benchmark, tuning_rank=1, held_out_rank=1)
    base2 = _report(benchmark, tuning_rank=5, held_out_rank=1)
    assert compare(base2, tuning_only, subset_id=FULL_SET, baseline_label="a",
                   candidate_label="b").verdict == INCONCLUSIVE


def test_a_positive_mean_whose_interval_crosses_zero_is_inconclusive(benchmark) -> None:
    """One big win and three small losses: the mean rises, the evidence does not."""
    base = _report(benchmark, tuning_rank=3, held_out_rank=3)
    held = [q for q in benchmark.queries if q.split == "held_out"]
    rankings = {}
    for query in benchmark.queries:
        rank = 3
        if query.split == "held_out":
            rank = 1 if query is held[0] else 4
        ranking = list(FILLER)
        ranking.insert(rank - 1, query.qrels[0].doc_id)
        rankings[query.query_id] = tuple(ranking)
    cand = evaluate_benchmark(benchmark, rankings, stage=STAGE_CANDIDATE)
    result = compare(base, cand, subset_id=FULL_SET, baseline_label="a", candidate_label="b")
    ndcg = result.delta("held_out", "ndcg_at_10")
    assert ndcg.mean_delta > 0 and ndcg.ci_low <= 0
    assert ndcg.verdict == INCONCLUSIVE and result.verdict == INCONCLUSIVE


def test_the_protocol_is_deterministic_and_serialisable(benchmark) -> None:
    base = _report(benchmark, tuning_rank=5, held_out_rank=4)
    cand = _report(benchmark, tuning_rank=2, held_out_rank=1)
    one = compare(base, cand, subset_id=FULL_SET, baseline_label="a", candidate_label="b")
    two = compare(base, cand, subset_id=FULL_SET, baseline_label="a", candidate_label="b")
    assert one == two
    payload = json.loads(json.dumps(one.as_dict()))
    assert payload["protocol"] == PROTOCOL_VERSION
    assert payload["known_bias"] == benchmark.known_bias
    assert payload["deciding_split"] == "held_out"


def test_an_undeclared_subset_is_refused(benchmark) -> None:
    base = _report(benchmark, tuning_rank=3, held_out_rank=3)
    with pytest.raises(ComparisonError, match="subset"):
        compare(base, base, subset_id="first-10", baseline_label="a", candidate_label="b")
    incumbent_sized = _report(_benchmark(n_tuning=44, n_held_out=16), tuning_rank=3, held_out_rank=3)
    compare(incumbent_sized, incumbent_sized, subset_id=INCUMBENT_SUBSET_ID, baseline_label="a", candidate_label="b")


def test_a_prefix_label_is_checked_against_the_split_sizes_it_declares(benchmark) -> None:
    """G4-4: a 4-query held-out split labelled 44+16 used to be compared (and could read BETTER)."""
    base = _report(benchmark, tuning_rank=5, held_out_rank=5)
    cand = _report(benchmark, tuning_rank=1, held_out_rank=1)
    with pytest.raises(ComparisonError, match="declares 44"):
        compare(base, cand, subset_id=INCUMBENT_SUBSET_ID, baseline_label="a", candidate_label="b")


def test_a_given_subset_is_checked_query_by_query(benchmark) -> None:
    from mao.eval.run_record import QuerySubset

    whole = QuerySubset.whole_set(benchmark)
    base = _report(benchmark, tuning_rank=3, held_out_rank=3)
    compare(base, base, subset_id=FULL_SET, baseline_label="a", candidate_label="b", subset=whole)
    partial = _report(_benchmark(n_tuning=4, n_held_out=1), tuning_rank=3, held_out_rank=3)
    with pytest.raises(ComparisonError, match="differ"):
        compare(partial, partial, subset_id=FULL_SET, baseline_label="a", candidate_label="b", subset=whole)
    prefix = QuerySubset.stratified_id_prefix(benchmark, n_tuning=2, n_held_out=2)
    with pytest.raises(ComparisonError, match="comparison claims"):
        compare(base, base, subset_id=FULL_SET, baseline_label="a", candidate_label="b", subset=prefix)


def test_different_benchmarks_or_stages_are_refused(benchmark) -> None:
    base = _report(benchmark, tuning_rank=3, held_out_rank=3)
    other = dataclasses.replace(base, benchmark_fingerprint="0" * 64)
    with pytest.raises(ComparisonError, match="benchmark"):
        compare(base, other, subset_id=FULL_SET, baseline_label="a", candidate_label="b")
    fusion = _report(benchmark, tuning_rank=3, held_out_rank=3, stage=STAGE_FUSION)
    with pytest.raises(ComparisonError, match="stage"):
        compare(base, fusion, subset_id=FULL_SET, baseline_label="a", candidate_label="b")


def test_different_query_sets_are_refused(benchmark) -> None:
    base = _report(benchmark, tuning_rank=3, held_out_rank=3)
    smaller = _report(_benchmark(n_tuning=3, n_held_out=4), tuning_rank=3, held_out_rank=3)
    smaller = dataclasses.replace(smaller, benchmark_fingerprint=base.benchmark_fingerprint)
    with pytest.raises(ComparisonError, match="same queries"):
        compare(base, smaller, subset_id=FULL_SET, baseline_label="a", candidate_label="b")


def test_a_run_without_a_held_out_split_cannot_be_compared(benchmark) -> None:
    base = _report(benchmark, tuning_rank=3, held_out_rank=3)
    no_held = dataclasses.replace(base, splits=tuple(s for s in base.splits if s.split != "held_out"))
    with pytest.raises(ComparisonError, match="held_out"):
        compare(no_held, no_held, subset_id=FULL_SET, baseline_label="a", candidate_label="b")


# --- C3 conformance of a leg's output ---------------------------------------------------


def _c2(doc: str, start: int) -> ChunkRef:
    return ChunkRef.create(doc_id=doc, doc_sha256="b" * 64, span=(start, start + 10),
                           chunker_id=ChunkerId.of("fixed-words", "1.0.0", size=10), doc_char_count=1000)


def _hits(*docs: str, scale: str = BM25_OKAPI) -> list[RetrievalResult]:
    return [
        RetrievalResult.for_chunk(_c2(doc, 10 * i), score=float(10 - i), score_scale=scale,
                                  retriever_id="sparse.bm25", rank=i + 1)
        for i, doc in enumerate(docs)
    ]


def test_a_c3_list_becomes_a_deduplicated_document_ranking() -> None:
    assert ranking_from_results(_hits("PMC1", "PMC2", "PMC1", "PMC3"), require_c2=True) == ("PMC1", "PMC2", "PMC3")


def test_non_c3_values_are_refused() -> None:
    with pytest.raises(ComparisonError, match="RetrievalResult"):
        ranking_from_results([{"doc_id": "PMC1"}])  # type: ignore[list-item]


def test_ranks_must_be_one_to_n_in_order() -> None:
    first, second = _hits("PMC1", "PMC2")
    swapped = [dataclasses.replace(first, rank=2), dataclasses.replace(second, rank=1)]  # scores still fall
    with pytest.raises(ComparisonError, match="carries ranks"):
        ranking_from_results(swapped)


def test_scores_must_not_rise_down_the_ranking() -> None:
    low, high = _hits("PMC1", "PMC2")
    rising = [dataclasses.replace(low, score=1.0), dataclasses.replace(high, score=5.0)]
    with pytest.raises(ComparisonError, match="score"):
        ranking_from_results(rising)


def test_mixed_scales_are_refused() -> None:
    cosine = RetrievalResult.for_chunk(_c2("PMC2", 0), score=0.5, score_scale=COSINE,
                                       retriever_id="dense.qdrant", rank=2)
    mixed = [_hits("PMC1")[0], cosine]
    with pytest.raises(ContractError):
        ranking_from_results(mixed)


def test_require_c2_refuses_a_transitional_id() -> None:
    legacy = RetrievalResult("0123456789ab", "PMC1", 3.0, BM25_OKAPI, "sparse.bm25", 1)
    with pytest.raises(ComparisonError, match="C2"):
        ranking_from_results([legacy], require_c2=True)
    assert ranking_from_results([legacy]) == ("PMC1",)
