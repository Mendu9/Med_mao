"""The §5.3 metrics — graded nDCG, containment, and the refusal to score nothing.

Three properties carry this file.

**nDCG must read the grades.** A set that grades 0-3 and then scores as if it
were binary has thrown away the reason §5.2 required grading. The test that
proves it swaps a grade-3 and a grade-1 document and nothing else: under a
binarisation the two orderings are identical, so if that test passes the
binarisation is gone.

**Nothing returns 0.0 for "we never judged this".** Every entry point is checked
for the raise. This is audit B3 at the level below the route.

**Chunk-level judgments are derived, not recorded.** C5 judges documents so
re-chunking cannot invalidate the ground truth; a chunk inherits its document's
grade because C2 guarantees its span lies inside that document. The containment
check is exercised against a span that does not, which is the case that would
turn an impossible chunk into apparent evidence.
"""
from __future__ import annotations

import logging
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import pytest

from mao.eval.benchmark_contract import (
    PROVENANCE_CORPUS_DERIVATION,
    SPLIT_HELD_OUT,
    SPLIT_TUNING,
    BenchmarkQuery,
    BenchmarkSet,
    MissingGroundTruthError,
    query_id_for,
)
from mao.eval.benchmark_metrics import (
    BOOTSTRAP_SEED,
    NDCG_K,
    PRIMARY_METRICS,
    SECONDARY_METRICS,
    STAGE_FUSION,
    STAGE_RERANK,
    MetricError,
    average_precision,
    bootstrap_ci,
    chunk_grades_by_containment,
    dcg,
    deduplicate_ranking,
    document_ranking_from_chunks,
    evaluate_benchmark,
    ndcg_at_k,
    per_query_deltas,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    score_query,
    seed_for_metric,
    summarise,
)
from mao.rag.contracts import ChunkerId, ChunkRef

REPO_ROOT = Path(__file__).resolve().parents[2]

GEN = "test.generator/1.0.0"
CHUNKER = ChunkerId.of("test-chunker", "1.0.0")
DOC_SHA = "a" * 64


def a_query(seed: str, grades: dict[str, int], *, domain: str = "stroke") -> BenchmarkQuery:
    return BenchmarkQuery.create(
        query_id=query_id_for(GEN, seed), query=f"query {seed}", qrels=grades, domain=domain
    )


class TestThePublicSurface:
    def test_every_exported_name_exists(self) -> None:
        """Review finding F5: `grades_for` was exported and referenced nowhere.
        00_RULES — "Do not preserve dead functionality solely because it
        exists." A stale `__all__` entry is how a name outlives its last caller
        without anyone noticing."""
        import mao.eval.benchmark_metrics as module

        missing = [name for name in module.__all__ if not hasattr(module, name)]
        assert missing == []

    def test_the_removed_alias_is_gone(self) -> None:
        import mao.eval.benchmark_metrics as module

        assert not hasattr(module, "grades_for")
        assert "grades_for" not in module.__all__


class TestNdcgUsesTheGrades:
    GRADES: ClassVar[dict[str, int]] = {"PMC_HIGH": 3, "PMC_LOW": 1}

    def test_a_grade_three_above_a_grade_one_beats_the_reverse(self) -> None:
        """The test the brief names. Under any binarisation these two rankings
        hold the same relevant documents in the same positions and score
        identically; they differ only in which grade sits first."""
        better = ndcg_at_k(["PMC_HIGH", "PMC_LOW"], self.GRADES)
        worse = ndcg_at_k(["PMC_LOW", "PMC_HIGH"], self.GRADES)
        assert better > worse
        assert better == pytest.approx(1.0)

    def test_the_gain_is_exponential_in_the_grade(self) -> None:
        """2**g - 1: grade 3 is worth 7, grade 2 is worth 3, grade 1 is worth 1.
        A linear gain would make a grade-3 hit worth only three grade-1 hits."""
        grades = {"PMC3": 3, "PMC2": 2, "PMC1": 1}
        ideal = 7.0 + 3.0 / math.log2(3) + 1.0 / 2.0
        assert dcg([7.0, 3.0, 1.0]) == pytest.approx(ideal)
        assert ndcg_at_k(["PMC3", "PMC2", "PMC1"], grades) == pytest.approx(1.0)

    def test_a_query_with_fewer_relevant_documents_than_k_can_still_reach_one(self) -> None:
        assert ndcg_at_k(["PMC_HIGH", "PMC_LOW"], self.GRADES, k=NDCG_K) == pytest.approx(1.0)

    def test_an_unjudged_document_contributes_no_gain(self) -> None:
        with_noise = ndcg_at_k(["PMC_NOISE", "PMC_HIGH", "PMC_LOW"], self.GRADES)
        assert with_noise < 1.0

    def test_grade_zero_judgments_do_not_enter_the_ideal_ranking(self) -> None:
        grades = {"PMC_HIGH": 3, "PMC_ZERO": 0}
        assert ndcg_at_k(["PMC_HIGH"], grades) == pytest.approx(1.0)

    def test_a_cutoff_below_one_is_refused(self) -> None:
        for bad in (0, -1):
            with pytest.raises(MetricError, match="at least 1"):
                ndcg_at_k(["PMC_HIGH"], self.GRADES, k=bad)


class TestNothingScoresZeroForUnjudged:
    RANKING: ClassVar[list[str]] = ["PMC1", "PMC2", "PMC3"]

    @pytest.mark.parametrize(
        "call",
        [
            lambda grades: ndcg_at_k(TestNothingScoresZeroForUnjudged.RANKING, grades),
            lambda grades: recall_at_k(TestNothingScoresZeroForUnjudged.RANKING, grades),
            lambda grades: precision_at_k(TestNothingScoresZeroForUnjudged.RANKING, grades),
            lambda grades: reciprocal_rank_at_k(TestNothingScoresZeroForUnjudged.RANKING, grades),
            lambda grades: average_precision(TestNothingScoresZeroForUnjudged.RANKING, grades),
            lambda grades: score_query(TestNothingScoresZeroForUnjudged.RANKING, grades),
        ],
        ids=["ndcg", "recall", "precision", "rr", "ap", "score_query"],
    )
    def test_empty_judgments_raise(self, call) -> None:
        """Matched on the message the *empty-qrels* guard produces.

        Found weak by mutation: with that guard removed, the all-grade-0 guard
        one line below it fires for an empty mapping too (``any([])`` is False),
        so a bare `pytest.raises` passed while the check under test was gone.
        """
        with pytest.raises(MissingGroundTruthError, match="no relevance judgments"):
            call({})

    @pytest.mark.parametrize(
        "call",
        [
            lambda grades: ndcg_at_k(TestNothingScoresZeroForUnjudged.RANKING, grades),
            lambda grades: recall_at_k(TestNothingScoresZeroForUnjudged.RANKING, grades),
            lambda grades: score_query(TestNothingScoresZeroForUnjudged.RANKING, grades),
        ],
        ids=["ndcg", "recall", "score_query"],
    )
    def test_judgments_that_are_all_grade_zero_raise(self, call) -> None:
        """Matched on the message the *all-grade-0* guard produces.

        Found weak by mutation: nDCG's zero-ideal fallback and recall's empty
        relevant-set check both raise the same class further down, so a bare
        `pytest.raises` could not tell whether the front gate was still there.
        """
        with pytest.raises(MissingGroundTruthError, match="every judgment for this query is grade 0"):
            call({"PMC1": 0, "PMC2": 0})

    @pytest.mark.parametrize(
        "call",
        [
            lambda g: recall_at_k(TestNothingScoresZeroForUnjudged.RANKING, g, min_grade=3),
            lambda g: precision_at_k(TestNothingScoresZeroForUnjudged.RANKING, g, min_grade=3),
            lambda g: reciprocal_rank_at_k(
                TestNothingScoresZeroForUnjudged.RANKING, g, min_grade=3
            ),
            lambda g: average_precision(
                TestNothingScoresZeroForUnjudged.RANKING, g, min_grade=3
            ),
        ],
        ids=["recall", "precision", "rr", "ap"],
    )
    def test_a_threshold_above_every_grade_raises_rather_than_returning_zero(self, call) -> None:
        """Asking for P@10 of grade-3 documents in a set that has none is a
        question with no answer, not an answer of zero.

        Review finding F3: `precision_at_k` and `reciprocal_rank_at_k` returned
        0.0 here while `recall_at_k` and `average_precision` raised — a residual
        B3 shape inside the very module that exists to remove it. All four now
        route through one helper, so they cannot drift apart again.
        """
        with pytest.raises(MissingGroundTruthError, match="at or above grade 3"):
            call({"PMC1": 1, "PMC2": 2})

    def test_a_genuine_miss_still_scores_zero(self) -> None:
        """The distinction only means something if a real failure is still a
        zero. Judged, retrieved nothing relevant: 0.0, not an exception."""
        assert recall_at_k(["PMC_X"], {"PMC1": 3}) == 0.0
        assert ndcg_at_k(["PMC_X"], {"PMC1": 3}) == 0.0
        assert reciprocal_rank_at_k(["PMC_X"], {"PMC1": 3}) == 0.0


class TestTheOtherMetrics:
    GRADES: ClassVar[dict[str, int]] = {"PMC1": 3, "PMC2": 1, "PMC3": 2}

    def test_recall_counts_distinct_relevant_documents(self) -> None:
        assert recall_at_k(["PMC1", "PMC2"], self.GRADES, k=10) == pytest.approx(2 / 3)

    def test_recall_honours_its_grade_threshold(self) -> None:
        assert recall_at_k(["PMC1", "PMC2"], self.GRADES, k=10, min_grade=2) == pytest.approx(0.5)

    def test_precision_divides_by_k_not_by_what_was_returned(self) -> None:
        """A system that returns three documents and gets two right has not
        achieved P@10 of 0.67."""
        assert precision_at_k(["PMC1", "PMC3", "PMC_X"], self.GRADES, k=10) == pytest.approx(0.2)

    def test_reciprocal_rank_is_one_over_the_first_hit(self) -> None:
        assert reciprocal_rank_at_k(["PMC_X", "PMC1"], self.GRADES) == pytest.approx(0.5)

    def test_average_precision_rewards_early_hits(self) -> None:
        early = average_precision(["PMC1", "PMC3", "PMC2"], self.GRADES)
        late = average_precision(["PMC_X", "PMC_Y", "PMC1", "PMC3", "PMC2"], self.GRADES)
        assert early > late
        assert early == pytest.approx(1.0)

    def test_a_repeated_document_cannot_inflate_a_score(self) -> None:
        """Chunk-level retrieval returns the same document more than once
        whenever two of its chunks rank; without deduplication that is free
        precision."""
        assert deduplicate_ranking(["PMC1", "PMC1", "PMC2"]) == ("PMC1", "PMC2")
        inflated = precision_at_k(["PMC1", "PMC1", "PMC1"], self.GRADES, k=3)
        assert inflated == pytest.approx(1 / 3)

    def test_the_document_ranking_keeps_the_best_rank_per_document(self) -> None:
        assert document_ranking_from_chunks(["PMC2", "PMC1", "PMC2"]) == ("PMC2", "PMC1")

    def test_score_query_reports_every_declared_metric(self) -> None:
        metrics = score_query(["PMC1"], self.GRADES)
        assert set(metrics) == set(PRIMARY_METRICS) | set(SECONDARY_METRICS)


class TestContainment:
    """Chunk-level judgments derived from document-level ones."""

    def a_chunk(self, doc_id: str, span: tuple[int, int], *, doc_chars: int) -> ChunkRef:
        return ChunkRef.create(
            doc_id=doc_id,
            doc_sha256=DOC_SHA,
            span=span,
            chunker_id=CHUNKER,
            doc_char_count=doc_chars,
        )

    def test_a_chunk_inherits_the_grade_of_the_document_containing_it(self) -> None:
        chunk = self.a_chunk("PMC1", (0, 400), doc_chars=1000)
        derived = chunk_grades_by_containment(
            [chunk], {"PMC1": 3}, doc_char_counts={"PMC1": 1000}
        )
        assert derived[chunk.chunk_id] == 3

    def test_two_chunks_of_one_document_inherit_the_same_grade(self) -> None:
        """This is what makes the judgments survive re-chunking: the grade is a
        property of the document, so cutting it differently cannot change it."""
        first = self.a_chunk("PMC1", (0, 400), doc_chars=1000)
        second = self.a_chunk("PMC1", (400, 1000), doc_chars=1000)
        derived = chunk_grades_by_containment(
            [first, second], {"PMC1": 2}, doc_char_counts={"PMC1": 1000}
        )
        assert derived[first.chunk_id] == derived[second.chunk_id] == 2

    def test_a_chunk_of_an_unjudged_document_grades_zero(self) -> None:
        chunk = self.a_chunk("PMC_OTHER", (0, 50), doc_chars=100)
        derived = chunk_grades_by_containment(
            [chunk], {"PMC1": 3}, doc_char_counts={"PMC1": 1000}
        )
        assert derived[chunk.chunk_id] == 0

    def test_a_span_past_the_end_of_its_document_is_refused(self) -> None:
        """C2's `doc_char_count` requirement exists for exactly this arithmetic.
        A judgment derived from an impossible span is worse than a missing one,
        because it looks like evidence."""
        chunk = ChunkRef(
            chunk_id=self.a_chunk("PMC1", (0, 900), doc_chars=1000).chunk_id,
            doc_id="PMC1",
            doc_sha256=DOC_SHA,
            span=(0, 900),
            section=None,
            chunker_id=CHUNKER.encode(),
        )
        with pytest.raises(MetricError, match="not contained in the document"):
            chunk_grades_by_containment([chunk], {"PMC1": 3}, doc_char_counts={"PMC1": 500})

    def test_a_judged_document_with_no_length_supplied_is_refused(self) -> None:
        chunk = self.a_chunk("PMC1", (0, 400), doc_chars=1000)
        with pytest.raises(MetricError, match="char_count was not supplied"):
            chunk_grades_by_containment([chunk], {"PMC1": 3}, doc_char_counts={})

    def test_containment_over_empty_judgments_raises(self) -> None:
        chunk = self.a_chunk("PMC1", (0, 400), doc_chars=1000)
        with pytest.raises(MissingGroundTruthError, match="no relevance judgments"):
            chunk_grades_by_containment([chunk], {}, doc_char_counts={"PMC1": 1000})


class TestAggregation:
    def test_the_bootstrap_interval_is_deterministic(self) -> None:
        """An interval that moved between two runs of identical data would read
        as a change in the system."""
        values = [0.1 * n for n in range(30)]
        assert bootstrap_ci(values) == bootstrap_ci(values)

    def test_a_different_seed_gives_a_different_interval(self) -> None:
        values = [0.1 * n for n in range(30)]
        assert bootstrap_ci(values, seed=BOOTSTRAP_SEED + 1) != bootstrap_ci(values)

    def test_the_interval_brackets_the_mean(self) -> None:
        values = [0.2, 0.4, 0.6, 0.8, 0.5, 0.3, 0.7, 0.55, 0.45, 0.65]
        summary = summarise("ndcg_at_10", values)
        assert summary.ci_low <= summary.mean <= summary.ci_high
        assert summary.n == len(values)

    def test_two_metrics_in_one_report_draw_independent_resamples(self) -> None:
        """Review finding F4. Every interval used to share BOOTSTRAP_SEED, so
        every metric resampled the same query indices in the same order — two
        views of one draw, presented as two estimates."""
        values = [0.1 * n for n in range(30)]
        first = summarise("ndcg_at_10", values)
        second = summarise("recall_at_50", values)
        # Found weak by mutation: comparing the whole MetricSummary passed even
        # with one shared seed, because `name` differs either way. The INTERVALS
        # are what must differ — same data, same mean, different resamples.
        assert first.mean == second.mean
        assert (first.ci_low, first.ci_high) != (second.ci_low, second.ci_high)
        assert seed_for_metric("ndcg_at_10") != seed_for_metric("recall_at_50")

    def test_the_metric_seed_is_a_pure_function_of_the_name(self) -> None:
        """Independence must not cost reproducibility: the same metric name has
        to give the same interval on any machine, forever."""
        assert seed_for_metric("ndcg_at_10") == seed_for_metric("ndcg_at_10")
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                "from mao.eval.benchmark_metrics import seed_for_metric;"
                "print(seed_for_metric('ndcg_at_10'))",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONHASHSEED="5"),
            cwd=str(REPO_ROOT),
        )
        assert int(out.stdout.strip()) == seed_for_metric("ndcg_at_10")

    def test_a_single_query_gets_a_degenerate_interval_not_a_crash(self) -> None:
        assert bootstrap_ci([0.5]) == (0.5, 0.5)

    def test_summarising_zero_queries_is_refused(self) -> None:
        with pytest.raises(MetricError, match="zero queries"):
            summarise("ndcg_at_10", [])


def a_benchmark(n: int = 12) -> BenchmarkSet:
    queries = tuple(
        a_query(f"PMC{n:04d}", {f"PMC{n:04d}": 3, f"PMC{n + 1000:04d}": 1})
        for n in range(1, n + 1)
    )
    return BenchmarkSet(
        benchmark_id="test-benchmark",
        generator_version=GEN,
        corpus_revision="rev",
        provenance_branch=PROVENANCE_CORPUS_DERIVATION,
        known_bias="title queries share vocabulary with their own document and favour lexical retrieval",
        queries=queries,
    )


class TestTheReportShape:
    def test_the_splits_are_reported_separately(self) -> None:
        benchmark = a_benchmark(60)
        rankings = {query.query_id: list(query.grades()) for query in benchmark.queries}
        report = evaluate_benchmark(benchmark, rankings)
        names = {split.split for split in report.splits}
        assert names == {SPLIT_TUNING, SPLIT_HELD_OUT}
        tuning = {score.query_id for score in report.split(SPLIT_TUNING).per_query}
        held_out = {score.query_id for score in report.split(SPLIT_HELD_OUT).per_query}
        assert tuning & held_out == set()

    def test_the_report_carries_the_benchmark_fingerprint_and_its_bias(self) -> None:
        benchmark = a_benchmark(60)
        rankings = {query.query_id: list(query.grades()) for query in benchmark.queries}
        report = evaluate_benchmark(benchmark, rankings)
        assert report.benchmark_fingerprint == benchmark.fingerprint()
        assert report.known_bias == benchmark.known_bias
        assert report.index_manifest_checksum is None  # Task 7 / Task 9 fill this

    def test_a_query_the_run_did_not_answer_is_an_error_not_a_zero(self) -> None:
        """Scoring a missing run at zero flatters whichever configuration crashed
        the most."""
        benchmark = a_benchmark(60)
        rankings = {query.query_id: list(query.grades()) for query in benchmark.queries}
        rankings.pop(benchmark.queries[0].query_id)
        with pytest.raises(MetricError, match="no ranking"):
            evaluate_benchmark(benchmark, rankings)

    def test_an_undeclared_stage_is_refused(self) -> None:
        benchmark = a_benchmark(60)
        rankings = {query.query_id: list(query.grades()) for query in benchmark.queries}
        with pytest.raises(MetricError, match="stage"):
            evaluate_benchmark(benchmark, rankings, stage="guessing")

    def test_fusion_and_rerank_stages_are_reported_under_their_own_labels(self) -> None:
        """§5.3: Recall at the fusion stage is reported separately, because a
        reranker cannot recover a document fusion never returned."""
        benchmark = a_benchmark(60)
        rankings = {query.query_id: list(query.grades()) for query in benchmark.queries}
        fusion = evaluate_benchmark(benchmark, rankings, stage=STAGE_FUSION)
        rerank = evaluate_benchmark(benchmark, rankings, stage=STAGE_RERANK)
        assert fusion.stage == STAGE_FUSION
        assert rerank.stage == STAGE_RERANK
        assert all(split.stage == STAGE_FUSION for split in fusion.splits)

    def test_per_query_deltas_are_reported_beside_the_mean(self) -> None:
        benchmark = a_benchmark(60)
        good = {query.query_id: list(query.grades()) for query in benchmark.queries}
        bad = {query.query_id: ["PMC_MISS"] for query in benchmark.queries}
        left = evaluate_benchmark(benchmark, bad).split(SPLIT_TUNING)
        right = evaluate_benchmark(benchmark, good).split(SPLIT_TUNING)
        deltas = per_query_deltas(left, right, PRIMARY_METRICS[0])
        assert len(deltas) == len(left.per_query)
        assert all(delta > 0 for _, delta in deltas)

    def test_deltas_over_different_query_sets_are_refused(self) -> None:
        """Two runs over different query sets are not comparable, and quietly
        intersecting them hides that."""
        benchmark = a_benchmark(60)
        rankings = {query.query_id: list(query.grades()) for query in benchmark.queries}
        full = evaluate_benchmark(benchmark, rankings).split(SPLIT_TUNING)
        smaller = a_benchmark(40)
        partial = evaluate_benchmark(
            smaller, {q.query_id: list(q.grades()) for q in smaller.queries}
        ).split(SPLIT_TUNING)
        with pytest.raises(MetricError, match="same queries"):
            per_query_deltas(full, partial, PRIMARY_METRICS[0])

    def test_scoring_a_run_warns_about_the_derived_sets_bias(self, caplog) -> None:
        """Review finding F1, second half. A bake-off loads the set once and
        scores several configurations against it; the warning has to reach every
        scored run, not just the load."""
        benchmark = a_benchmark(60)
        rankings = {query.query_id: list(query.grades()) for query in benchmark.queries}
        with caplog.at_level(logging.WARNING, logger="mao.eval.benchmark_metrics"):
            evaluate_benchmark(benchmark, rankings)
        assert "favour lexical retrieval" in caplog.text

    def test_the_serialised_report_names_its_primary_metrics(self) -> None:
        benchmark = a_benchmark(60)
        rankings = {query.query_id: list(query.grades()) for query in benchmark.queries}
        payload = evaluate_benchmark(benchmark, rankings).as_dict()
        assert payload["primary"] == list(PRIMARY_METRICS)
        assert payload["secondary"] == list(SECONDARY_METRICS)
        assert payload["splits"][0]["per_query"], "per-query scores must survive serialisation"
