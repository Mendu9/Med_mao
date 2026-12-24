"""The comparison protocol every Wave-4+ CHALLENGE measurement is judged by (R-55).

Settled before the first challenge measurement, as R-55 requires, because a
protocol chosen after seeing the numbers is a way of choosing the numbers. It
answers one question — *is the candidate better than the baseline on this
benchmark?* — and it answers it only when that question is well posed:

* **Paired, per query.** Both runs must have scored exactly the same queries
  against the same benchmark fingerprint at the same stage. The comparison is
  over per-query differences (:func:`mao.eval.benchmark_metrics.per_query_deltas`),
  never over two independently averaged means.
* **A declared subset only.** Either the incumbent's
  ``sorted-id-prefix/44+16@1`` (:data:`INCUMBENT_SUBSET_ID`) or the full set.
  A run on any other subset asserts rather than compares (R-55).
* **Held-out decides.** Tuning and held-out are reported separately and never
  pooled. The verdict is read from the held-out split's primary metrics only;
  the tuning split is where a candidate may have been tuned, so it can inform
  but never decide.
* **An interval, not a mean.** The held-out verdict on a metric is BETTER only
  when the seeded paired-bootstrap interval of the mean per-query delta lies
  wholly above zero, WORSE only when wholly below, otherwise INCONCLUSIVE. With
  n=16 held-out queries only large effects are distinguishable — which is the
  honest statement of what 16 queries can show.
* **The bias travels.** ``known_bias`` is copied onto every comparison, so a
  lexical win on a title-derived set is never read without its caveat.

:func:`ranking_from_results` is the other half: the check that a leg's output
is C3 (:class:`~mao.rag.contracts.RetrievalResult`) before it is turned into
the document ranking the metrics score.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from mao.eval.benchmark_contract import SPLIT_HELD_OUT, SPLIT_TUNING
from mao.eval.benchmark_metrics import (
    PRIMARY_METRICS,
    SECONDARY_METRICS,
    BenchmarkReport,
    MetricError,
    SplitReport,
    bootstrap_ci,
    document_ranking_from_chunks,
    per_query_deltas,
    seed_for_metric,
)
from mao.eval.run_record import FULL_SET, QuerySubset
from mao.rag.contracts import RANK_BASE, RetrievalResult, require_comparable_scores

PROTOCOL_VERSION = "mao.eval.comparison/1.0.0"

#: The incumbent's measured subset (reports/baseline.json). R-55: a wave that
#: claims to beat the incumbent measures this, or the full set.
INCUMBENT_SUBSET_ID = "sorted-id-prefix/44+16@1"
DECLARED_SUBSETS: frozenset[str] = frozenset({INCUMBENT_SUBSET_ID, FULL_SET})

DECIDING_SPLIT = SPLIT_HELD_OUT

BETTER = "better"
WORSE = "worse"
INCONCLUSIVE = "inconclusive"


class ComparisonError(ValueError):
    """Two runs cannot be compared under the protocol, or a leg's output is not C3."""


@dataclass(frozen=True)
class MetricDelta:
    """One metric on one split: candidate minus baseline, per query, then summarised."""

    metric: str
    split: str
    n: int
    baseline_mean: float
    candidate_mean: float
    mean_delta: float
    ci_low: float
    ci_high: float
    n_improved: int
    n_worse: int
    n_tied: int

    @property
    def verdict(self) -> str:
        if self.ci_low > 0.0:
            return BETTER
        if self.ci_high < 0.0:
            return WORSE
        return INCONCLUSIVE

    def as_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "split": self.split,
            "n": self.n,
            "baseline_mean": self.baseline_mean,
            "candidate_mean": self.candidate_mean,
            "mean_delta": self.mean_delta,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_improved": self.n_improved,
            "n_worse": self.n_worse,
            "n_tied": self.n_tied,
            "verdict": self.verdict,
        }


@dataclass(frozen=True)
class Comparison:
    """A candidate against a baseline under :data:`PROTOCOL_VERSION`."""

    benchmark_id: str
    benchmark_fingerprint: str
    subset_id: str
    stage: str
    baseline_label: str
    candidate_label: str
    known_bias: str
    deltas: tuple[MetricDelta, ...]

    @property
    def verdict(self) -> str:
        """Held-out primary metrics only: WORSE if any is worse, BETTER if one is and none is worse."""
        deciding = [d.verdict for d in self.deltas if d.split == DECIDING_SPLIT and d.metric in PRIMARY_METRICS]
        if WORSE in deciding:
            return WORSE
        if BETTER in deciding:
            return BETTER
        return INCONCLUSIVE

    def delta(self, split: str, metric: str) -> MetricDelta:
        for delta in self.deltas:
            if delta.split == split and delta.metric == metric:
                return delta
        raise ComparisonError(f"no delta for {metric!r} on {split!r}")

    def as_dict(self) -> dict[str, object]:
        return {
            "protocol": PROTOCOL_VERSION,
            "benchmark_id": self.benchmark_id,
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "subset_id": self.subset_id,
            "stage": self.stage,
            "baseline": self.baseline_label,
            "candidate": self.candidate_label,
            "deciding_split": DECIDING_SPLIT,
            "deciding_metrics": list(PRIMARY_METRICS),
            "verdict": self.verdict,
            "known_bias": self.known_bias,
            "deltas": [delta.as_dict() for delta in self.deltas],
        }


def _split(report: BenchmarkReport, name: str, label: str) -> SplitReport:
    try:
        return report.split(name)
    except MetricError as exc:
        raise ComparisonError(
            f"{label} has no {name!r} split; the protocol needs both, and the held_out split "
            "is the one that decides"
        ) from exc


def _delta(baseline: SplitReport, candidate: SplitReport, metric: str) -> MetricDelta:
    try:
        pairs = per_query_deltas(baseline, candidate, metric)
    except MetricError as exc:
        raise ComparisonError(f"the two runs did not score the same queries: {exc}") from exc
    values = [delta for _, delta in pairs]
    low, high = bootstrap_ci(values, seed=seed_for_metric(f"paired:{baseline.split}:{metric}"))
    n = len(values)
    return MetricDelta(
        metric=metric,
        split=baseline.split,
        n=n,
        baseline_mean=baseline.mean_of(metric),
        candidate_mean=candidate.mean_of(metric),
        mean_delta=sum(values) / n,
        ci_low=low,
        ci_high=high,
        n_improved=sum(1 for v in values if v > 0.0),
        n_worse=sum(1 for v in values if v < 0.0),
        n_tied=sum(1 for v in values if v == 0.0),
    )


_PREFIX_LABEL_RE = re.compile(r"\Asorted-id-prefix/(\d+)\+(\d+)@1\Z")


def _scored_ids(report: BenchmarkReport) -> set[str]:
    return {score.query_id for split in (SPLIT_TUNING, SPLIT_HELD_OUT) for score in report.split(split).per_query}


def _require_subset_is_what_it_says(
    report: BenchmarkReport, label: str, subset_id: str, subset: QuerySubset | None
) -> None:
    """G4-4: the subset label is a claim about which queries were scored; check it.

    A prefix subset's label names its split sizes, so they are always checked. When the
    caller holds the :class:`~mao.eval.run_record.QuerySubset` it measured, the exact
    query ids are checked too (which is what the full set needs).
    """
    match = _PREFIX_LABEL_RE.match(subset_id)
    if match:
        expected = {SPLIT_TUNING: int(match.group(1)), SPLIT_HELD_OUT: int(match.group(2))}
        for split, n in expected.items():
            got = len(_split(report, split, label).per_query)
            if got != n:
                raise ComparisonError(
                    f"{label} scored {got} {split} queries; the subset {subset_id!r} declares {n}"
                )
    if subset is not None:
        if subset.subset_id != subset_id:
            raise ComparisonError(f"the subset given is {subset.subset_id!r}, the comparison claims {subset_id!r}")
        scored = _scored_ids(report)
        if scored != set(subset.query_ids):
            raise ComparisonError(
                f"{label} scored {len(scored)} queries, {len(scored ^ set(subset.query_ids))} of which differ "
                f"from the {len(subset.query_ids)} of subset {subset_id!r}"
            )


def compare(
    baseline: BenchmarkReport,
    candidate: BenchmarkReport,
    *,
    subset_id: str,
    baseline_label: str,
    candidate_label: str,
    subset: QuerySubset | None = None,
) -> Comparison:
    """Compare *candidate* with *baseline* under the protocol, or refuse."""
    if subset_id not in DECLARED_SUBSETS:
        raise ComparisonError(
            f"subset {subset_id!r} is not declared; measure {INCUMBENT_SUBSET_ID!r} or the "
            f"full set ({FULL_SET!r}), or the result asserts rather than compares (R-55)"
        )
    _require_subset_is_what_it_says(baseline, baseline_label, subset_id, subset)
    _require_subset_is_what_it_says(candidate, candidate_label, subset_id, subset)
    if baseline.benchmark_fingerprint != candidate.benchmark_fingerprint:
        raise ComparisonError(
            f"the runs scored different benchmarks ({baseline.benchmark_fingerprint[:12]} vs "
            f"{candidate.benchmark_fingerprint[:12]})"
        )
    if baseline.stage != candidate.stage:
        raise ComparisonError(
            f"the runs report different stages ({baseline.stage!r} vs {candidate.stage!r}); a "
            "candidate list compared with a fused one credits fusion to the leg"
        )
    if baseline.known_bias != candidate.known_bias:
        raise ComparisonError("the runs carry different known_bias statements for one benchmark")
    deltas: list[MetricDelta] = []
    for split_name in (SPLIT_TUNING, SPLIT_HELD_OUT):
        base_split = _split(baseline, split_name, baseline_label)
        cand_split = _split(candidate, split_name, candidate_label)
        for metric in PRIMARY_METRICS + SECONDARY_METRICS:
            deltas.append(_delta(base_split, cand_split, metric))
    return Comparison(
        benchmark_id=baseline.benchmark_id,
        benchmark_fingerprint=baseline.benchmark_fingerprint,
        subset_id=subset_id,
        stage=baseline.stage,
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        known_bias=baseline.known_bias,
        deltas=tuple(deltas),
    )


def ranking_from_results(results: Sequence[RetrievalResult], *, require_c2: bool = False) -> tuple[str, ...]:
    """The document ranking behind one leg's C3 output, after checking it is C3.

    One leg's list: every item a :class:`RetrievalResult`, ranks exactly
    ``1..n`` in list order, scores on one comparable scale and never rising down
    the list. ``require_c2`` additionally refuses transitional (pre-C2) chunk
    ids, which is what a benchmark path that joins on chunk identity needs (R-13).
    """
    for position, result in enumerate(results):
        if not isinstance(result, RetrievalResult):
            raise ComparisonError(
                f"item {position} is a {type(result).__name__}, not a C3 RetrievalResult"
            )
        if result.rank != position + RANK_BASE:
            raise ComparisonError(
                f"item {position} has rank {result.rank}; a leg's list carries ranks "
                f"{RANK_BASE}..n in order"
            )
        if require_c2 and not result.has_c2_chunk_id:
            raise ComparisonError(f"item {position} carries a transitional chunk id, not a C2 id")
        if position and result.score > results[position - 1].score:
            raise ComparisonError(
                f"item {position} scores {result.score} above rank {position}'s "
                f"{results[position - 1].score}; the ranking and the score disagree"
            )
    require_comparable_scores(results)
    return document_ranking_from_chunks(result.doc_id for result in results)


__all__ = [
    "BETTER",
    "DECIDING_SPLIT",
    "DECLARED_SUBSETS",
    "INCONCLUSIVE",
    "INCUMBENT_SUBSET_ID",
    "PROTOCOL_VERSION",
    "WORSE",
    "Comparison",
    "ComparisonError",
    "MetricDelta",
    "compare",
    "ranking_from_results",
]
