"""The §5.3 retrieval metrics, computed against C5's graded judgments.

Primary: **nDCG@10** and **Recall@50**. Secondary: MRR@10, P@10 and MAP, with
Recall reported at the *fusion* stage separately from the *rerank* stage.
Reported as a mean with a 95% bootstrap confidence interval plus the per-query
scores, because — audit §5.3 — *"a single mean over 20 queries is not a result."*

Three properties this module is responsible for:

**nDCG uses the grades, not a binarisation.** The gain of a document is
``2**grade - 1``, so a grade-3 document above a grade-1 document scores higher
than the reverse ordering. A benchmark that grades 0-3 and then scores as if it
were binary has thrown away the reason it was graded.

**No metric returns 0.0 for "we never judged this".** Every entry point raises
:class:`~mao.eval.benchmark_contract.MissingGroundTruthError` when there is no
ground truth. That is audit blocker B3: the incumbent
``compute_retrieval_metrics`` returned zeros for every metric on empty
judgments, so a bake-off would rank every configuration identically at zero and
report it as a result. A zero is a measurement; "we never judged this" is not,
and the two must not share a representation.

**Chunk-level scores are derived from document-level judgments by containment.**
C5 judges documents so the judgments survive re-chunking (§5.2). A chunk
inherits its document's grade because its span lies inside that document — which
is sound only because C2 requires ``doc_char_count`` at mint time, so a span
cannot run past the end of the document it claims to cut.
:func:`chunk_grades_by_containment` re-checks it anyway and refuses a chunk it
cannot place, because a judgment derived from an impossible span is worse than a
missing one.
"""
from __future__ import annotations

import hashlib
import logging
import math
import random
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from mao.eval.benchmark_contract import (
    MIN_GRADE,
    SPLIT_HELD_OUT,
    SPLIT_NAMES,
    SPLIT_TUNING,
    BenchmarkSet,
    MissingGroundTruthError,
    warn_known_bias,
)
from mao.rag.contracts import ChunkRef

logger = logging.getLogger(__name__)

#: The cutoffs audit §5.3 names. Constants rather than call-site literals so a
#: report cannot claim "nDCG@10" while computing something else.
NDCG_K = 10
RECALL_K = 50
MRR_K = 10
PRECISION_K = 10

#: The relevance cut used by the metrics that need a binary notion of relevant.
#: nDCG never uses it. Grade 1 means "marginally relevant", and counting it as
#: relevant for Recall is the conventional TREC-style choice; it is named here
#: so a later wave can change it deliberately rather than discover it.
DEFAULT_MIN_GRADE = 1

#: Which stage of the pipeline produced the ranking being scored. §5.3 requires
#: Recall at the fusion stage to be reported separately from the rerank stage,
#: because a reranker cannot recover a document fusion never returned.
STAGE_FUSION = "fusion"
STAGE_RERANK = "rerank"
STAGE_FINAL = "final"
#: One retrieval leg's own candidate list, before fusion (W4 leg-level
#: benchmarks). Named so a single leg's ranking is never labelled "final".
STAGE_CANDIDATE = "candidate"
STAGE_NAMES: frozenset[str] = frozenset({STAGE_FUSION, STAGE_RERANK, STAGE_FINAL, STAGE_CANDIDATE})

PRIMARY_METRICS: tuple[str, ...] = (f"ndcg_at_{NDCG_K}", f"recall_at_{RECALL_K}")
SECONDARY_METRICS: tuple[str, ...] = (
    f"mrr_at_{MRR_K}",
    f"precision_at_{PRECISION_K}",
    "average_precision",
)

#: Bootstrap resampling is seeded from a declared constant, so two runs of the
#: same scores report the same interval. An unrecorded seed would make a
#: confidence interval that moves between runs look like a measurement change.
BOOTSTRAP_SEED = 20260916
BOOTSTRAP_RESAMPLES = 2000
CONFIDENCE = 0.95


class MetricError(ValueError):
    """A metric was asked for something it cannot compute."""


def _require_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int):
        raise MetricError(f"k must be an int, got {k!r}")
    if k < 1:
        raise MetricError(f"k must be at least 1, got {k}. A cutoff of 0 scores nothing.")
    return k


def _require_grades(grades: Mapping[str, int]) -> Mapping[str, int]:
    """The single gate every metric passes through. Refuses, never defaults."""
    if not isinstance(grades, Mapping):
        raise MetricError(f"grades must be a doc_id -> grade mapping, got {type(grades).__name__}")
    if not grades:
        raise MissingGroundTruthError(
            "no relevance judgments for this query. Returning 0.0 for every metric "
            "here is audit blocker B3: it makes an unjudged query indistinguishable "
            "from a query every configuration failed, so a bake-off ranks every "
            "configuration identically at zero and reports it as a result. Judge the "
            "query, or exclude it from the run — do not score it."
        )
    if not any(grade > MIN_GRADE for grade in grades.values()):
        raise MissingGroundTruthError(
            "every judgment for this query is grade 0, so no ranking can score above "
            "zero. This is the same silent zero as an empty qrels list wearing a "
            "different shape."
        )
    return grades


def _relevant_at(grades: Mapping[str, int], min_grade: int, metric: str) -> set[str]:
    """The documents at or above *min_grade*, or raise if there are none.

    One helper rather than four copies of the check, because four copies is how
    two of them came to return 0.0 while the other two raised. A threshold no
    judgment reaches is a question with no answer; answering it "zero" is the
    B3 shape this module exists to remove.
    """
    relevant = {doc_id for doc_id, grade in grades.items() if grade >= min_grade}
    if not relevant:
        raise MissingGroundTruthError(
            f"no document is judged at or above grade {min_grade}; {metric} is "
            "undefined for this query. Zero would mean the run found nothing "
            "relevant, and that is not what happened — nothing was judged "
            "relevant to find."
        )
    return relevant


def deduplicate_ranking(doc_ids: Iterable[str]) -> tuple[str, ...]:
    """First occurrence wins, later repeats dropped, order preserved.

    A ranking with the same document twice inflates precision and can push a
    relevant document out of the cutoff. Chunk-level retrieval produces exactly
    that whenever two chunks of one document are both returned, so the
    conversion to a document ranking has to deduplicate — see
    :func:`document_ranking_from_chunks`.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return tuple(ordered)


def document_ranking_from_chunks(chunk_doc_ids: Iterable[str]) -> tuple[str, ...]:
    """Collapse a chunk ranking to a document ranking, best rank per document.

    ``mao.rag.contracts`` states the rule this implements: two documents with
    byte-identical text share a ``chunk_id``, so *"a benchmark that counts
    documents retrieved must group on doc_id, not on chunk_id."*
    """
    return deduplicate_ranking(chunk_doc_ids)


# --------------------------------------------------------------------------
# per-query metrics
# --------------------------------------------------------------------------


def dcg(gains: Sequence[float]) -> float:
    """Discounted cumulative gain with the standard ``log2(rank + 1)`` discount."""
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def ndcg_at_k(ranked_doc_ids: Sequence[str], grades: Mapping[str, int], k: int = NDCG_K) -> float:
    """Normalised DCG at *k*, using the **grades**, not a binarisation.

    Gain is ``2**grade - 1``: grade 3 is worth 7, grade 2 is worth 3, grade 1 is
    worth 1. Two rankings that differ only in whether a grade-3 or a grade-1
    document sits first therefore score differently, which is the whole reason
    §5.2 required graded judgments.

    The ideal ranking is the query's own judgments sorted by grade descending and
    truncated to *k*, so a query with fewer than *k* relevant documents can still
    reach 1.0.
    """
    _require_k(k)
    _require_grades(grades)
    ranking = deduplicate_ranking(ranked_doc_ids)[:k]
    gains = [float(2 ** grades.get(doc_id, MIN_GRADE) - 1) for doc_id in ranking]
    ideal = sorted((grade for grade in grades.values() if grade > MIN_GRADE), reverse=True)[:k]
    ideal_gains = [float(2**grade - 1) for grade in ideal]
    best = dcg(ideal_gains)
    if best <= 0.0:  # pragma: no cover - _require_grades already refuses this
        raise MissingGroundTruthError("no positively graded document; nDCG is undefined")
    return dcg(gains) / best


def recall_at_k(
    ranked_doc_ids: Sequence[str],
    grades: Mapping[str, int],
    k: int = RECALL_K,
    *,
    min_grade: int = DEFAULT_MIN_GRADE,
) -> float:
    """Share of the documents graded at or above *min_grade* found in the top *k*."""
    _require_k(k)
    _require_grades(grades)
    relevant = _relevant_at(grades, min_grade, "recall")
    found = sum(1 for doc_id in deduplicate_ranking(ranked_doc_ids)[:k] if doc_id in relevant)
    return found / len(relevant)


def precision_at_k(
    ranked_doc_ids: Sequence[str],
    grades: Mapping[str, int],
    k: int = PRECISION_K,
    *,
    min_grade: int = DEFAULT_MIN_GRADE,
) -> float:
    """Share of the top *k* ranks holding a document at or above *min_grade*.

    Divided by *k*, not by the number of results returned: a system that returns
    three documents and gets two right has not achieved P@10 of 0.67.

    Raises when no document reaches *min_grade*, matching :func:`recall_at_k` and
    :func:`average_precision`. This function used to return 0.0 there — a
    residual B3 shape in a brand-new API, and in the one module whose reason to
    exist is that a metric must not report a zero it has no basis for.
    """
    _require_k(k)
    _require_grades(grades)
    relevant = _relevant_at(grades, min_grade, "precision")
    found = sum(1 for doc_id in deduplicate_ranking(ranked_doc_ids)[:k] if doc_id in relevant)
    return found / k


def reciprocal_rank_at_k(
    ranked_doc_ids: Sequence[str],
    grades: Mapping[str, int],
    k: int = MRR_K,
    *,
    min_grade: int = DEFAULT_MIN_GRADE,
) -> float:
    """``1 / rank`` of the first document at or above *min_grade*, else 0.0.

    "Else 0.0" means *the run found nothing relevant*, which is a measurement.
    It does not cover *nothing is judged relevant at this threshold*, which is
    not — that raises, as it does in :func:`recall_at_k`, :func:`precision_at_k`
    and :func:`average_precision`.
    """
    _require_k(k)
    _require_grades(grades)
    _relevant_at(grades, min_grade, "reciprocal rank")
    for rank, doc_id in enumerate(deduplicate_ranking(ranked_doc_ids)[:k], start=1):
        if grades.get(doc_id, MIN_GRADE) >= min_grade:
            return 1.0 / rank
    return 0.0


def average_precision(
    ranked_doc_ids: Sequence[str],
    grades: Mapping[str, int],
    *,
    min_grade: int = DEFAULT_MIN_GRADE,
    k: int | None = None,
) -> float:
    """Average precision over the whole ranking — the per-query term of MAP.

    Divided by the number of relevant documents, so a query whose relevant
    documents were never returned scores 0.0 rather than being undefined.
    """
    _require_grades(grades)
    relevant = _relevant_at(grades, min_grade, "average precision")
    ranking = deduplicate_ranking(ranked_doc_ids)
    if k is not None:
        ranking = ranking[: _require_k(k)]
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def score_query(
    ranked_doc_ids: Sequence[str],
    grades: Mapping[str, int],
    *,
    min_grade: int = DEFAULT_MIN_GRADE,
) -> Mapping[str, float]:
    """Every §5.3 metric for one query, keyed by the names the report uses."""
    _require_grades(grades)
    return MappingProxyType(
        {
            f"ndcg_at_{NDCG_K}": ndcg_at_k(ranked_doc_ids, grades, NDCG_K),
            f"recall_at_{RECALL_K}": recall_at_k(
                ranked_doc_ids, grades, RECALL_K, min_grade=min_grade
            ),
            f"mrr_at_{MRR_K}": reciprocal_rank_at_k(
                ranked_doc_ids, grades, MRR_K, min_grade=min_grade
            ),
            f"precision_at_{PRECISION_K}": precision_at_k(
                ranked_doc_ids, grades, PRECISION_K, min_grade=min_grade
            ),
            "average_precision": average_precision(
                ranked_doc_ids, grades, min_grade=min_grade
            ),
        }
    )


# --------------------------------------------------------------------------
# chunk-level judgments, derived from document-level ones by containment
# --------------------------------------------------------------------------


def chunk_grades_by_containment(
    chunks: Sequence[ChunkRef],
    grades: Mapping[str, int],
    *,
    doc_char_counts: Mapping[str, int],
) -> Mapping[str, int]:
    """Give each chunk the grade of the document that contains it.

    The derivation §5.2 requires: judgments are recorded against documents so
    they survive re-chunking, and a chunk-level judgment is *derived*, never
    recorded. A chunk is contained in its document by construction — its
    ``span`` is a half-open pair of char offsets into the canonical text whose
    SHA-256 is ``doc_sha256`` — and C2 refuses to mint an id without a
    ``doc_char_count``, which is what makes the containment arithmetic sound.

    That guarantee is re-checked here rather than assumed. A judged document
    whose length is not supplied, or a chunk whose span ends past the end of the
    document it names, raises: a judgment derived from an impossible span is
    worse than a missing one, because it looks like evidence.
    """
    _require_grades(grades)
    derived: dict[str, int] = {}
    for chunk in chunks:
        if not isinstance(chunk, ChunkRef):
            raise MetricError(f"expected a ChunkRef, got {type(chunk).__name__}")
        grade = grades.get(chunk.doc_id)
        if grade is None:
            derived[chunk.chunk_id] = MIN_GRADE
            continue
        if chunk.doc_id not in doc_char_counts:
            raise MetricError(
                f"document {chunk.doc_id!r} is judged (grade {grade}) but its "
                "char_count was not supplied, so the containment of chunk "
                f"{chunk.chunk_id} cannot be checked. C1 carries char_count; pass it."
            )
        length = doc_char_counts[chunk.doc_id]
        if chunk.end > length:
            raise MetricError(
                f"chunk {chunk.chunk_id} spans {chunk.span} but document "
                f"{chunk.doc_id} is {length} chars. The span is not contained in the "
                "document it claims to cut, so no judgment can be derived from it."
            )
        derived[chunk.chunk_id] = grade
    return MappingProxyType(derived)


# --------------------------------------------------------------------------
# aggregation — mean plus a 95% bootstrap interval, and per-query deltas
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricSummary:
    """One metric over one split: the mean, its interval, and the sample size."""

    name: str
    mean: float
    ci_low: float
    ci_high: float
    n: int

    def as_dict(self) -> dict[str, float | str | int]:
        return {
            "metric": self.name,
            "mean": self.mean,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n": self.n,
        }


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = CONFIDENCE,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """A percentile bootstrap interval for the mean. Deterministic.

    Seeded from a declared constant so the same scores always produce the same
    interval: an interval that moves between two runs of identical data would be
    read as a change in the system, which is the opposite of what it is for.
    """
    if not values:
        raise MetricError("cannot bootstrap an interval over zero queries")
    if not 0.0 < confidence < 1.0:
        raise MetricError(f"confidence must be strictly between 0 and 1, got {confidence}")
    if resamples < 1:
        raise MetricError(f"resamples must be at least 1, got {resamples}")
    if len(values) == 1:
        only = float(values[0])
        return (only, only)
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(resamples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    tail = (1.0 - confidence) / 2.0
    low = means[min(int(tail * resamples), resamples - 1)]
    high = means[min(int((1.0 - tail) * resamples), resamples - 1)]
    return (low, high)


def seed_for_metric(name: str) -> int:
    """A per-metric bootstrap seed, derived from the metric name.

    Every interval in one report used to share :data:`BOOTSTRAP_SEED`, which
    meant every metric resampled the *same* query indices in the same order. The
    intervals were therefore correlated across metrics in a way nobody had
    written down, and a reader comparing the nDCG@10 interval with the Recall@50
    interval would have been reading two views of one resampling draw as though
    they were two independent estimates.

    Deriving the seed from the metric name fixes that without giving up
    reproducibility: it is a pure function of a string that is already fixed by
    :data:`PRIMARY_METRICS` / :data:`SECONDARY_METRICS`, so the same scores still
    produce the same interval on any machine, forever — while different metrics
    draw different resamples. ``sha256`` rather than ``hash()`` because the
    builtin is ``PYTHONHASHSEED``-dependent, which is the bug this task already
    had to fix once in the generator.
    """
    digest = hashlib.sha256(f"{BOOTSTRAP_SEED}:{name}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def summarise(name: str, values: Sequence[float]) -> MetricSummary:
    """Mean plus a 95% bootstrap interval over the per-query values.

    The interval is seeded from the metric name — see :func:`seed_for_metric` —
    so two metrics in one report are independent draws rather than two readings
    of one.
    """
    if not values:
        raise MetricError(f"cannot summarise {name!r} over zero queries")
    low, high = bootstrap_ci(values, seed=seed_for_metric(name))
    return MetricSummary(
        name=name, mean=statistics.fmean(values), ci_low=low, ci_high=high, n=len(values)
    )


@dataclass(frozen=True)
class QueryScore:
    """One query's scores, kept so per-query deltas are computable afterwards."""

    query_id: str
    domain: str
    split: str
    metrics: Mapping[str, float]


@dataclass(frozen=True)
class SplitReport:
    """One split's results. Splits are reported separately and never pooled."""

    split: str
    stage: str
    summaries: tuple[MetricSummary, ...]
    per_query: tuple[QueryScore, ...]

    def mean_of(self, metric: str) -> float:
        for summary in self.summaries:
            if summary.name == metric:
                return summary.mean
        raise MetricError(f"{metric!r} is not in this report; have {[s.name for s in self.summaries]}")


def percentile(values: Sequence[float], fraction: float) -> float:
    """The nearest-rank percentile of *values*. Refuses an empty sequence.

    Nearest-rank rather than an interpolating definition because a latency
    percentile must be a latency that was actually observed: an interpolated
    p95 is a number no query took, and a baseline every later wave is compared
    against should report measurements rather than constructions.
    """
    if not values:
        raise MetricError("cannot take a percentile of zero observations")
    if not 0.0 < fraction <= 1.0:
        raise MetricError(f"fraction must be in (0, 1], got {fraction}")
    ordered = sorted(float(value) for value in values)
    rank = math.ceil(fraction * len(ordered))
    return ordered[min(max(rank, 1), len(ordered)) - 1]


@dataclass(frozen=True)
class StageCost:
    """§5.3's cost metrics for one pipeline stage. Frozen, and validated.

    Audit §5.3 asks for ``p50/p95 latency per stage · peak RSS · CPU seconds per
    query``. Holding them in a declared type rather than a free-form dict is what
    makes a run record that omits one *refuse* instead of quietly reporting a
    run whose cost is unknown.

    Two of the four figures are **whole-query or whole-process**, and saying so
    here is the difference between a caption and a measurement:

    ``peak_rss_bytes``
        A whole-process figure, so it is the same value on every stage of one
        run. Recorded per stage anyway, so a report for a single stage is
        complete on its own.

    ``cpu_seconds_per_query``
        CPU time for the **whole query**, summed across threads — not the CPU
        attributable to this stage alone. Python's ``time.process_time()`` counts
        every thread, and there is no sound way to split a multi-threaded
        BLAS/OpenMP pass between the stage that started it and the stage that
        finished it. Both stages therefore carry the same value, and a reader
        must not subtract one from the other. Latency IS per stage, and that is
        where the fusion/rerank split can be read.
    """

    stage: str
    p50_latency_ms: float
    p95_latency_ms: float
    peak_rss_bytes: int
    cpu_seconds_per_query: float
    n_observations: int

    def __post_init__(self) -> None:
        if self.stage not in STAGE_NAMES:
            raise MetricError(
                f"stage {self.stage!r} is not declared; expected {sorted(STAGE_NAMES)}"
            )
        if self.n_observations < 1:
            raise MetricError(
                "a cost measured over zero queries is not a measurement "
                f"(n_observations={self.n_observations})"
            )
        for name in ("p50_latency_ms", "p95_latency_ms", "cpu_seconds_per_query"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise MetricError(f"{name} must be a number, got {value!r}")
            if value < 0:
                raise MetricError(f"{name} cannot be negative, got {value}")
        if self.p95_latency_ms < self.p50_latency_ms:
            raise MetricError(
                f"p95 ({self.p95_latency_ms}) is below p50 ({self.p50_latency_ms}); "
                "the two have been swapped or computed over different observations"
            )
        if not isinstance(self.peak_rss_bytes, int) or isinstance(self.peak_rss_bytes, bool):
            raise MetricError(f"peak_rss_bytes must be an int, got {self.peak_rss_bytes!r}")
        if self.peak_rss_bytes < 1:
            raise MetricError(
                "peak_rss_bytes must be positive; a resource figure of zero means the "
                "measurement did not happen, and recording it as zero would report "
                "that as a result"
            )

    @classmethod
    def from_observations(
        cls,
        stage: str,
        *,
        latencies_ms: Sequence[float],
        cpu_seconds: Sequence[float],
        peak_rss_bytes: int,
    ) -> "StageCost":
        """Derive the summary from the per-query observations themselves."""
        if len(latencies_ms) != len(cpu_seconds):
            raise MetricError(
                f"{len(latencies_ms)} latencies against {len(cpu_seconds)} CPU-time "
                "observations; the two must describe the same queries"
            )
        return cls(
            stage=stage,
            p50_latency_ms=percentile(latencies_ms, 0.50),
            p95_latency_ms=percentile(latencies_ms, 0.95),
            peak_rss_bytes=peak_rss_bytes,
            cpu_seconds_per_query=statistics.fmean(cpu_seconds),
            n_observations=len(latencies_ms),
        )

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "stage": self.stage,
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "peak_rss_bytes": self.peak_rss_bytes,
            "cpu_seconds_per_query": self.cpu_seconds_per_query,
            "n_observations": self.n_observations,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """A whole run: one stage, both splits, and the provenance to reproduce it.

    ``index_manifest_checksum`` carries the checksum of the C6 index manifest
    the ranking was produced against. It was a named placeholder while Task 7
    was outstanding; the manifests now exist, and
    :mod:`mao.eval.run_record` fills it from
    :func:`mao.artifacts.index_manifest.manifest_checksums`.

    ``cost`` carries §5.3's per-stage cost metrics. It is optional because a
    quality-only evaluation (§S2 permits those in parallel) legitimately has no
    cost to report — but :class:`~mao.eval.run_record.StagedRunRecord` requires
    it, so a run record cannot be emitted without one.
    """

    benchmark_id: str
    benchmark_fingerprint: str
    generator_version: str
    corpus_revision: str
    provenance_branch: str
    known_bias: str
    stage: str
    splits: tuple[SplitReport, ...]
    index_manifest_checksum: str | None = None
    cost: StageCost | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.cost is not None and self.cost.stage != self.stage:
            raise MetricError(
                f"cost is for stage {self.cost.stage!r} but this report is for "
                f"{self.stage!r}. A cost pinned to the wrong stage is how a reranker "
                "comes to be credited with fusion's latency."
            )

    def with_cost(self, cost: StageCost) -> "BenchmarkReport":
        """A copy carrying *cost*. The reports are frozen, so this is the setter."""
        return replace(self, cost=cost)

    def split(self, name: str) -> SplitReport:
        for report in self.splits:
            if report.split == name:
                return report
        raise MetricError(f"no report for split {name!r}")

    def as_dict(self) -> dict[str, object]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "generator_version": self.generator_version,
            "corpus_revision": self.corpus_revision,
            "provenance_branch": self.provenance_branch,
            "known_bias": self.known_bias,
            "stage": self.stage,
            "index_manifest_checksum": self.index_manifest_checksum,
            "cost": self.cost.as_dict() if self.cost is not None else None,
            "notes": list(self.notes),
            "primary": list(PRIMARY_METRICS),
            "secondary": list(SECONDARY_METRICS),
            "splits": [
                {
                    "split": report.split,
                    "n_queries": len(report.per_query),
                    "metrics": [summary.as_dict() for summary in report.summaries],
                    "per_query": [
                        {
                            "query_id": score.query_id,
                            "domain": score.domain,
                            "split": score.split,
                            **dict(score.metrics),
                        }
                        for score in report.per_query
                    ],
                }
                for report in self.splits
            ],
        }


def evaluate_benchmark(
    benchmark: BenchmarkSet,
    rankings: Mapping[str, Sequence[str]],
    *,
    stage: str = STAGE_FINAL,
    min_grade: int = DEFAULT_MIN_GRADE,
    notes: Sequence[str] = (),
) -> BenchmarkReport:
    """Score a whole run: per query, then per split, with intervals.

    *rankings* maps ``query_id`` to that query's **document** ranking, best
    first. A query the run did not answer is an error, not an implicit zero —
    silently scoring a missing run at zero is the same class of mistake as
    scoring an unjudged query at zero, and it flatters whichever configuration
    crashed the most.
    """
    if stage not in STAGE_NAMES:
        raise MetricError(f"stage {stage!r} is not declared; expected {sorted(STAGE_NAMES)}")
    missing = [query.query_id for query in benchmark.queries if query.query_id not in rankings]
    if missing:
        raise MetricError(
            f"{len(missing)} of {len(benchmark.queries)} queries have no ranking "
            f"(first: {missing[0]}). A query the run did not answer is not a zero; "
            "score the queries the run actually covered, or fix the run."
        )
    scores: list[QueryScore] = []
    for query in benchmark.queries:
        scores.append(
            QueryScore(
                query_id=query.query_id,
                domain=query.domain,
                split=query.split,
                metrics=score_query(rankings[query.query_id], query.grades(), min_grade=min_grade),
            )
        )
    reports: list[SplitReport] = []
    for split_name in (SPLIT_TUNING, SPLIT_HELD_OUT):
        in_split = tuple(score for score in scores if score.split == split_name)
        if not in_split:
            continue
        summaries = tuple(
            summarise(name, [score.metrics[name] for score in in_split])
            for name in PRIMARY_METRICS + SECONDARY_METRICS
        )
        reports.append(
            SplitReport(
                split=split_name, stage=stage, summaries=summaries, per_query=in_split
            )
        )
    if not reports:  # pragma: no cover - BenchmarkSet refuses an empty query list
        raise MetricError("no split produced any scored query")
    # The second half of the fix described in `warn_known_bias`: a bake-off that
    # loads the set once and scores several configurations against it must be
    # told, on every scored run, that this set favours lexical retrieval. The
    # report carries `known_bias` as a field, but a field nobody prints is not a
    # warning.
    warn_known_bias(benchmark, logger)
    return BenchmarkReport(
        benchmark_id=benchmark.benchmark_id,
        benchmark_fingerprint=benchmark.fingerprint(),
        generator_version=benchmark.generator_version,
        corpus_revision=benchmark.corpus_revision,
        provenance_branch=benchmark.provenance_branch,
        known_bias=benchmark.known_bias,
        stage=stage,
        splits=tuple(reports),
        notes=tuple(notes),
    )


def per_query_deltas(
    baseline: SplitReport, candidate: SplitReport, metric: str
) -> tuple[tuple[str, float], ...]:
    """``(query_id, candidate - baseline)`` for every query both reports scored.

    §5.3 asks for per-query deltas beside the mean, because a mean can move on
    one query and a bake-off decided on that is decided on noise. A query
    present in only one of the two reports is refused rather than dropped: two
    runs over different query sets are not comparable, and quietly intersecting
    them hides that.
    """
    left = {score.query_id: score.metrics for score in baseline.per_query}
    right = {score.query_id: score.metrics for score in candidate.per_query}
    if set(left) != set(right):
        raise MetricError(
            "the two reports do not cover the same queries "
            f"({len(set(left) ^ set(right))} differ); per-query deltas over different "
            "query sets are not comparable"
        )
    for name, source in (("baseline", left), ("candidate", right)):
        for query_id, metrics in source.items():
            if metric not in metrics:
                raise MetricError(f"{name} query {query_id} has no metric {metric!r}")
    return tuple(
        (query_id, right[query_id][metric] - left[query_id][metric])
        for query_id in sorted(left)
    )


__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "CONFIDENCE",
    "DEFAULT_MIN_GRADE",
    "MRR_K",
    "NDCG_K",
    "PRECISION_K",
    "PRIMARY_METRICS",
    "RECALL_K",
    "SECONDARY_METRICS",
    "SPLIT_NAMES",
    "STAGE_CANDIDATE",
    "STAGE_FINAL",
    "STAGE_FUSION",
    "STAGE_NAMES",
    "STAGE_RERANK",
    "BenchmarkReport",
    "MetricError",
    "MetricSummary",
    "MissingGroundTruthError",
    "QueryScore",
    "SplitReport",
    "StageCost",
    "average_precision",
    "bootstrap_ci",
    "chunk_grades_by_containment",
    "dcg",
    "deduplicate_ranking",
    "document_ranking_from_chunks",
    "evaluate_benchmark",
    "ndcg_at_k",
    "per_query_deltas",
    "percentile",
    "precision_at_k",
    "reciprocal_rank_at_k",
    "recall_at_k",
    "score_query",
    "seed_for_metric",
    "summarise",
    "warn_known_bias",
]
