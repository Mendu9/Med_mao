"""Paired comparison of two arms under the mao.eval.comparison semantics (REUSED, not re-implemented).

Each delta is a :class:`mao.eval.comparison.MetricDelta`: the per-question difference, the seeded
paired-bootstrap interval of its mean (:func:`mao.eval.benchmark_metrics.bootstrap_ci` with
:func:`~mao.eval.benchmark_metrics.seed_for_metric`), and the BETTER / WORSE / INCONCLUSIVE verdict
(BETTER only when the interval lies wholly above zero). The held-out split decides; the tuning split
informs only. Both arms must have scored exactly the same questions - otherwise the comparison is
refused, not averaged.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from mao.eval.benchmark_contract import SPLIT_HELD_OUT
from mao.eval.benchmark_metrics import bootstrap_ci, seed_for_metric
from mao.eval.comparison import BETTER, INCONCLUSIVE, WORSE, ComparisonError, MetricDelta

PerQuestion = Mapping[str, Mapping[str, float]]


def paired_delta(base: PerQuestion, cand: PerQuestion, metric: str, qids: Sequence[str], split: str) -> MetricDelta:
    if not qids:
        raise ComparisonError(f"no questions to compare on {split!r}")
    missing = [q for q in qids if q not in base or q not in cand]
    if missing:
        raise ComparisonError(f"{len(missing)} questions were not scored by both arms (e.g. {missing[0]})")
    values = [float(cand[q][metric]) - float(base[q][metric]) for q in qids]
    low, high = bootstrap_ci(values, seed=seed_for_metric(f"paired:{split}:{metric}"))
    n = len(values)
    return MetricDelta(
        metric=metric, split=split, n=n,
        baseline_mean=sum(float(base[q][metric]) for q in qids) / n,
        candidate_mean=sum(float(cand[q][metric]) for q in qids) / n,
        mean_delta=sum(values) / n, ci_low=low, ci_high=high,
        n_improved=sum(1 for v in values if v > 0.0), n_worse=sum(1 for v in values if v < 0.0),
        n_tied=sum(1 for v in values if v == 0.0),
    )


def compare_arms(base: PerQuestion, cand: PerQuestion, metrics: Iterable[str],
                 splits: Mapping[str, Sequence[str]]) -> list[MetricDelta]:
    return [paired_delta(base, cand, m, qids, split) for split, qids in splits.items() for m in metrics]


def verdicts(deltas: Iterable[MetricDelta], split: str = SPLIT_HELD_OUT) -> dict[str, str]:
    return {d.metric: d.verdict for d in deltas if d.split == split}


def summary_verdict(deltas: Iterable[MetricDelta], primary: Sequence[str], split: str = SPLIT_HELD_OUT) -> str:
    """WORSE if any primary metric is WORSE on *split*, BETTER if one is BETTER and none WORSE."""
    v = [d.verdict for d in deltas if d.split == split and d.metric in primary]
    if WORSE in v:
        return WORSE
    if BETTER in v:
        return BETTER
    return INCONCLUSIVE


def delta_dict(d: MetricDelta, digits: int = 4) -> dict[str, Any]:
    out = d.as_dict()
    for key in ("baseline_mean", "candidate_mean", "mean_delta", "ci_low", "ci_high"):
        out[key] = round(float(out[key]), digits)  # type: ignore[arg-type]
    out["ci95"] = [out["ci_low"], out["ci_high"]]
    out["interval"] = "paired_bootstrap95 (mao.eval.comparison semantics)"
    return out


__all__ = ["BETTER", "INCONCLUSIVE", "WORSE", "compare_arms", "delta_dict", "paired_delta", "summary_verdict",
           "verdicts"]
