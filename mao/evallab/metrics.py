"""The metric registry: every metric the Lab reports, its direction and its one implementation.

Two families, never mixed in one comparison:

* ``c5`` - the §5.3 retrieval metrics over C5 graded judgments, REUSED from
  :mod:`mao.eval.benchmark_metrics` (nDCG with ``2**g - 1`` gain, Recall@50, MRR@10, P@10, MAP). No
  second implementation exists here.
* ``hop`` - the W7-S1 METRICS resolution (document level; grade 2 = gold hop document, 1 =
  pooled-relevant; nDCG with LINEAR gain; hop-recall@K; multi-hop success@K). These were defined by
  the W7-S1 protocol, which the W9 residuals re-run unchanged; the implementation below is checked
  against the W7-S1 lists in the tests (it reproduces the W7-S1 matrix values).

Rates (false-sufficient, fallback, precision of a judged sample) carry Wilson 95% intervals.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mao.eval import benchmark_metrics as bm

HIGHER = "higher"
LOWER = "lower"


class MetricRegistryError(ValueError):
    """Unknown metric, duplicate registration, or a family mismatch."""


@dataclass(frozen=True)
class MetricSpec:
    name: str
    family: str
    direction: str
    description: str
    implementation: str  # dotted path of the one implementation

    def better(self, a: float, b: float) -> bool:
        return a > b if self.direction == HIGHER else a < b


class MetricRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, MetricSpec] = {}

    def register(self, spec: MetricSpec) -> MetricSpec:
        if spec.name in self._specs:
            raise MetricRegistryError(f"metric {spec.name!r} is already registered")
        if spec.direction not in (HIGHER, LOWER):
            raise MetricRegistryError(f"direction must be {HIGHER!r} or {LOWER!r}")
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> MetricSpec:
        try:
            return self._specs[name]
        except KeyError as exc:
            raise MetricRegistryError(f"metric {name!r} is not registered") from exc

    def names(self, family: str | None = None) -> list[str]:
        return sorted(n for n, s in self._specs.items() if family is None or s.family == family)

    def as_dict(self) -> list[dict[str, str]]:
        return [vars(self._specs[n]).copy() for n in sorted(self._specs)]


# --------------------------------------------------------------------------- hop family (W7-S1 METRICS)

HOP_METRICS: tuple[str, ...] = (
    "ndcg_at_10", "mrr_at_10", "recall_at_10", "recall_at_50",
    "hop_recall_at_5", "hop_recall_at_10", "multihop_success_at_5", "multihop_success_at_10",
)
HOP_PRIMARY: tuple[str, ...] = ("ndcg_at_10", "hop_recall_at_5", "hop_recall_at_10")
HOP_DECIDING: tuple[str, ...] = ("hop_recall_at_10", "multihop_success_at_10")


def hop_metrics(ranking: Sequence[str], hops: Sequence[set[str]], gold: set[str]) -> dict[str, float]:
    """W7-S1 METRICS for one question.

    ``hops``: per required hop, the documents relevant to it (gold + blind-judged). ``gold``: the
    documents holding a gold passage (grade 2); other relevant documents are grade 1.
    """
    relevant: set[str] = set().union(*hops) if hops else set()
    grade = {d: (2 if d in gold else 1) for d in relevant}

    def dcg(docs: Sequence[str]) -> float:
        return sum(grade.get(d, 0) / math.log2(i + 2) for i, d in enumerate(docs))

    ideal = dcg(sorted(relevant, key=lambda d: -grade[d])[:10])
    top10 = list(ranking[:10])
    first = next((i for i, d in enumerate(top10) if d in relevant), None)
    out = {
        "ndcg_at_10": dcg(top10) / ideal if ideal else 0.0,
        "mrr_at_10": 1.0 / (first + 1) if first is not None else 0.0,
        "recall_at_10": len(relevant & set(top10)) / len(relevant) if relevant else 0.0,
        "recall_at_50": len(relevant & set(ranking[:50])) / len(relevant) if relevant else 0.0,
    }
    for k in (5, 10):
        top = set(ranking[:k])
        covered = [bool(h & top) for h in hops]
        out[f"hop_recall_at_{k}"] = sum(covered) / len(covered) if covered else 0.0
        out[f"multihop_success_at_{k}"] = float(all(covered)) if covered else 0.0
    return out


def passage_hit_at_k(passage_ranking: Sequence[str], gold_passages: set[str], k: int) -> float:
    """1.0 iff a gold (answer-bearing) passage is in the top-k passages."""
    return float(bool(gold_passages & set(passage_ranking[:k])))


def passage_hop_recall_at_k(passage_ranking: Sequence[str], hop_passages: Sequence[set[str]], k: int) -> float:
    top = set(passage_ranking[:k])
    return sum(bool(h & top) for h in hop_passages) / len(hop_passages) if hop_passages else 0.0


# --------------------------------------------------------------------------- rates


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (n = 0 -> the vacuous [0, 1])."""
    if n <= 0:
        return (0.0, 1.0)
    if not 0 <= k <= n:
        raise MetricRegistryError(f"wilson: k={k} outside [0, {n}]")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(k: int, n: int) -> dict[str, Any]:
    low, high = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(low, 4), round(high, 4)],
            "interval": "wilson95"}


def summary(name: str, values: Sequence[float]) -> dict[str, Any]:
    """Mean with the §5.3 seeded bootstrap interval (REUSES mao.eval.benchmark_metrics.summarise)."""
    s = bm.summarise(name, list(values))
    return {"mean": round(s.mean, 4), "ci95": [round(s.ci_low, 4), round(s.ci_high, 4)], "n": s.n,
            "interval": "bootstrap95"}


# --------------------------------------------------------------------------- the default registry


def _c5(name: str, fn: Callable[..., float], description: str) -> MetricSpec:
    return MetricSpec(name, "c5", HIGHER, description, f"{fn.__module__}.{fn.__name__}")


def default_registry() -> MetricRegistry:
    reg = MetricRegistry()
    reg.register(_c5("c5.ndcg_at_10", bm.ndcg_at_k, "nDCG@10, gain 2**grade-1 (§5.3 primary)"))
    reg.register(_c5("c5.recall_at_50", bm.recall_at_k, "Recall@50 at grade>=1 (§5.3 primary)"))
    reg.register(_c5("c5.mrr_at_10", bm.reciprocal_rank_at_k, "MRR@10 (§5.3 secondary)"))
    reg.register(_c5("c5.precision_at_10", bm.precision_at_k, "P@10 (§5.3 secondary)"))
    reg.register(_c5("c5.average_precision", bm.average_precision, "MAP term (§5.3 secondary)"))
    hop_impl = f"{hop_metrics.__module__}.hop_metrics"
    hop_desc = {
        "ndcg_at_10": "nDCG@10, LINEAR gain (2 gold hop doc, 1 pooled-relevant) - W7-S1 METRICS",
        "mrr_at_10": "reciprocal rank of the first relevant document in the top 10",
        "recall_at_10": "relevant documents found in the top 10 / all relevant",
        "recall_at_50": "relevant documents found in the top 50 / all relevant",
        "hop_recall_at_5": "share of required hops with >= 1 relevant document in the top 5 (served)",
        "hop_recall_at_10": "share of required hops with >= 1 relevant document in the top 10",
        "multihop_success_at_5": "1 iff every hop is covered in the top 5",
        "multihop_success_at_10": "1 iff every hop is covered in the top 10",
    }
    for name in HOP_METRICS:
        reg.register(MetricSpec(f"hop.{name}", "hop", HIGHER, hop_desc[name], hop_impl))
    reg.register(MetricSpec("passage.hit_at_10", "passage", HIGHER, "gold-sentence-bearing passage in the top 10",
                            f"{passage_hit_at_k.__module__}.passage_hit_at_k"))
    reg.register(MetricSpec("passage.hop_recall_at_10", "passage", HIGHER, "hops with a gold passage in the top 10",
                            f"{passage_hop_recall_at_k.__module__}.passage_hop_recall_at_k"))
    for name, desc in (("rate.false_sufficient", "predicted sufficient among truly insufficient"),
                       ("rate.false_insufficient", "predicted insufficient among truly sufficient"),
                       ("rate.fallback", "share of questions sent to the external literature fallback")):
        reg.register(MetricSpec(name, "rate", LOWER, desc, f"{wilson.__module__}.wilson"))
    reg.register(MetricSpec("rate.edge_precision", "rate", HIGHER, "judged-supported edges / judged edges",
                            f"{wilson.__module__}.wilson"))
    return reg


def mean_of(rows: Mapping[str, Mapping[str, float]], metric: str, qids: Sequence[str]) -> float:
    return round(sum(rows[q][metric] for q in qids) / len(qids), 4) if qids else 0.0


__all__ = [
    "HIGHER",
    "HOP_DECIDING",
    "HOP_METRICS",
    "HOP_PRIMARY",
    "LOWER",
    "MetricRegistry",
    "MetricRegistryError",
    "MetricSpec",
    "default_registry",
    "hop_metrics",
    "mean_of",
    "passage_hit_at_k",
    "passage_hop_recall_at_k",
    "rate",
    "summary",
    "wilson",
]
