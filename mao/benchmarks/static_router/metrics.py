"""W8 metrics: per-role quality from per-item payloads, seeded paired bootstrap, Wilson intervals.

Every metric is a function of a list of per-item payloads, so one resampling
routine serves all roles: a paired bootstrap draws the SAME item indices for
the candidate and the baseline and reports the interval of the metric
difference. Verdicts use ``mao.eval.comparison`` semantics (BETTER only when the
interval lies wholly above 0, WORSE wholly below, else INCONCLUSIVE).
"""
from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Sequence
from typing import Any

from mao.benchmarks.static_router.spec import BOOTSTRAP_RESAMPLES, CONFIDENCE, SEED
from mao.eval.comparison import BETTER, INCONCLUSIVE, WORSE

INVALID = "__invalid__"

# --------------------------------------------------------------------------- classification


def macro_f1(gold: Sequence[str], pred: Sequence[str | None], labels: Sequence[str]) -> float:
    """Macro-F1 over *labels* that occur in gold or prediction (sklearn's default label set).

    An invalid/missing prediction counts as wrong for its gold class and is not
    a class of its own.
    """
    present = [lab for lab in labels if lab in set(gold) or lab in {p for p in pred if p}]
    if not present:
        return 0.0
    scores = []
    for lab in present:
        tp = sum(1 for g, p in zip(gold, pred, strict=True) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, pred, strict=True) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, pred, strict=True) if g == lab and p != lab)
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return sum(scores) / len(scores)


def accuracy(gold: Sequence[str], pred: Sequence[str | None]) -> float:
    return sum(1 for g, p in zip(gold, pred, strict=True) if g == p) / len(gold) if gold else 0.0


def recall_of(label: str, gold: Sequence[str], pred: Sequence[str | None]) -> float:
    idx = [i for i, g in enumerate(gold) if g == label]
    return sum(1 for i in idx if pred[i] == label) / len(idx) if idx else 0.0


# --------------------------------------------------------------------------- spans / sentences


def prf(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def span_counts(gold: Sequence[tuple[int, int, str]], pred: Sequence[tuple[int, int, str]]) -> dict[str, int]:
    """Per-passage counts for exact, typed-exact and partial (overlap) mention matching."""
    g_exact = {(s, e) for s, e, _ in gold}
    p_exact = {(s, e) for s, e, _ in pred}
    g_typed = set(gold)
    p_typed = set(pred)
    return {
        "gold": len(g_exact), "pred": len(p_exact),
        "exact_tp": len(g_exact & p_exact),
        "typed_tp": len(g_typed & p_typed), "gold_typed": len(g_typed), "pred_typed": len(p_typed),
        "overlap_gold_hit": sum(1 for s, e in g_exact if any(ps < e and s < pe for ps, pe in p_exact)),
        "overlap_pred_hit": sum(1 for s, e in p_exact if any(gs < e and s < ge for gs, ge in g_exact)),
    }


def _sum(rows: Sequence[dict[str, int]]) -> dict[str, int]:
    total: dict[str, int] = {}
    for row in rows:
        for k, v in row.items():
            total[k] = total.get(k, 0) + int(v)
    return total


def extract_metrics(rows: Sequence[dict[str, int]]) -> dict[str, float]:
    t = _sum(rows)
    exact = prf(t.get("exact_tp", 0), t.get("pred", 0), t.get("gold", 0))
    typed = prf(t.get("typed_tp", 0), t.get("pred_typed", 0), t.get("gold_typed", 0))
    p_part = t.get("overlap_pred_hit", 0) / t["pred"] if t.get("pred") else 0.0
    r_part = t.get("overlap_gold_hit", 0) / t["gold"] if t.get("gold") else 0.0
    partial = 2 * p_part * r_part / (p_part + r_part) if p_part + r_part else 0.0
    return {"mention_f1_exact": exact[2], "mention_precision_exact": exact[0], "mention_recall_exact": exact[1],
            "mention_f1_typed_exact": typed[2], "mention_f1_partial": partial}


def sentence_counts(gold: Sequence[int], pred: Sequence[int] | None) -> dict[str, int]:
    g, p = set(gold), set(pred or ())
    return {"tp": len(g & p), "fp": len(p - g), "fn": len(g - p),
            "neg_item": int(not g), "neg_item_correct": int(not g and not p)}


def evidence_metrics(rows: Sequence[dict[str, int]]) -> dict[str, float]:
    t = _sum(rows)
    p, r, f = prf(t.get("tp", 0), t.get("tp", 0) + t.get("fp", 0), t.get("tp", 0) + t.get("fn", 0))
    none_acc = t.get("neg_item_correct", 0) / t["neg_item"] if t.get("neg_item") else 0.0
    return {"sentence_f1": f, "sentence_precision": p, "sentence_recall": r, "none_accuracy": none_acc}


# --------------------------------------------------------------------------- intervals


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _seed(*parts: str) -> int:
    return int(hashlib.sha256(":".join((str(SEED), *parts)).encode("utf-8")).hexdigest()[:8], 16)


Stat = Callable[[Sequence[Any]], float]


def bootstrap_ci(payloads: Sequence[Any], stat: Stat, *, key: str,
                 resamples: int = BOOTSTRAP_RESAMPLES) -> tuple[float, float]:
    n = len(payloads)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(_seed("ci", key))
    values = sorted(stat([payloads[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    tail = (1.0 - CONFIDENCE) / 2.0
    return (values[int(tail * resamples)], values[min(int((1 - tail) * resamples), resamples - 1)])


def paired_bootstrap(base: Sequence[Any], cand: Sequence[Any], stat: Stat, *, key: str,
                     resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """Interval of stat(cand) - stat(base) over the same resampled item indices."""
    if len(base) != len(cand):
        raise ValueError("paired bootstrap needs the same items in the same order")
    n = len(base)
    if n == 0:
        return {"n": 0, "verdict": INCONCLUSIVE}
    rng = random.Random(_seed("paired", key))
    deltas = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        deltas.append(stat([cand[i] for i in idx]) - stat([base[i] for i in idx]))
    deltas.sort()
    tail = (1.0 - CONFIDENCE) / 2.0
    low, high = deltas[int(tail * resamples)], deltas[min(int((1 - tail) * resamples), resamples - 1)]
    verdict = BETTER if low > 0 else WORSE if high < 0 else INCONCLUSIVE
    return {"n": n, "base": stat(list(base)), "candidate": stat(list(cand)),
            "delta": stat(list(cand)) - stat(list(base)), "ci95": [low, high], "verdict": verdict}


__all__ = [
    "INVALID", "accuracy", "bootstrap_ci", "evidence_metrics", "extract_metrics", "macro_f1",
    "paired_bootstrap", "prf", "recall_of", "sentence_counts", "span_counts", "wilson",
]
