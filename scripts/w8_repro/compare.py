"""Per-cell comparison with the historical canonical record (protocol 1.2.8: Criteria, Items, Parsed value and
validity, Provider failures never agree, TOST construction, Wording). The criteria are W8's, unchanged:

* local SLM cell: REPRODUCED iff fresh (valid, value) == recorded (valid, value) on every one of the n items;
* hosted cell: REPRODUCED iff parsed-value agreement >= 0.95 AND the TOST shows fresh - recorded primary metric
  equivalent within +/-0.02 (two one-sided paired-bootstrap tests, alpha = 0.05 each: d[100] > -0.02 and
  d[1900] < +0.02 over 2000 sorted resamples, W8 index convention).
"""
from __future__ import annotations

import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AGREEMENT_MIN = 0.95
MARGIN = 0.02
RESAMPLES = 2000
LOWER_INDEX = int(0.05 * RESAMPLES)   # 100
UPPER_INDEX = int(0.95 * RESAMPLES)   # 1900

REPO = Path(__file__).resolve().parents[2]
ARMS = REPO / "reports" / "w8" / "arms"


def canonical_record(role: str, arm: str, split: str) -> list[dict[str, Any]]:
    """The historical canonical comparison record: the item list, in order, of the W8 arm result."""
    body = json.loads((ARMS / role.lower() / f"{arm.lower()}.json").read_text(encoding="utf-8"))
    return list(body["splits"][split]["items"])


def comparison_value(role: str, record: Mapping[str, Any]) -> Any:
    """The parsed value compared for an item (REWRITE: ``value_sha256``, None for an invalid rewrite)."""
    if role == "REWRITE":
        return record.get("value_sha256")
    value = record.get("value")
    if isinstance(value, list):
        return [list(v) if isinstance(v, (list, tuple)) else v for v in value]
    return value


def _check_order(recorded: Sequence[Mapping[str, Any]], fresh: Sequence[Mapping[str, Any]]) -> None:
    if [r["item_id"] for r in recorded] != [f["item_id"] for f in fresh]:
        raise ValueError("fresh items are not the recorded items in the recorded order")


def local_exact(role: str, recorded: Sequence[Mapping[str, Any]], fresh: Sequence[Mapping[str, Any]]
                ) -> tuple[bool, list[str]]:
    """Per item, not as a rate: (valid, value) identical; a failed fresh call never matches."""
    _check_order(recorded, fresh)
    differing = [r["item_id"] for r, f in zip(recorded, fresh, strict=True)
                 if not f.get("provider_ok", True)
                 or (bool(r.get("valid", True)), comparison_value(role, r))
                 != (bool(f.get("valid", True)), comparison_value(role, f))]
    return not differing, differing


def hosted_agreement(role: str, recorded: Sequence[Mapping[str, Any]], fresh: Sequence[Mapping[str, Any]]) -> float:
    """Agreeing items / n: same value AND (fresh call succeeded OR the deterministic floor decided)."""
    _check_order(recorded, fresh)
    agree = sum(1 for r, f in zip(recorded, fresh, strict=True)
                if (f.get("floor") is not None or f.get("provider_ok", True))
                and comparison_value(role, r) == comparison_value(role, f))
    return agree / len(recorded) if recorded else 0.0


def separate_measures(role: str, recorded: Sequence[Mapping[str, Any]], fresh: Sequence[Mapping[str, Any]],
                      recorded_text: Mapping[str, str], fresh_text: Mapping[str, str]) -> dict[str, Any]:
    """Parsed-value agreement, structured-validity agreement, provider failures and raw-text agreement."""
    _check_order(recorded, fresh)
    n = len(recorded) or 1
    model_items = [(r, f) for r, f in zip(recorded, fresh, strict=True) if f.get("floor") is None]
    return {
        "n": len(recorded),
        "parsed_value_agreement": hosted_agreement(role, recorded, fresh),
        "structured_validity_agreement": sum(1 for r, f in zip(recorded, fresh, strict=True)
                                             if bool(r.get("valid", True)) == bool(f.get("valid", True))) / n,
        "provider_failures": sum(1 for _, f in model_items if not f.get("provider_ok", True)),
        "raw_text_agreement": (sum(1 for r, _ in model_items
                                   if r["item_id"] in fresh_text
                                   and fresh_text[r["item_id"]] == recorded_text.get(r["item_id"]))
                               / len(model_items)) if model_items else 1.0,
    }


@dataclass(frozen=True)
class Tost:
    point_difference: float
    lower: float
    upper: float
    equivalent: bool


def tost(payload_fresh: Sequence[Any], payload_recorded: Sequence[Any], stat: Callable[[Sequence[Any]], float],
         *, role: str, arm: str, split: str) -> Tost:
    """Paired percentile TOST at alpha = 0.05 per side: the 90% interval d[100], d[1900] of 2000 sorted resamples,
    each resample ``[rng.randrange(n) for _ in range(n)]`` drawn in sequence from one generator seeded
    ``metrics._seed("tost", "<role>:<arm>:<split>")``; equivalent iff lower > -0.02 and upper < +0.02 (strict)."""
    from mao.benchmarks.static_router import metrics as M

    if len(payload_fresh) != len(payload_recorded):
        raise ValueError("paired TOST needs the same items in the same order")
    n = len(payload_fresh)
    rng = random.Random(M._seed("tost", f"{role}:{arm}:{split}"))
    deltas: list[float] = []
    for _ in range(RESAMPLES):
        idx = [rng.randrange(n) for _ in range(n)]
        deltas.append(stat([payload_fresh[i] for i in idx]) - stat([payload_recorded[i] for i in idx]))
    deltas.sort()
    lower, upper = deltas[LOWER_INDEX], deltas[UPPER_INDEX]
    return Tost(stat(list(payload_fresh)) - stat(list(payload_recorded)), lower, upper,
                lower > -MARGIN and upper < MARGIN)


def tost_for_role(role: str, arm: str, split: str, gold_by_id: Mapping[str, Any],
                  recorded: Sequence[Mapping[str, Any]], fresh: Sequence[Mapping[str, Any]],
                  rewrite_recorded: Mapping[str, float] | None = None,
                  rewrite_fresh: Mapping[str, float] | None = None) -> Tost:
    """The role's W8 primary metric as the statistic (REWRITE: mean per-question hop_recall_at_10)."""
    from mao.benchmarks.static_router import harness
    from mao.benchmarks.static_router.spec import ROLES

    _check_order(recorded, fresh)
    if role == "REWRITE":
        if rewrite_recorded is None or rewrite_fresh is None:
            raise ValueError("REWRITE needs per-question hop_recall_at_10 for both sides")
        ids = [r["item_id"] for r in recorded]
        return tost([rewrite_fresh[q] for q in ids], [rewrite_recorded[q] for q in ids],
                    lambda p: sum(p) / len(p) if p else 0.0, role=role, arm=arm, split=split)
    stat = harness.stat_for(role, ROLES[role].primary_metric)
    return tost(harness.payloads(role, gold_by_id, fresh), harness.payloads(role, gold_by_id, recorded), stat,
                role=role, arm=arm, split=split)


def hosted_verdict(agreement: float, t: Tost) -> str:
    return "REPRODUCED" if agreement >= AGREEMENT_MIN and t.equivalent else "NOT_REPRODUCED"


def exactness_label(parsed_exact: bool, text_exact: bool) -> str:
    """'exact' is always qualified (protocol Wording)."""
    if parsed_exact and text_exact:
        return "text-exact"
    return "parsed-value exact" if parsed_exact else "not exact"


__all__ = ["AGREEMENT_MIN", "LOWER_INDEX", "MARGIN", "RESAMPLES", "UPPER_INDEX", "Tost", "canonical_record",
           "comparison_value", "exactness_label", "hosted_agreement", "hosted_verdict", "local_exact",
           "separate_measures", "tost", "tost_for_role"]
