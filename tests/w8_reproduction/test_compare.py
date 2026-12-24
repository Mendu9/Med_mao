"""Comparison with the canonical record and the TOST (protocol 1.2.8: Criteria unchanged, TOST construction)."""
from __future__ import annotations

import random
from typing import Any

import pytest

from scripts.w8_repro import compare as C


def _rec(item: str, value: Any, valid: bool = True, provider_ok: bool = True, floor: str | None = None) -> dict:
    return {"item_id": item, "value": value, "valid": valid, "provider_ok": provider_ok, "floor": floor}


def test_criterion_constants_are_w8s() -> None:
    assert (C.AGREEMENT_MIN, C.MARGIN, C.RESAMPLES, C.LOWER_INDEX, C.UPPER_INDEX) == (0.95, 0.02, 2000, 100, 1900)


def test_local_exactness_is_per_item_valid_and_value() -> None:
    recorded = [_rec("a", "x"), _rec("b", None, valid=False)]
    assert C.local_exact("ROUTE", recorded, [_rec("a", "x"), _rec("b", None, valid=False)]) == (True, [])
    assert C.local_exact("ROUTE", recorded, [_rec("a", "x"), _rec("b", "y")])[1] == ["b"]


def test_a_fresh_provider_failure_never_agrees_even_against_an_invalid_record() -> None:
    recorded = [_rec("a", None, valid=False), _rec("b", "x")]
    fresh = [_rec("a", None, valid=False, provider_ok=False), _rec("b", "x")]
    assert C.hosted_agreement("EXTRACT", recorded, fresh) == 0.5
    assert C.local_exact("EXTRACT", recorded, fresh)[0] is False


def test_floor_items_count_in_n_and_agreement() -> None:
    recorded = [_rec("f", "chitchat", floor="chitchat"), _rec("a", "clinical")]
    fresh = [_rec("f", "chitchat", floor="chitchat", provider_ok=True), _rec("a", "clinical")]
    assert C.hosted_agreement("ROUTE", recorded, fresh) == 1.0


def test_rewrite_compares_value_sha256() -> None:
    recorded = [{"item_id": "q", "value": None, "value_sha256": "h1", "valid": True}]
    assert C.hosted_agreement("REWRITE", recorded, [{"item_id": "q", "value": None, "value_sha256": "h1"}]) == 1.0
    assert C.hosted_agreement("REWRITE", recorded, [{"item_id": "q", "value": None, "value_sha256": "h2"}]) == 0.0


def test_items_must_be_the_recorded_items_in_order() -> None:
    with pytest.raises(ValueError):
        C.hosted_agreement("ROUTE", [_rec("a", 1), _rec("b", 1)], [_rec("b", 1), _rec("a", 1)])


def _manual_tost(fresh: list[float], recorded: list[float], role: str, arm: str, split: str) -> tuple[float, float]:
    from mao.benchmarks.static_router import metrics as M

    rng = random.Random(M._seed("tost", f"{role}:{arm}:{split}"))
    n = len(fresh)
    deltas = []
    for _ in range(2000):
        idx = [rng.randrange(n) for _ in range(n)]
        deltas.append(sum(fresh[i] for i in idx) / n - sum(recorded[i] for i in idx) / n)
    deltas.sort()
    return deltas[100], deltas[1900]


def test_tost_draw_order_seed_and_indices() -> None:
    fresh = [0.5, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 0.0, 1.0, 0.5]
    recorded = [0.5, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.5]
    t = C.tost(fresh, recorded, lambda p: sum(p) / len(p), role="REWRITE", arm="LLM", split="held_out")
    assert (t.lower, t.upper) == _manual_tost(fresh, recorded, "REWRITE", "LLM", "held_out")


def test_identical_outputs_are_equivalent_and_a_shift_is_not() -> None:
    same = [1.0, 0.0, 1.0, 1.0, 0.0] * 6
    t = C.tost(same, same, lambda p: sum(p) / len(p), role="VERIFY", arm="LLM", split="held_out")
    assert t.equivalent and t.lower == t.upper == 0.0
    shifted = [1.0] * 30
    t2 = C.tost(shifted, same, lambda p: sum(p) / len(p), role="VERIFY", arm="LLM", split="held_out")
    assert not t2.equivalent


def test_strict_bounds() -> None:
    t = C.Tost(0.0, -0.02, 0.0, (-0.02 > -C.MARGIN) and (0.0 < C.MARGIN))
    assert not t.equivalent


def test_wording_is_always_qualified() -> None:
    assert C.exactness_label(True, False) == "parsed-value exact"
    assert C.exactness_label(True, True) == "text-exact"


def test_tost_for_route_uses_w8_payloads_and_primary_metric() -> None:
    gold = {"a": "clinical", "b": "chitchat", "c": "clinical"}
    recs = [_rec("a", "clinical"), _rec("b", "chitchat"), _rec("c", "clinical")]
    t = C.tost_for_role("ROUTE", "LLM", "held_out", gold, recs, recs)
    assert t.equivalent and t.point_difference == 0.0
