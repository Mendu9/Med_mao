"""W7-S1: the declared metrics and selection rules (ARMS, METRICS, SUFFICIENCY) behave as declared."""
from __future__ import annotations

from scripts import w7s1_sufficiency as S
from scripts.w7s1_common import metrics, paired

Q = {"question_id": "MH-C-01", "hops": [
    {"hop": 1, "claim": "a", "gold": [{"doc_id": "D1", "chunk_id": "c1", "quote": "x"}]},
    {"hop": 2, "claim": "b", "gold": [{"doc_id": "D2", "chunk_id": "c2", "quote": "y"}]}]}


def test_hop_coverage_and_multihop_success() -> None:
    m = metrics(["D1", "X", "D2"], Q, {})
    assert m["hop_recall_at_5"] == 1.0 and m["multihop_success_at_5"] == 1.0
    m = metrics(["D1", "X", "Y", "Z", "W", "D2"], Q, {})
    assert m["hop_recall_at_5"] == 0.5 and m["multihop_success_at_5"] == 0.0 and m["multihop_success_at_10"] == 1.0


def test_judged_documents_count_for_their_hop_with_grade_one() -> None:
    judged = {("MH-C-01", "J"): [2]}
    assert metrics(["D1", "J"], Q, judged)["hop_recall_at_5"] == 1.0
    assert metrics(["D1", "D2"], Q, judged)["ndcg_at_10"] > metrics(["D1", "J"], Q, judged)["ndcg_at_10"]


def test_paired_bootstrap_verdicts() -> None:
    base = {str(i): {"m": 0.0} for i in range(20)}
    assert paired(base, {str(i): {"m": 1.0} for i in range(20)}, "m", list(base))["verdict"] == "better"
    assert paired(base, dict(base), "m", list(base))["verdict"] == "inconclusive"


def _row(split, sufficient, top1):
    return {"split": split, "sufficient": sufficient,
            "signals": {"s_top1": top1, "s_gap": 0.0, "s_rel": 1.0, "s_corr": 1.0, "s_cov": 0.5}}


def test_calibration_bounds_false_sufficiency_on_tuning_and_ignores_held_out(tmp_path, monkeypatch) -> None:
    rows = {f"t{i}": _row("tuning", i >= 10, 0.1 * i) for i in range(20)}
    rows |= {f"h{i}": _row("held_out", i < 10, 2.0 - 0.1 * i) for i in range(20)}  # held-out inverted
    monkeypatch.setattr(S, "DIR", tmp_path)
    (tmp_path / "served.json").write_text(__import__("json").dumps({"questions": rows}), encoding="utf-8")
    result = S.calibrate()
    chosen = result["selected"]["thresholds"]
    assert chosen == [{"signal": "s_top1", "at_least": 1.0}]  # smallest tuning threshold with 0 false-sufficient
    assert result["selected"]["tuning"]["false_sufficient"] == 0
    assert result["held_out"]["calibrated"]["false_sufficient"] > 0  # the held-out split never informed it
