"""L9R: the declared decision rules are applied mechanically (l9r_rules_applied_as_declared)."""
from __future__ import annotations

from scripts import w9_rules as r


def _cmp(**verdicts: str) -> dict:
    sign = {"better": 0.1, "worse": -0.1, "inconclusive": 0.01}
    return {m: {"metric": m, "verdict": v, "delta": sign[v]} for m, v in verdicts.items()}


NEUTRAL = {m: "inconclusive" for m in r.HOP_PRIMARY + r.HOP_DECIDING}


def test_graph_rule_needs_better_deciding_no_worse_primary_and_replication() -> None:
    held = _cmp(**{**NEUTRAL, "hop_recall_at_10": "better"})
    assert r.graph_arm_decision(held, _cmp(hop_recall_at_10="better"))["decision"] == "HOLD"
    assert r.graph_arm_decision(held, _cmp(hop_recall_at_10="better"))["candidate"] is True
    not_rep = r.graph_arm_decision(held, _cmp(hop_recall_at_10="worse"))
    assert (not_rep["decision"], not_rep["candidate"]) == ("HOLD", False)
    worse = _cmp(**{**NEUTRAL, "hop_recall_at_10": "better", "ndcg_at_10": "worse"})
    assert r.graph_arm_decision(worse, _cmp(hop_recall_at_10="better"))["decision"] == "REJECT"
    assert r.graph_arm_decision(_cmp(**NEUTRAL), _cmp(**NEUTRAL))["decision"] == "REJECT"
    # ndcg BETTER alone is not a graph deciding metric
    assert r.graph_arm_decision(_cmp(**{**NEUTRAL, "ndcg_at_10": "better"}), _cmp(ndcg_at_10="better"))["decision"] \
        == "REJECT"


def test_graph_component_blockers_reject_even_when_quality_passes() -> None:
    held = _cmp(**{**NEUTRAL, "multihop_success_at_10": "better"})
    good = {"judged_edge_precision_traversed": 0.93, "provenance_completeness": 1.0, "unsupported_edges": 0,
            "rebuild_byte_identical": True}
    assert r.graph_arm_decision(held, _cmp(multihop_success_at_10="better"), good)["candidate"] is True
    for bad in ({"judged_edge_precision_traversed": 0.89}, {"provenance_completeness": 0.99},
                {"unsupported_edges": 1}, {"rebuild_byte_identical": False}):
        out = r.graph_arm_decision(held, _cmp(multihop_success_at_10="better"), {**good, **bad})
        assert out["decision"] == "REJECT" and out["candidate"] is False


def test_rerank_rule_requires_licence() -> None:
    held = _cmp(**{**NEUTRAL, "ndcg_at_10": "better"})
    assert r.rerank_decision(held, _cmp(ndcg_at_10="better"), licence_verified=True)["candidate"] is True
    assert r.rerank_decision(held, _cmp(ndcg_at_10="better"), licence_verified=False)["decision"] == "REJECT"


def test_chunk_rule() -> None:
    held = _cmp(**{**NEUTRAL, "hop_recall_at_10": "better"})
    assert r.chunk_decision(held, _cmp(hop_recall_at_10="better"))["candidate"] is True
    assert r.chunk_decision(_cmp(**{**NEUTRAL, "hop_recall_at_5": "worse"}), {})["decision"] == "REJECT"
    # the cost note names the caller's change and never alters the decision (ESC-W9-2)
    sparse = r.chunk_decision(held, _cmp(hop_recall_at_10="better"), "serving cost of the changed sparse leg")
    passage = r.chunk_decision(held, _cmp(hop_recall_at_10="better"))
    assert (sparse["decision"], sparse["candidate"]) == (passage["decision"], passage["candidate"])
    assert "sparse leg" in sparse["reason"] and "passage index" in passage["reason"]


def _rates(fs_upper: float, fallback: float, fs: float = 0.0) -> dict:
    return {"false_sufficient_ci95": [0.0, fs_upper], "fallback_rate": fallback, "false_sufficient_rate": fs}


def test_sufficiency_rule() -> None:
    ok = {"held_out": _rates(0.09, 0.70), "w7s1": _rates(0.2, 0.9, fs=0.04)}
    out = r.suff_decision(ok)
    assert (out["decision"], out["candidate"]) == ("HOLD", True) and "owner decision" in out["escalation"]
    for bad in ({"held_out": _rates(0.11, 0.70)}, {"held_out": _rates(0.09, 0.76)}, {"w7s1": _rates(0.2, 0.9, 0.06)}):
        assert r.suff_decision({**ok, **bad})["decision"] == "REJECT"
    none = r.suff_decision(None)
    assert none["escalation"] == "no_sufficiency_policy_meets_the_declared_safety_bound"


def test_selection_keys_are_tuning_only_and_deterministic() -> None:
    keys = sorted((r.weight_select_key(w, v), w) for w, v in ((1.0, 0.6), (0.25, 0.6), (0.5, 0.55)))
    assert keys[0][1] == 0.25  # tie on tuning value -> smaller w
    a = r.suff_select_key((("s_rel", 1.0),), {"fallback_rate": 0.5}, 0.2)
    b = r.suff_select_key((("s_rel", 1.0), ("s_top1", 0.1)), {"fallback_rate": 0.5}, 0.9)
    assert a < b  # single signal preferred on a fallback tie
    cfg = {"passages": 3, "max_length": 256, "model": "m"}
    assert r.rerank_select_key(cfg, 0.7, 0) < r.rerank_select_key({**cfg, "passages": 8}, 0.7, 0)
    assert r.bm25_select_key(1.5, 0.75, 0.6) < r.bm25_select_key(0.9, 0.4, 0.6)
