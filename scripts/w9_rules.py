"""W9 / L9R: the selection and decision rules, declared before any W9 arm, signal or metric is computed.

Every rule is the resolution's (W9_RESOLVED_EXECUTION.yaml ``residuals``) restated as a pure function, so
each residual's decision is applied mechanically from its measured evidence (tests). Committed before the
first W9 measurement; the EXP-1 records cite this commit as ``selection_rule_declared_at``.

Shared vocabulary:
* a *comparison* is ``mao.eval``-style paired bootstrap output: {"metric", "delta", "ci95", "verdict"} with
  verdict in better / worse / inconclusive (``scripts.w7s1_common.paired``);
* *held-out* comparisons decide; *tuning* only selects; the W7-S1 set only CONFIRMS (never selects);
* latency / cost criteria are measured only in the Join serial window (S1): a candidate that passes every
  quality criterion is HOLD with destination "Join window", never PROMOTE inside W9.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

HOP_PRIMARY = ("ndcg_at_10", "hop_recall_at_5", "hop_recall_at_10")
HOP_DECIDING = ("hop_recall_at_10", "multihop_success_at_10")
JOIN_WINDOW = "Group-D Join serial measurement window (S1)"

# --------------------------------------------------------------------------- R_SUFF

SUFF_TUNING_FS_MAX = 0.05
SUFF_HELD_FS_UPPER_MAX = 0.10
SUFF_HELD_FALLBACK_MAX = 0.75
SUFF_REPLICATION_FS_MAX = 0.05
S1_POLICY = (("s_rel", 1.9076),)  # W7S1_CALIBRATED_POLICY, evaluated unchanged as an external replication


def suff_select_key(policy: Sequence[tuple[str, float]], tuning: Mapping[str, Any], margin: float) -> tuple[Any, ...]:
    """Among policies with tuning FS <= 0.05: minimum tuning fallback, then single-signal, larger margin, id."""
    return (tuning["fallback_rate"], len(policy), -margin, repr(tuple(policy)))


def suff_decision(selected: Mapping[str, Any] | None) -> dict[str, Any]:
    """``selected`` = {"held_out": evaluate(...), "w7s1": evaluate(...)} of the selected policy, or None."""
    if selected is None:
        return {"decision": "REJECT", "candidate": False,
                "escalation": "no_sufficiency_policy_meets_the_declared_safety_bound",
                "reason": f"no single or two-signal policy has tuning false-sufficient <= {SUFF_TUNING_FS_MAX}"}
    held, w7 = selected["held_out"], selected["w7s1"]
    checks = {
        "held_out_fs_wilson_upper_le_0.10": held["false_sufficient_ci95"][1] <= SUFF_HELD_FS_UPPER_MAX,
        "held_out_fallback_le_0.75": held["fallback_rate"] <= SUFF_HELD_FALLBACK_MAX,
        "replicates_w7s1_fs_le_0.05": w7["false_sufficient_rate"] <= SUFF_REPLICATION_FS_MAX,
    }
    if all(checks.values()):
        return {"decision": "HOLD", "candidate": True, "checks": checks,
                "escalation": "sufficiency candidate: PROMOTED_POLICY is an owner decision (S1-E1); control plane",
                "reason": "promotion CANDIDATE by the declared rule; PROMOTED_POLICY unchanged in W9"}
    return {"decision": "REJECT", "candidate": False, "checks": checks,
            "reason": "selected policy fails " + ", ".join(k for k, v in checks.items() if not v)}


# --------------------------------------------------------------------------- comparison helpers


def _verdicts(comparisons: Mapping[str, Mapping[str, Any]], metrics: Sequence[str]) -> dict[str, str]:
    return {m: str(comparisons[m]["verdict"]) for m in metrics if m in comparisons}


def quality_gate(held: Mapping[str, Mapping[str, Any]], better_on: Sequence[str],
                 none_worse: Sequence[str]) -> dict[str, Any]:
    better = [m for m, v in _verdicts(held, better_on).items() if v == "better"]
    worse = [m for m, v in _verdicts(held, none_worse).items() if v == "worse"]
    return {"better_on": better, "worse_on": worse, "passes": bool(better) and not worse}


def replicates(w7s1: Mapping[str, Mapping[str, Any]], metrics: Sequence[str]) -> bool:
    """Replication on the W7-S1 set: the held-out BETTER metric(s) move in the same direction (delta > 0)."""
    return bool(metrics) and all(float(w7s1[m]["delta"]) > 0 for m in metrics)


def _decide(gate: Mapping[str, Any], replicated: bool, blockers: Sequence[str], cost_note: str) -> dict[str, Any]:
    if blockers:
        return {"decision": "REJECT", "candidate": False, "gate": dict(gate), "replicated": replicated,
                "reason": "; ".join(blockers)}
    if not gate["passes"]:
        why = (f"WORSE on {gate['worse_on']}" if gate["worse_on"] else
               "no held-out BETTER on a deciding metric")
        return {"decision": "REJECT", "candidate": False, "gate": dict(gate), "replicated": replicated, "reason": why}
    if not replicated:
        return {"decision": "HOLD", "candidate": False, "gate": dict(gate), "replicated": False,
                "reason": "held-out quality passes but does not replicate in direction on the W7-S1 set"}
    return {"decision": "HOLD", "candidate": True, "gate": dict(gate), "replicated": True,
            "reason": f"quality criteria pass and replicate; {cost_note} pending the {JOIN_WINDOW}; "
                      "PROMOTE-PROPOSED only after it is met"}


# --------------------------------------------------------------------------- R_ARMC / R_GRAPH

ARMC_WEIGHTS = (0.25, 0.5, 1.0)
ARMC_MAX_ADDED_P50_S = 1.0
GRAPH_EDGE_PRECISION_MIN = 0.90


def weight_select_key(weight: float, tuning_gold_hop_recall_at_10: float) -> tuple[float, float]:
    """W7-S1 rule: max TUNING hop-recall@10 with GOLD relevance only; ties -> smaller w."""
    return (-tuning_gold_hop_recall_at_10, weight)


def graph_arm_decision(held: Mapping[str, Mapping[str, Any]], w7s1: Mapping[str, Mapping[str, Any]],
                       component: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """W7-S1 GRAPH-DECISION rule (arm C: component None; arms D/E: the rebuilt graph's component evidence)."""
    gate = quality_gate(held, HOP_DECIDING, HOP_PRIMARY + HOP_DECIDING)
    blockers: list[str] = []
    if component is not None:
        if float(component["judged_edge_precision_traversed"]) < GRAPH_EDGE_PRECISION_MIN:
            blockers.append(f"judged edge precision {component['judged_edge_precision_traversed']} < "
                            f"{GRAPH_EDGE_PRECISION_MIN} for traversed edge types")
        if float(component["provenance_completeness"]) != 1.0:
            blockers.append("provenance completeness != 1.0")
        if int(component["unsupported_edges"]) != 0:
            blockers.append(f"{component['unsupported_edges']} unsupported edges")
        if not component["rebuild_byte_identical"]:
            blockers.append("rebuild is not byte-identical")
    return _decide(gate, replicates(w7s1, gate["better_on"]), blockers,
                   f"p50 added latency <= {ARMC_MAX_ADDED_P50_S} s")


# --------------------------------------------------------------------------- R_RERANK

RERANK_TOP_DOCS = 20
RERANK_PASSAGES = (3, 8)
RERANK_MAX_LENGTHS = (256, 512)
RERANK_P50_MAX_S = 3.0
RERANK_P95_MAX_S = 6.0


def rerank_select_key(config: Mapping[str, Any], tuning_ndcg_at_10: float, model_rank: int) -> tuple[Any, ...]:
    """Max TUNING nDCG@10 (gold relevance only); ties -> fewer passages, shorter length, smaller model."""
    return (-tuning_ndcg_at_10, config["passages"], config["max_length"], model_rank, config["model"])


def rerank_decision(held: Mapping[str, Mapping[str, Any]], w7s1: Mapping[str, Mapping[str, Any]],
                    licence_verified: bool) -> dict[str, Any]:
    gate = quality_gate(held, ("ndcg_at_10", "hop_recall_at_10"), HOP_PRIMARY + HOP_DECIDING)
    blockers = [] if licence_verified else ["licence not verified from the model card at a pinned revision"]
    return _decide(gate, replicates(w7s1, gate["better_on"]), blockers,
                   f"acceptable cost (p50 <= {RERANK_P50_MAX_S} s, p95 <= {RERANK_P95_MAX_S} s added per query)")


# --------------------------------------------------------------------------- R_CHUNK

CHUNK_PRIMARY = ("ndcg_at_10", "hop_recall_at_10")
BM25_K1 = (0.9, 1.2, 1.5, 2.0)
BM25_B = (0.4, 0.6, 0.75, 0.9)


def chunk_decision(held: Mapping[str, Mapping[str, Any]], w7s1: Mapping[str, Mapping[str, Any]],
                   cost_note: str = "serving cost of the passage index") -> dict[str, Any]:
    """A chunking/passage change is a CANDIDATE only if BETTER on a primary held-out metric, none WORSE, replicated.
    It would be a NEW package version (mao-retrieval@1.1.0 candidate manifest) - never an edit of 1.0.0.
    ``cost_note`` names the serving cost still pending for the caller's change (it does not affect the decision)."""
    gate = quality_gate(held, CHUNK_PRIMARY, HOP_PRIMARY + HOP_DECIDING)
    return _decide(gate, replicates(w7s1, gate["better_on"]), [], cost_note)


def bm25_select_key(k1: float, b: float, tuning_ndcg_at_10: float) -> tuple[float, float, float]:
    """W4-A2-1 re-test: max TUNING nDCG@10 (gold relevance only); ties -> the incumbent-nearest (k1, b)."""
    return (-tuning_ndcg_at_10, abs(k1 - 1.5) + abs(b - 0.75), k1)


__all__ = ["ARMC_MAX_ADDED_P50_S", "ARMC_WEIGHTS", "BM25_B", "BM25_K1", "CHUNK_PRIMARY", "GRAPH_EDGE_PRECISION_MIN",
           "HOP_DECIDING", "HOP_PRIMARY", "JOIN_WINDOW", "RERANK_MAX_LENGTHS", "RERANK_P50_MAX_S", "RERANK_P95_MAX_S",
           "RERANK_PASSAGES", "RERANK_TOP_DOCS", "S1_POLICY", "SUFF_HELD_FALLBACK_MAX", "SUFF_HELD_FS_UPPER_MAX",
           "SUFF_REPLICATION_FS_MAX", "SUFF_TUNING_FS_MAX", "bm25_select_key", "chunk_decision", "graph_arm_decision",
           "quality_gate", "replicates", "rerank_decision", "rerank_select_key", "suff_decision", "suff_select_key",
           "weight_select_key"]
