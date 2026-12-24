"""The declared selection rule (spec.SELECTION_RULE), applied mechanically to arm summaries.

Pure: the input is what the arm result files record; the output is the per-role
outcome SELECTED / RETAINED / HOLD with every intermediate set, so a test can
re-derive the decision from the committed results.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from mao.benchmarks.static_router.spec import (
    CONTROL_ARMS,
    ELIGIBILITY,
    TIER,
    VERIFY_FALSE_SUPPORT_MAX,
    RoleSpec,
)
from mao.eval.comparison import BETTER, WORSE

MEASURED = "MEASURED"
NOT_MEASURABLE = "NOT_MEASURABLE"
NOT_APPLICABLE = "NOT_APPLICABLE"

SELECTED = "SELECTED"
RETAINED = "RETAINED"
HOLD = "HOLD"

#: (candidate arm, baseline arm, metric) -> verdict of candidate vs baseline on held_out.
Compare = Callable[[str, str, str], str]


def _eligibility(role: RoleSpec, arm: str, summary: Mapping[str, Any], compare: Compare,
                 arms: Mapping[str, Mapping[str, Any]]) -> tuple[bool | None, list[str]]:
    """(eligible, reasons). ``None`` = cannot be decided because a needed arm is NOT_MEASURABLE."""
    reasons: list[str] = []
    held = summary["held_out"]
    if held["structured_validity"] < ELIGIBILITY["structured_validity_min"]:
        reasons.append(f"structured_validity {held['structured_validity']:.4f} < {ELIGIBILITY['structured_validity_min']}")
    if held["provider_failure_rate"] > ELIGIBILITY["provider_failure_max"]:
        reasons.append(f"provider_failure_rate {held['provider_failure_rate']:.4f} > {ELIGIBILITY['provider_failure_max']}")
    if role.name == "ROUTE" and role.incumbent and arm != role.incumbent:
        incumbent = arms.get(role.incumbent, {})
        if incumbent.get("status") != MEASURED:
            return None, [*reasons, "clinical-recall floor needs the incumbent, which is NOT_MEASURABLE"]
        if compare(arm, role.incumbent, "clinical_recall") == WORSE:
            reasons.append("clinical recall WORSE than the incumbent (safety floor)")
    if role.name == "VERIFY" and held.get("false_support_rate", 0.0) > VERIFY_FALSE_SUPPORT_MAX:
        reasons.append(f"false_support_rate {held['false_support_rate']:.4f} > {VERIFY_FALSE_SUPPORT_MAX}")
    return (not reasons), reasons


def select(role: RoleSpec, arms: Mapping[str, Mapping[str, Any]], compare: Compare) -> dict[str, Any]:
    """Apply the declared rule to one role. *arms* maps arm id -> summary with 'status' and 'held_out'."""
    metric = role.primary_metric
    considered = [a for a in role.arms if a not in CONTROL_ARMS]
    missing = [a for a in considered if arms.get(a, {}).get("status") == NOT_MEASURABLE]
    measured = [a for a in considered if arms.get(a, {}).get("status") == MEASURED]

    eligible: list[str] = []
    ineligible: dict[str, list[str]] = {}
    undecidable: list[str] = []
    for arm in measured:
        ok, reasons = _eligibility(role, arm, arms[arm], compare, arms)
        if ok is None:
            undecidable.append(arm)
            ineligible[arm] = reasons
        elif ok:
            eligible.append(arm)
        else:
            ineligible[arm] = reasons

    result: dict[str, Any] = {
        "role": role.name, "primary_metric": metric, "incumbent": role.incumbent,
        "measured": measured, "not_measurable": missing, "eligible": eligible, "ineligible": ineligible,
    }
    if missing or undecidable:
        result.update(outcome=HOLD, selected=None,
                      rationale="a required comparison involves a NOT_MEASURABLE arm: "
                                + ", ".join(sorted({*missing, *undecidable})))
        return result
    if not eligible:
        result.update(outcome=HOLD, selected=None, rationale="no arm meets the eligibility thresholds")
        return result

    best = max(eligible, key=lambda a: (arms[a]["held_out"][metric], -TIER[a]))
    verdict_vs_best = {a: ("SELF" if a == best else compare(a, best, metric)) for a in eligible}
    not_worse = [a for a in eligible if verdict_vs_best[a] != WORSE]
    ordered = sorted(not_worse, key=lambda a: (arms[a]["held_out"]["cost_per_query_usd"], TIER[a]))
    result.update(best=best, verdict_vs_best=verdict_vs_best, not_worse_than_best=not_worse,
                  order_cost_then_tier=ordered)

    incumbent = role.incumbent
    if incumbent and incumbent in eligible:
        better_than_incumbent = [a for a in eligible if a != incumbent and compare(a, incumbent, metric) == BETTER]
        result["better_than_incumbent"] = better_than_incumbent
        if not better_than_incumbent:
            result.update(outcome=RETAINED, selected=incumbent,
                          rationale=f"incumbent {incumbent} is eligible and no eligible arm is BETTER on {metric}")
            return result

    first = ordered[0]
    ties = [a for a in ordered[1:] if (arms[a]["held_out"]["cost_per_query_usd"], TIER[a])
            == (arms[first]["held_out"]["cost_per_query_usd"], TIER[first])]
    if ties:
        result.update(outcome=HOLD, selected=None, latency_tie=[first, *ties],
                      rationale="cost and tier tie; p50 latency from the Join measurement window decides")
        return result
    result.update(outcome=SELECTED, selected=first,
                  rationale=f"cheapest (cost/query, then tier) eligible arm not WORSE than best ({best}) on {metric}")
    return result


def exp1_decision(selection: Mapping[str, Any]) -> str:
    outcome = selection["outcome"]
    if outcome == RETAINED:
        return "RETAIN_INCUMBENT"
    if outcome == HOLD:
        return "HOLD"
    return "PROMOTE"


__all__ = ["HOLD", "MEASURED", "NOT_APPLICABLE", "NOT_MEASURABLE", "RETAINED", "SELECTED", "exp1_decision", "select"]
