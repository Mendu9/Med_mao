"""Component promotion record: a PROPOSAL that names its evidence against every Promotion rule.

02_IMPLEMENTATION_PLAN "Promotion rules" are the checklist. A proposal is built only when every rule
has evidence; otherwise :func:`build_proposal` refuses. There is deliberately no ``apply``: inside a
wave nothing changes the request path (promoted package manifest, alias, ``PROMOTED_POLICY``). A
proposal is applied, if at all, by the Group-D Join after control-plane authorization, and its
rollback is the incumbent identity it names.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from mao.evallab.identity import parse, parse_decision, parse_experiment

PROMOTION_SCHEMA = "mao.evallab.promotion/1.0.0"
PROMOTION_RULES: tuple[tuple[str, str], ...] = (
    ("held_out_independent", "held-out benchmark data independent of implementation fixtures"),
    ("versioned", "versioned corpus/chunk/index/code/model/hardware/environment"),
    ("non_vacuity", "non-vacuity / mutation controls for the benchmark harness"),
    ("trust_safety_regression", "retained Phase-1 trust/safety regression gates green"),
    ("reproducible_manifests", "reproducible manifests"),
    ("pareto_with_rationale", "Pareto analysis with explicit selection rationale"),
    ("rollback_path", "rollback / fallback path"),
    ("one_candidate_per_role", "one canonical production candidate per role unless a second has a distinct purpose"),
)
STATE_PROPOSED = "PROPOSED"
OWNER_DECISION_ARENAS = frozenset({"sufficiency"})  # S1-E1 was an owner decision: escalate, never self-apply


class PromotionError(ValueError):
    """A promotion proposal lacks evidence for a rule, or claims more than a proposal."""


@dataclass(frozen=True)
class PromotionProposal:
    record_id: str  # decision:<id>
    experiment_id: str
    role: str
    candidate: str
    incumbent: str  # the rollback target
    evidence: Mapping[str, str]  # rule -> evidence pointer
    rationale: str
    escalation: str | None = None
    state: str = STATE_PROPOSED
    applies_at: str = "Group-D Join, after control-plane authorization"
    extra: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"schema": PROMOTION_SCHEMA, "record_id": self.record_id, "experiment_id": self.experiment_id,
                "role": self.role, "candidate": self.candidate, "incumbent": self.incumbent,
                "rollback": self.incumbent, "state": self.state, "applies_at": self.applies_at,
                "rules": [{"rule": r, "text": t, "evidence": self.evidence[r]} for r, t in PROMOTION_RULES],
                "rationale": self.rationale, "escalation": self.escalation, **dict(self.extra)}


def missing_rules(evidence: Mapping[str, str]) -> list[str]:
    return [r for r, _ in PROMOTION_RULES if not str(evidence.get(r) or "").strip()]


def build_proposal(*, record_id: str, experiment_id: str, arena: str, role: str, candidate: str, incumbent: str,
                   evidence: Mapping[str, str], rationale: str, extra: Mapping[str, Any] | None = None
                   ) -> PromotionProposal:
    parse_decision(record_id)
    parse_experiment(experiment_id)
    parse(candidate)
    parse(incumbent)
    if candidate == incumbent:
        raise PromotionError("a candidate cannot be promoted over itself")
    missing = missing_rules(evidence)
    if missing:
        raise PromotionError(f"no evidence for Promotion rules {missing}; refusing to propose")
    escalation = ("owner decision required (S1-E1 precedent): escalated to the control plane"
                  if arena in OWNER_DECISION_ARENAS else None)
    return PromotionProposal(record_id, experiment_id, role, candidate, incumbent, dict(evidence), rationale,
                             escalation=escalation, extra=dict(extra or {}))


def check_stored(data: Mapping[str, Any]) -> list[str]:
    """Problems with a stored proposal (used by the L9D test over reports/w9/lab/promotion/)."""
    out: list[str] = []
    if data.get("schema") != PROMOTION_SCHEMA:
        out.append("wrong schema")
    if data.get("state") != STATE_PROPOSED:
        out.append(f"state {data.get('state')!r}: inside a wave a promotion is only ever PROPOSED")
    rules = {r.get("rule"): r.get("evidence") for r in data.get("rules") or []}
    out += [f"rule {r} has no evidence" for r in missing_rules(rules)]
    if not data.get("rollback") or data.get("rollback") != data.get("incumbent"):
        out.append("rollback must be the incumbent identity")
    return out


__all__ = ["PROMOTION_RULES", "PROMOTION_SCHEMA", "STATE_PROPOSED", "PromotionError", "PromotionProposal",
           "build_proposal", "check_stored", "missing_rules"]
