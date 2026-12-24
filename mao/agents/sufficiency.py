"""Retrieval sufficiency for the promoted package (G7-2; W7 successor S1, rule SUFFICIENCY + A3).

The promoted package serves no cross-encoder, so its scores are the fused (DBSF) scores of one
retriever - uncalibrated, so every such list is insufficient and every GraphRAG query reaches the
external literature fallback (G7-2). W7-S1 measured a calibrated alternative: deterministic signals
computed from exactly the served list the agent receives, and one declared threshold rule selected
to keep the false-sufficient rate within a declared bound while minimising external egress. It did
not reduce egress materially, so it is NOT promoted (owner decision S1-E1): ``PROMOTED_POLICY`` is
None, the fail-safe fallback stays, and the selected policy is kept as ``W7S1_CALIBRATED_POLICY``
for P2-14.

Pure: no I/O, no model, no network. It decides only whether local evidence is sufficient; the
fallback sinks, their authorisation and identifier refusal are unchanged and live elsewhere.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SIGNALS: tuple[str, ...] = ("s_top1", "s_gap", "s_rel", "s_corr", "s_cov")
SERVED_K = 5
CORROBORATION_FRACTION = 0.8
_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS: frozenset[str] = frozenset("""a an and are as at be been by can could do does for from had has have how
in into is it its may might of on or should than that the their there these this those to was were what
when where which while who whom why will with within without would patients patient study studies""".split())


def content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1}


def signals(query: str, scores: Sequence[float], texts: Sequence[str]) -> dict[str, float]:
    """The five declared signals over the served top-k (scores descending; texts aligned)."""
    top = [float(s) for s in scores[:SERVED_K]]
    docs = list(texts[:SERVED_K])
    if not top:
        return {name: 0.0 for name in SIGNALS}
    top1 = top[0]
    rest = top[1:]
    mean_rest = sum(rest) / len(rest) if rest else 0.0
    query_tokens = content_tokens(query)
    found = set().union(*(content_tokens(t) for t in docs)) if docs else set()
    return {
        "s_top1": top1,
        "s_gap": top1 - (top[1] if len(top) > 1 else 0.0),
        "s_rel": top1 / mean_rest if mean_rest > 0 else 0.0,  # undefined -> fails toward fallback
        "s_corr": float(sum(1 for s in top if top1 > 0 and s >= CORROBORATION_FRACTION * top1)),
        "s_cov": len(query_tokens & found) / len(query_tokens) if query_tokens else 0.0,
    }


@dataclass(frozen=True)
class Threshold:
    signal: str
    at_least: float

    def holds(self, values: Mapping[str, float]) -> bool:
        return values[self.signal] >= self.at_least


@dataclass(frozen=True)
class SufficiencyPolicy:
    """'Sufficient' iff every threshold holds (one threshold, or a conjunction of two)."""

    policy_id: str
    thresholds: tuple[Threshold, ...]
    calibration: str  # where it was calibrated and how
    package_digest: str = ""  # the retrieval package whose served lists it was calibrated on ("" = unbound)
    served_k: int = SERVED_K  # the served list size it was calibrated on

    def sufficient(self, values: Mapping[str, float]) -> bool:
        return bool(self.thresholds) and all(t.holds(values) for t in self.thresholds)

    def as_dict(self) -> dict[str, Any]:
        return {"policy_id": self.policy_id, "calibration": self.calibration,
                "thresholds": [{"signal": t.signal, "at_least": t.at_least} for t in self.thresholds]}


#: The policy the W7-S1 calibration selected (reports/w7s1/sufficiency/calibration.json, rule
#: SUFFICIENCY + A3): 0/19 tuning false-sufficient at the lowest tuning fallback rate. Held-out (n=34):
#: false-sufficient 1/22, fallback 0.97, 0/12 sufficient lists recognised. Kept as evidence and as the
#: P2-14 starting point; NOT promoted (owner decision S1-E1).
W7S1_CALIBRATED_POLICY = SufficiencyPolicy(
    policy_id="w7s1-s_rel-1.9076",
    thresholds=(Threshold("s_rel", 1.9075557885672376),),
    calibration="W7-S1 evalset 435b668f tuning split; FS bound 0.05; mao-retrieval@1.0.0 served top-5",
    package_digest="b00a8ef71ab0de664b2aab0c49f6d9e6d0ee3e8fdb7986207d55429f62f5af25",
    served_k=5,
)

#: The policy the request path applies. ``None`` (owner decision S1-E1, W7-S1): package confidence
#: stays uncalibrated, every package list is insufficient and the literature fallback runs through
#: its authorised sinks. Calibrated sufficiency is routed to P2-14 (larger independent set).
PROMOTED_POLICY: SufficiencyPolicy | None = None


def sufficient_for_package(query: str, ranked: Sequence[Any], policy: SufficiencyPolicy | None = None, *,
                           package_digest: str | None = None, served_k: int | None = None) -> bool:
    """Apply the calibrated policy to the served RankedChunk list (score + text), or refuse sufficiency.

    Outside what was calibrated the list stays insufficient: a list shorter than the calibrated
    size, a serving configuration with another list size (``served_k``), or a retrieval package
    other than the one the policy is bound to (``package_digest``) - its scores are on another scale.
    """
    chosen = PROMOTED_POLICY if policy is None else policy
    if chosen is None or len(ranked) < chosen.served_k:
        return False
    if served_k is not None and served_k != chosen.served_k:
        return False
    if chosen.package_digest and package_digest != chosen.package_digest:
        return False
    values = signals(query, [float(getattr(r, "score", 0.0)) for r in ranked],
                     [str(getattr(r, "text", "")) for r in ranked])
    return chosen.sufficient(values)


__all__ = ["PROMOTED_POLICY", "SIGNALS", "W7S1_CALIBRATED_POLICY", "SufficiencyPolicy", "Threshold", "content_tokens",
           "signals", "sufficient_for_package"]
