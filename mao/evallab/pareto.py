"""Deterministic Pareto analysis over declared objectives.

A candidate is on the front iff no other candidate is at least as good on every objective and
strictly better on one. Objectives carry an explicit direction; a candidate missing an objective's
value is refused (an unmeasured cost is not a zero cost). The result is ordered by candidate id,
so the same inputs always give the same front and the same ``dominated_by`` map.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mao.evallab.metrics import HIGHER, LOWER


class ParetoError(ValueError):
    """Incomplete or inconsistent Pareto input."""


@dataclass(frozen=True)
class Objective:
    name: str
    direction: str

    def __post_init__(self) -> None:
        if self.direction not in (HIGHER, LOWER):
            raise ParetoError(f"objective {self.name}: direction must be {HIGHER!r} or {LOWER!r}")

    def at_least_as_good(self, a: float, b: float) -> bool:
        return a >= b if self.direction == HIGHER else a <= b

    def strictly_better(self, a: float, b: float) -> bool:
        return a > b if self.direction == HIGHER else a < b


def dominates(a: Mapping[str, float], b: Mapping[str, float], objectives: tuple[Objective, ...]) -> bool:
    return all(o.at_least_as_good(a[o.name], b[o.name]) for o in objectives) and any(
        o.strictly_better(a[o.name], b[o.name]) for o in objectives)


def pareto(points: Mapping[str, Mapping[str, float]], objectives: tuple[Objective, ...]) -> dict[str, Any]:
    if not objectives:
        raise ParetoError("at least one objective is required")
    for cid, values in points.items():
        missing = [o.name for o in objectives if o.name not in values or values[o.name] is None]
        if missing:
            raise ParetoError(f"candidate {cid} has no value for {missing}; an unmeasured objective is not zero")
    ids = sorted(points)
    dominated_by = {c: sorted(o for o in ids if o != c and dominates(points[o], points[c], objectives)) for c in ids}
    front = [c for c in ids if not dominated_by[c]]
    return {"objectives": [{"name": o.name, "direction": o.direction} for o in objectives],
            "points": {c: {o.name: points[c][o.name] for o in objectives} for c in ids},
            "front": front, "dominated_by": dominated_by}


__all__ = ["Objective", "ParetoError", "dominates", "pareto"]
