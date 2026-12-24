"""Regression history: the incumbent per arena, in order, each point pinned to its source.

A point is (arena, stage, incumbent, benchmark, metric, value, source pin, JSON pointer). Points are
ordered by the declared stage order (baseline -> W4 -> W5 -> W6 -> W7 -> W7-S1 -> W9). A regression
is only ever computed between consecutive points of the SAME arena, benchmark and metric: numbers on
different benchmarks (title-derived benchmark_v1 vs the independent W7-S1 set) are shown side by
side, never subtracted.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import pairwise
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

STAGE_ORDER: tuple[str, ...] = ("baseline", "W4", "W5", "W6", "W7", "W7-S1", "W9")
HISTORY_SCHEMA = "mao.evallab.history/1.0.0"


class HistoryError(ValueError):
    """An unknown stage or an unpinned point."""


@dataclass(frozen=True)
class HistoryPoint:
    arena: str
    stage: str
    incumbent: str
    benchmark: str
    metric: str
    value: float
    source: Mapping[str, Any]  # SourcePin.as_dict()
    pointer: str  # RFC 6901 JSON pointer into the source
    note: str = ""
    direction: str = "higher"

    def __post_init__(self) -> None:
        if self.stage not in STAGE_ORDER:
            raise HistoryError(f"stage {self.stage!r} is not one of {STAGE_ORDER}")
        if self.direction not in ("higher", "lower"):
            raise HistoryError(f"direction {self.direction!r} must be 'higher' or 'lower'")
        if not self.source.get("sha256") or not self.pointer.startswith("/"):
            raise HistoryError("a history point must be pinned (source sha256 + JSON pointer)")

    def as_dict(self) -> dict[str, Any]:
        return {"arena": self.arena, "stage": self.stage, "incumbent": self.incumbent, "benchmark": self.benchmark,
                "metric": self.metric, "value": self.value, "source": dict(self.source), "pointer": self.pointer,
                "note": self.note, "direction": self.direction}


def ordered(points: Iterable[HistoryPoint]) -> list[HistoryPoint]:
    return sorted(points, key=lambda p: (p.arena, STAGE_ORDER.index(p.stage), p.benchmark, p.metric, p.incumbent))


def by_arena(points: Iterable[HistoryPoint]) -> dict[str, list[HistoryPoint]]:
    out: dict[str, list[HistoryPoint]] = defaultdict(list)
    for p in ordered(points):
        out[p.arena].append(p)
    return dict(out)


def regressions(points: Iterable[HistoryPoint], *, tolerance: float = 0.0) -> list[dict[str, Any]]:
    """Consecutive same-arena/benchmark/metric points where the later incumbent scores lower."""
    series: dict[tuple[str, str, str], list[HistoryPoint]] = defaultdict(list)
    for p in ordered(points):
        series[(p.arena, p.benchmark, p.metric)].append(p)
    out = []
    for (arena, bench, metric), pts in sorted(series.items()):
        for prev, cur in pairwise(pts):
            worse = (cur.value < prev.value - tolerance if cur.direction == "higher"
                     else cur.value > prev.value + tolerance)
            if worse:
                out.append({"arena": arena, "benchmark": bench, "metric": metric, "from": prev.stage,
                            "to": cur.stage, "before": prev.value, "after": cur.value,
                            "delta": round(cur.value - prev.value, 4)})
    return out


def document(points: Iterable[HistoryPoint]) -> dict[str, Any]:
    pts = ordered(points)
    return {"schema": HISTORY_SCHEMA, "stage_order": list(STAGE_ORDER),
            "arenas": {a: [p.as_dict() for p in ps] for a, ps in by_arena(pts).items()},
            "regressions": regressions(pts)}


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """RFC 6901 JSON pointer (``~1`` = '/', ``~0`` = '~')."""
    node = doc
    for raw in pointer.split("/")[1:]:
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            node = node[int(key)]
        elif isinstance(node, Mapping):
            node = node[key]
        else:
            raise HistoryError(f"pointer {pointer} walks past a leaf")
    return node


__all__ = ["HISTORY_SCHEMA", "STAGE_ORDER", "HistoryError", "HistoryPoint", "by_arena", "document", "ordered",
           "regressions", "resolve_pointer"]
