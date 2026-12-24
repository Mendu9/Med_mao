"""W7-S1 graph candidate: bounded, deterministic graph augmentation for the ablation arms.

Given the linked entities of a query (the seeds), each arm returns a DOCUMENT ranking with the
evidence that put every document there - provenance flows from graph edge to retrieved evidence:

``entity``  (arm C)  documents whose passages mention a seed; ranked by the number of distinct seeds
                     matched (desc), then doc_id.
``hop1``    (arm D)  plus documents holding the evidence sentences of edges seed -> neighbour; at most
                     ``max_neighbours`` neighbours, ranked by edge evidence count (desc) then id.
``hop2``    (arm E)  plus neighbours of the 1-hop set (at most ``max_neighbours`` per hop,
                     ``2 * max_neighbours`` in total, same order), documents holding those edges'
                     evidence.
Ties are broken by id only - no set iteration order reaches a ranking.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from mao.rag.graph_w7s1.build import Graph

ARMS = ("entity", "hop1", "hop2")


@dataclass
class GraphIndex:
    """Adjacency and evidence lookups over a built graph (read-only)."""

    graph: Graph
    adjacency: dict[str, dict[str, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        adjacency: dict[str, dict[str, int]] = defaultdict(dict)
        for (a, b), evidence in self.graph.edges.items():
            adjacency[a][b] = len(evidence)
            adjacency[b][a] = len(evidence)
        self.adjacency = dict(adjacency)

    def neighbours(self, entity: str, limit: int, exclude: set[str]) -> list[str]:
        ranked = sorted(((n, c) for n, c in self.adjacency.get(entity, {}).items() if n not in exclude),
                        key=lambda nc: (-nc[1], nc[0]))
        return [n for n, _ in ranked[:limit]]

    def entity_docs(self, entity: str) -> set[str]:
        return {self.graph.passage_doc[c] for c in self.graph.entity_passages.get(entity, set())}

    def edge_evidence(self, a: str, b: str) -> list[tuple[str, str]]:
        key = (a, b) if a <= b else (b, a)
        return [(e.doc_id, e.chunk_id) for e in self.graph.edges.get(key, [])]


@dataclass(frozen=True)
class Expansion:
    documents: tuple[str, ...]                      # ranked
    provenance: Mapping[str, tuple[str, ...]]       # doc_id -> why (entity:<id> / edge:<a>|<b>@<chunk>)
    seeds: tuple[str, ...]
    hop1: tuple[str, ...]
    hop2: tuple[str, ...]


def expand(index: GraphIndex, seeds: Iterable[str], arm: str, *, max_neighbours: int = 20) -> Expansion:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    seed_list = sorted(dict.fromkeys(s for s in seeds if s in index.graph.nodes))
    score: dict[str, tuple[int, int]] = {}
    why: dict[str, list[str]] = defaultdict(list)

    def credit(doc: str, tier: int, reason: str) -> None:
        tier_count = score.get(doc, (9, 0))
        best_tier = min(tier_count[0], tier)
        score[doc] = (best_tier, tier_count[1] + (1 if tier == best_tier else 0))
        why[doc].append(reason)

    for seed in seed_list:
        for doc in sorted(index.entity_docs(seed)):
            credit(doc, 0, f"entity:{seed}")
    hop1: list[str] = []
    hop2: list[str] = []
    if arm in ("hop1", "hop2"):
        seen = set(seed_list)
        candidates: dict[str, int] = defaultdict(int)
        for seed in seed_list:
            for n in index.neighbours(seed, max_neighbours, seen):
                candidates[n] += index.adjacency[seed][n]
        hop1 = [n for n, _ in sorted(candidates.items(), key=lambda nc: (-nc[1], nc[0]))[:max_neighbours]]
        for seed in seed_list:
            for n in hop1:
                for doc, chunk in index.edge_evidence(seed, n):
                    credit(doc, 1, f"edge:{seed}|{n}@{chunk}")
        if arm == "hop2":
            seen |= set(hop1)
            candidates2: dict[str, int] = defaultdict(int)
            for n in hop1:
                for m in index.neighbours(n, max_neighbours, seen):
                    candidates2[m] += index.adjacency[n][m]
            hop2 = [m for m, _ in sorted(candidates2.items(), key=lambda mc: (-mc[1], mc[0]))[:2 * max_neighbours]]
            for n in hop1:
                for m in hop2:
                    for doc, chunk in index.edge_evidence(n, m):
                        credit(doc, 2, f"edge:{n}|{m}@{chunk}")
    ranked = sorted(score, key=lambda d: (score[d][0], -score[d][1], d))
    return Expansion(tuple(ranked), {d: tuple(why[d]) for d in ranked}, tuple(seed_list), tuple(hop1), tuple(hop2))


def rrf_fuse(base: Sequence[str], graph_docs: Sequence[str], *, weight: float, k: int = 60) -> list[str]:
    """Weighted RRF of the control's document ranking and a graph document ranking (ties by doc id)."""
    score: dict[str, float] = defaultdict(float)
    for rank, doc in enumerate(base, start=1):
        score[doc] += 1.0 / (k + rank)
    for rank, doc in enumerate(graph_docs, start=1):
        score[doc] += weight / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))


__all__ = ["ARMS", "Expansion", "GraphIndex", "expand", "rrf_fuse"]
