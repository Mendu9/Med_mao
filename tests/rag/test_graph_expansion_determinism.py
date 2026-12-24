"""W4-J1-1 / G4-5: graph expansion must not depend on PYTHONHASHSEED.

`expand_via_graph` walked its BFS frontier as a `set[str]`, whose iteration order
is salted per process, and truncated at `max_nodes` - so which neighbours made
the cut, and in what order, changed from one process to the next. The fused
candidate tail inherited that (58/60 benchmark queries differed across processes).

These tests run the real function in fresh interpreters under different hash
seeds, on a graph built so that truncation bites on the second hop.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import networkx as nx
import pytest

from mao.rag.graph_builder import expand_via_graph

_REPO_ROOT = Path(__file__).resolve().parents[2]

_PROBE = r"""
import json, sys
import networkx as nx
from mao.rag.graph_builder import expand_via_graph

G = nx.MultiDiGraph()
seeds = [f"seed_{i}" for i in range(8)]
for s in seeds:
    for j in range(6):
        G.add_edge(s, f"{s}_n{j}", relation="co-occurs_with")
        for m in range(4):
            G.add_edge(f"{s}_n{j}", f"{s}_n{j}_m{m}", relation="co-occurs_with")
print(json.dumps(expand_via_graph(G, seeds, hops=2, max_nodes=30)))
"""


def _run_with_seed(seed: str) -> list[str]:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    out = subprocess.run(  # noqa: S603 - fixed argv, the current interpreter
        [sys.executable, "-c", _PROBE], cwd=str(_REPO_ROOT), env=env,
        capture_output=True, text=True, check=True, timeout=120,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("seeds", [("0", "1", "12345", "random")])
def test_expansion_is_identical_across_hash_seeds(seeds: tuple[str, ...]) -> None:
    runs = {seed: _run_with_seed(seed) for seed in seeds}
    first = runs[seeds[0]]
    assert len(first) == 30
    for seed, expanded in runs.items():
        assert expanded == first, f"PYTHONHASHSEED={seed} changed the expansion"


def test_frontier_is_walked_in_seed_order_then_discovery_order() -> None:
    G = nx.MultiDiGraph()
    G.add_edge("b", "b1")
    G.add_edge("a", "a1")
    G.add_edge("a", "a2")
    G.add_edge("a1", "a1x")
    G.add_edge("b1", "b1x")
    assert expand_via_graph(G, ["b", "a", "absent"], hops=2, max_nodes=50) == ["b1", "a1", "a2", "b1x", "a1x"]


def test_duplicate_seeds_are_walked_once() -> None:
    G = nx.MultiDiGraph()
    G.add_edge("a", "a1")
    assert expand_via_graph(G, ["a", "a"], hops=1) == ["a1"]


def test_truncation_keeps_the_first_max_nodes_in_walk_order() -> None:
    G = nx.MultiDiGraph()
    for j in range(5):
        G.add_edge("s", f"n{j}")
    assert expand_via_graph(G, ["s"], hops=1, max_nodes=3) == ["n0", "n1", "n2"]
