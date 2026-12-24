"""The GraphRAG fusion-stage ablation harness, offline, with doubles only.

The harness is run for real exactly once, serially, from the primary checkout at
J1. Everything that can be proven before that run is proven here, against the
REAL ``retrieve()`` with every leg replaced by a double — and with ``rerank``
replaced by a double that fails the test if it is ever called, because the
whole point of the fusion sentinel is that the 2.2GB reranker never loads:

* each arm patches exactly the pipeline attribute it claims, and restores every
  attribute to the identical object afterwards, even on error;
* the fusion list is captured and the query stops there: no rerank, no MMR, no
  cache write, observer restored;
* a query that never reaches the fusion observation (a cache hit) fails loudly;
* unknown arms and a set MAO_DISABLE_RERANKER are refused before anything runs;
* the output shape and the arm fingerprint are stable;
* the reproduction check against a baseline checkpoint is exact.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

import mao.rag.retrieval.pipeline as pipeline
from mao.eval.comparison import INCUMBENT_SUBSET_ID
from mao.eval.run_record import FULL_SET, QuerySubset
from scripts import run_fusion_ablation as abl
from tests.eval.test_run_record import _benchmark

LEGS = (
    "embed_query", "_vector_search", "_bm25_search", "extract_entities", "load_graph",
    "expand_via_graph", "_entity_search", "_expand_query", "rerank", "_mmr_dedup", "_cache",
)

DENSE = [
    {"chunk_id": "d1", "doc_id": "PMC0000001", "text": "amyloid plaques", "score": 0.9},
    {"chunk_id": "d2", "doc_id": "PMC0000100", "text": "tau tangles", "score": 0.8},
]
SPARSE = [
    {"chunk_id": "s1", "source": "https://x/PMC0000002", "text": "bm25 hit", "score": 7.0},
    {"chunk_id": "s2", "source": "no-pmc-id-here", "text": "unplaceable", "score": 6.0},
]
GRAPH_CHUNK = {"chunk_id": "g1", "doc_id": "PMC0000003", "text": "graph hit", "score": 0.5}


class RecordingCache:
    def __init__(self) -> None:
        self.gets: list[str] = []
        self.sets: list[str] = []
        self.clears = 0

    def make_key(self, *args: object, **kwargs: object) -> str:
        return "vector-key"

    def make_semantic_key(self, *args: object, **kwargs: object) -> str:
        return "semantic-key"

    def get(self, key: str) -> None:
        self.gets.append(key)
        return None

    def set(self, key: str, value: object) -> None:
        self.sets.append(key)

    def clear(self) -> None:
        self.clears += 1


class Calls:
    def __init__(self) -> None:
        self.vector_queries: list[str] = []
        self.bm25_calls = 0
        self.expand_calls: list[dict[str, Any]] = []
        self.entity_calls = 0


def _never(*args: object, **kwargs: object) -> Any:
    raise AssertionError("the reranker stage was reached; the fusion sentinel must stop the query first")


@pytest.fixture()
def legs(monkeypatch: pytest.MonkeyPatch) -> Calls:
    calls = Calls()
    graph = nx.MultiDiGraph()
    graph.add_edge("amyloid", "tau", relation="co-occurs_with", edge_type="co-occurrence")

    def vector_search(query: str, n: int) -> list[dict[str, Any]]:
        calls.vector_queries.append(query)
        return [dict(c) for c in DENSE]

    def bm25_search(query: str, n: int) -> list[dict[str, Any]]:
        calls.bm25_calls += 1
        return [dict(c) for c in SPARSE]

    def expand_via_graph(G: Any, seeds: list[str], hops: int = 2, max_nodes: int = 50,
                         max_depth: int | None = None) -> list[str]:
        calls.expand_calls.append({"hops": hops, "max_nodes": max_nodes, "max_depth": max_depth})
        return ["tau"]

    def entity_search(entities: list[str], limit: int) -> list[dict[str, Any]]:
        calls.entity_calls += 1
        return [dict(GRAPH_CHUNK)]

    monkeypatch.setattr(pipeline, "_cache", RecordingCache())
    monkeypatch.setattr(pipeline, "embed_query", lambda query: [0.1, 0.2])
    monkeypatch.setattr(pipeline, "_vector_search", vector_search)
    monkeypatch.setattr(pipeline, "_bm25_search", bm25_search)
    monkeypatch.setattr(pipeline, "extract_entities", lambda text: [("amyloid", "CHEMICAL")])
    monkeypatch.setattr(pipeline, "load_graph", lambda: graph)
    monkeypatch.setattr(pipeline, "expand_via_graph", expand_via_graph)
    monkeypatch.setattr(pipeline, "_entity_search", entity_search)
    monkeypatch.setattr(pipeline, "_expand_query", lambda query: query + " expanded")
    monkeypatch.setattr(pipeline, "rerank", _never)
    monkeypatch.setattr(pipeline, "_mmr_dedup", _never)
    monkeypatch.setattr(pipeline, "_stage_observer", None)
    monkeypatch.delenv("MAO_DISABLE_RERANKER", raising=False)
    monkeypatch.delenv("MAO_RUN_ID", raising=False)
    return calls


def _snapshot() -> dict[str, Any]:
    return {name: getattr(pipeline, name) for name in LEGS}


# --------------------------------------------------------------------------- arms


@pytest.mark.parametrize("arm", abl.ARM_ORDER)
def test_each_arm_patches_exactly_what_it_claims_and_restores(legs: Calls, arm: str) -> None:
    before = _snapshot()
    claimed = {attr for attr, _ in abl.ARMS[arm].patches}
    with abl.apply_arm(arm, pipeline):
        during = _snapshot()
        changed = {name for name in LEGS if during[name] is not before[name]}
        assert changed == claimed
    after = _snapshot()
    assert all(after[name] is before[name] for name in LEGS)


def test_an_arm_is_restored_even_when_the_body_raises(legs: Calls) -> None:
    before = _snapshot()
    with pytest.raises(RuntimeError, match="boom"), abl.apply_arm("dense_only", pipeline):
        raise RuntimeError("boom")
    assert all(getattr(pipeline, name) is before[name] for name in LEGS)


def test_the_declared_arms_are_exactly_the_contract_arms() -> None:
    assert abl.ARM_ORDER == ("incumbent", "no_graph", "graph_1hop", "no_expansion", "dense_only")
    assert abl.ARMS["incumbent"].patches == ()
    assert {a for a, _ in abl.ARMS["no_graph"].patches} == {"load_graph"}
    assert {a for a, _ in abl.ARMS["graph_1hop"].patches} == {"expand_via_graph"}
    assert {a for a, _ in abl.ARMS["no_expansion"].patches} == {"_expand_query"}
    assert {a for a, _ in abl.ARMS["dense_only"].patches} == {"_bm25_search"}


def _capture(arm: str) -> abl.FusionObservation:
    with abl.apply_arm(arm, pipeline):
        return abl.capture_fusion(pipeline, "amyloid in alzheimer", domain="alzheimers", top_n=20)


def test_incumbent_fuses_every_leg(legs: Calls) -> None:
    obs = _capture("incumbent")
    assert set(obs.ranking) == {"PMC0000001", "PMC0000100", "PMC0000002", "PMC0000003"}
    assert obs.n_unplaceable == 1 and obs.n_chunks == 5
    assert legs.vector_queries == ["amyloid in alzheimer expanded"]
    assert legs.expand_calls == [{"hops": 2, "max_nodes": 30, "max_depth": None}]


def test_no_graph_skips_traversal_and_entity_search_but_keeps_expansion(legs: Calls) -> None:
    obs = _capture("no_graph")
    assert legs.expand_calls == [] and legs.entity_calls == 0
    assert "PMC0000003" not in obs.ranking
    assert legs.vector_queries == ["amyloid in alzheimer expanded"]


def test_graph_1hop_forces_one_hop_and_keeps_max_nodes(legs: Calls) -> None:
    _capture("graph_1hop")
    assert legs.expand_calls == [{"hops": 1, "max_nodes": 30, "max_depth": None}]


def test_no_expansion_sends_the_raw_query(legs: Calls) -> None:
    _capture("no_expansion")
    assert legs.vector_queries == ["amyloid in alzheimer"]


def test_dense_only_drops_the_sparse_leg(legs: Calls) -> None:
    obs = _capture("dense_only")
    assert "PMC0000002" not in obs.ranking and obs.n_unplaceable == 0
    assert legs.bm25_calls == 0


# --------------------------------------------------------------------------- the sentinel


def test_fusion_is_captured_and_nothing_after_it_runs(legs: Calls) -> None:
    obs = _capture("incumbent")
    assert obs.elapsed_ms >= 0.0
    assert pipeline._stage_observer is None
    assert pipeline._cache.sets == []  # type: ignore[attr-defined]


def test_a_query_that_never_reaches_fusion_fails_loudly(legs: Calls, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cache hit returns before fusion; recording it as a measurement would be silent garbage."""
    class HitCache(RecordingCache):
        def get(self, key: str) -> list[str]:
            return ["cached"]

    monkeypatch.setattr(pipeline, "_cache", HitCache())
    with pytest.raises(abl.HarnessError, match="fusion"):
        abl.capture_fusion(pipeline, "q", domain="alzheimers", top_n=20)
    assert pipeline._stage_observer is None


def test_only_the_private_sentinel_is_caught(legs: Calls, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(query: str, n: int) -> list[dict[str, Any]]:
        raise ValueError("dense leg broke")

    monkeypatch.setattr(pipeline, "_vector_search", broken)
    with pytest.raises(ValueError, match="dense leg broke"):
        abl.capture_fusion(pipeline, "q", domain="alzheimers", top_n=20)
    assert pipeline._stage_observer is None


# --------------------------------------------------------------------------- refusals


def test_unknown_arm_is_refused() -> None:
    with pytest.raises(abl.AblationRefused, match="unknown arm"):
        abl.validate_request(["incumbent", "graph_2hop"], env={})


def test_duplicate_arm_is_refused() -> None:
    with pytest.raises(abl.AblationRefused, match="duplicate"):
        abl.validate_request(["incumbent", "incumbent"], env={})


def test_a_set_disable_reranker_is_refused() -> None:
    """It silently changes the default top_n from reranker_top_n to 40."""
    with pytest.raises(abl.AblationRefused, match="MAO_DISABLE_RERANKER"):
        abl.validate_request(["incumbent"], env={"MAO_DISABLE_RERANKER": "1"})
    with pytest.raises(abl.AblationRefused, match="MAO_DISABLE_RERANKER"):
        abl.validate_request(["incumbent"], env={"MAO_DISABLE_RERANKER": "0"})


def test_main_refuses_before_pinning_or_importing(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_run(threads: int) -> Any:
        raise AssertionError("threads were pinned before the request was validated")

    monkeypatch.setattr(abl, "_pin_and_read_threads", must_not_run)
    assert abl.main(["--arms", "incumbent,bogus"]) == 2
    monkeypatch.setenv("MAO_DISABLE_RERANKER", "1")
    assert abl.main(["--arms", "incumbent"]) == 2


def test_main_refuses_a_linked_worktree_without_the_explicit_flag(
    legs: Calls, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(abl, "_pin_and_read_threads", lambda threads: ("4", 4, "cpu"))
    monkeypatch.setattr(abl, "_workspace_kind", lambda: "linked-worktree")
    monkeypatch.setattr(abl, "load_benchmark", lambda path: _benchmark(n_tuning=2, n_held_out=2))
    assert abl.main(["--full", "--arms", "incumbent", "--out-dir", str(tmp_path)]) == 2
    assert not (tmp_path / "ablation.json").exists()


# --------------------------------------------------------------------------- whole run


def _run(tmp_path: Path, arms: tuple[str, ...] = abl.ARM_ORDER, benchmark: Any = None,
         baseline: Path | None = None) -> dict[str, Any]:
    bench = benchmark or _benchmark(n_tuning=3, n_held_out=3)
    subset = QuerySubset.whole_set(bench) if benchmark is None else QuerySubset.stratified_id_prefix(
        bench, n_tuning=44, n_held_out=16)
    return abl.run_ablation(
        arms, subset.restrict(bench), subset, module=pipeline, out_dir=tmp_path, top_n=20, warmup=1,
        provenance={"git_sha": "test", "top_n": 20}, baseline_checkpoint=baseline,
        generated_utc="2026-09-23T00:00:00+00:00",
    )


def test_a_whole_run_writes_the_declared_shape_and_no_cache_entry(legs: Calls, tmp_path: Path) -> None:
    result = _run(tmp_path)
    written = json.loads((tmp_path / "ablation.json").read_text(encoding="utf-8"))
    assert written == json.loads(json.dumps(result))
    assert set(written) == {
        "schema", "generated_utc", "arm_fingerprint", "arms", "subset", "benchmark", "known_bias",
        "provenance", "results", "comparisons", "reproduction_check", "notes",
    }
    assert written["schema"] == abl.ABLATION_SCHEMA
    assert written["arm_fingerprint"] == abl.arm_fingerprint(abl.ARM_ORDER)
    assert [a["name"] for a in written["arms"]] == list(abl.ARM_ORDER)
    assert written["subset"]["subset_id"] == FULL_SET
    assert written["known_bias"]
    for arm in abl.ARM_ORDER:
        entry = written["results"][arm]
        assert entry["report"]["stage"] == "fusion"
        assert entry["latency"]["measure"].startswith("fusion observation, CUMULATIVE from retrieve() start")
        lines = (tmp_path / f"{arm}.checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 6
        assert all("fusion_docs" in json.loads(line) for line in lines)
    pairs = {(c["baseline"], c["candidate"]) for c in written["comparisons"]}
    assert pairs == {
        ("incumbent", "no_graph"), ("incumbent", "graph_1hop"), ("incumbent", "no_expansion"),
        ("incumbent", "dense_only"), ("no_graph", "graph_1hop"), ("no_graph", "incumbent"),
    }
    assert all(c["known_bias"] == written["known_bias"] for c in written["comparisons"])
    assert written["provenance"]["reranker"].startswith("never loaded")
    assert pipeline._cache.sets == []  # type: ignore[attr-defined]
    assert pipeline._cache.clears >= len(abl.ARM_ORDER)  # type: ignore[attr-defined]
    assert pipeline._stage_observer is None
    assert os.environ.get("MAO_RUN_ID") is None


def test_each_arm_runs_under_its_own_cache_namespace(legs: Calls, tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    original = abl.capture_fusion

    def spy(*args: Any, **kwargs: Any) -> abl.FusionObservation:
        seen.append(os.environ.get("MAO_RUN_ID", ""))
        return original(*args, **kwargs)

    monkeypatch.setattr(abl, "capture_fusion", spy)
    _run(tmp_path, arms=("incumbent", "no_graph"))
    measured = [run_id for run_id in seen if run_id and "warmup" not in run_id]
    assert {run_id.split("-")[1] for run_id in measured} == {"incumbent", "no_graph"}
    assert all(len(run_id) <= 32 for run_id in seen)


def test_the_declared_incumbent_subset_is_compared(legs: Calls, tmp_path: Path) -> None:
    result = _run(tmp_path, arms=("incumbent", "no_graph"), benchmark=_benchmark(n_tuning=44, n_held_out=16))
    assert result["subset"]["subset_id"] == INCUMBENT_SUBSET_ID
    assert {c["subset_id"] for c in result["comparisons"]} == {INCUMBENT_SUBSET_ID}


def test_the_arm_fingerprint_is_stable_and_sensitive() -> None:
    assert abl.arm_fingerprint(abl.ARM_ORDER) == abl.arm_fingerprint(abl.ARM_ORDER)
    assert len(abl.arm_fingerprint(abl.ARM_ORDER)) == 64
    assert abl.arm_fingerprint(("incumbent", "no_graph")) != abl.arm_fingerprint(abl.ARM_ORDER)
    specs = abl.arm_specs(abl.ARM_ORDER)
    specs[1]["description"] = "changed"
    assert abl.fingerprint_specs(specs) != abl.arm_fingerprint(abl.ARM_ORDER)


# --------------------------------------------------------------------------- reproduction


def _checkpoint(path: Path, rows: dict[str, list[str]]) -> Path:
    path.write_text(
        "".join(json.dumps({"query_id": q, "fusion_docs": docs}) + "\n" for q, docs in rows.items()),
        encoding="utf-8",
    )
    return path


def test_reproduction_check_on_a_synthetic_checkpoint(tmp_path: Path) -> None:
    baseline = _checkpoint(tmp_path / "baseline.checkpoint.jsonl", {
        "q1": ["A", "B", "C"],
        "q2": ["A", "B", "C", "D"],
        "q3": ["X"],
    })
    rankings = {"q1": ("A", "B", "C"), "q2": ("A", "C", "B", "E"), "q4": ("Z",)}
    check = abl.reproduction_check(rankings, baseline)
    assert check["n_compared"] == 2
    assert check["exact_list_matches"] == 1
    assert check["only_in_run"] == ["q4"]
    assert check["only_in_baseline"] == ["q3"]
    assert check["mean_jaccard"] == pytest.approx((1.0 + 3 / 5) / 2)
    assert check["first_divergence"] == {
        "query_id": "q2", "position": 1, "run_doc": "C", "baseline_doc": "B",
    }
    assert check["reproduced"] is False


def test_an_exact_reproduction_is_reported_as_such(tmp_path: Path) -> None:
    baseline = _checkpoint(tmp_path / "b.jsonl", {"q1": ["A"], "q2": []})
    check = abl.reproduction_check({"q1": ("A",), "q2": ()}, baseline)
    assert check["reproduced"] is True
    assert check["first_divergence"] is None
    assert check["mean_jaccard"] == 1.0


def test_a_whole_run_carries_the_reproduction_check(legs: Calls, tmp_path: Path) -> None:
    bench = _benchmark(n_tuning=3, n_held_out=3)
    rows = {q.query_id: ["PMC0000001"] for q in bench.queries}
    baseline = _checkpoint(tmp_path / "baseline.checkpoint.jsonl", rows)
    out = tmp_path / "out"
    result = abl.run_ablation(
        ("incumbent",), bench, QuerySubset.whole_set(bench), module=pipeline, out_dir=out, top_n=20,
        warmup=0, provenance={"git_sha": "test"}, baseline_checkpoint=baseline,
        generated_utc="2026-09-23T00:00:00+00:00",
    )
    check = result["reproduction_check"]
    assert check["n_compared"] == 6 and check["reproduced"] is False
    assert check["first_divergence"]["position"] == 0 or check["first_divergence"]["position"] == 1
