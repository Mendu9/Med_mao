"""O1X: the explorer exposes every dimension P2-15 requires (one test per dimension) over RE-1 runs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mao.observability import explorer
from mao.observability.run_event import EVENT_TYPES, Run
from mao.observability.writer import RunWriter, write_run
from tests.observability.factories import MODEL, PACKAGE, Clock, header_dict

RUN_ID = "run_" + "b" * 32
ROUTER = "component:router/mao-router@1.0.0#0123456789ab"

#: (type, attrs, stage) for a request run that touches every dimension.
_EVENTS: list[tuple[str, dict[str, Any], str | None]] = [
    ("run.started", {}, None),
    ("route.selected", {"route": "graphrag", "router_id": ROUTER, "deterministic": True, "escalated": False}, "route"),
    ("cache.miss", {}, "cache"),
    ("rewrite.produced", {"rewrite_kind": "ontology_normalisation", "n_variants": 2, "rewriter_id": "rewrite.mondo"},
     "rewrite"),
    ("retrieval.started", {"package": PACKAGE, "retriever_id": "dense.bge", "k": 100}, "retrieve.dense"),
    ("retrieval.completed", {"retriever_id": "dense.bge", "n_results": 2, "latency_ms": 40.0, "results": [
        {"doc_id": "PMC2", "chunk_id": "c2_b", "rank": 2, "raw_score": 0.7, "score_scale": "cosine"},
        {"doc_id": "PMC1", "chunk_id": "c2_a", "rank": 1, "raw_score": 0.9, "score_scale": "cosine"},
    ]}, "retrieve.dense"),
    ("retrieval.completed", {"retriever_id": "sparse.bm25", "n_results": 1, "latency_ms": 5.0, "results": [
        {"doc_id": "PMC2", "rank": 1, "raw_score": 12.5, "score_scale": "bm25"},
    ]}, "retrieve.sparse"),
    ("fusion.completed", {"fusion_id": "fusion.dbsf", "n_results": 2, "results": [
        {"doc_id": "PMC1", "fused_rank": 1, "fused_score": 1.4, "leg_ranks": {"dense": 1}},
        {"doc_id": "PMC2", "fused_rank": 2, "fused_score": 1.1, "leg_ranks": {"dense": 2, "sparse": 1}},
    ]}, "retrieve.fusion"),
    ("expansion.applied", {"kind": "graph", "n_entities": 3, "n_nodes": 7, "n_documents_contributed": 1},
     "retrieve.expand"),
    ("tool.called", {"tool_id": "pubmed_search", "ok": False, "latency_ms": 210.0}, "tool.1"),
    ("retry", {"failure_class": "F3", "attempt": 2, "target": "pubmed_search"}, "tool.1"),
    ("rerank.completed", {"reranker_id": "rerank.medcpt", "results": [
        {"doc_id": "PMC2", "rank": 1, "score": 0.8}, {"doc_id": "PMC1", "rank": 2, "score": 0.6},
    ]}, "retrieve.rerank"),
    ("evidence.selected", {"n_items": 2, "evidence_ids": ["c2_b", "c2_a"], "doc_ids": ["PMC2", "PMC1"],
                           "sources": ["PMC2", "PMC1"]}, "retrieve.rerank"),
    ("model.called", {"role": "synthesis", "model": MODEL, "input_tokens": 900, "output_tokens": 120,
                      "latency_ms": 800.0, "ttft_ms": 150.0, "cost_usd": 0.002, "structured_ok": True,
                      "truncated": False, "attempt": 1}, "synthesize"),
    ("cache.hit", {}, "cache"),
    ("fallback", {"from": "retrieval.hybrid", "to": "empty_result", "reason_token": "query_failed"}, "retrieve.serving"),
    ("repair", {"failure_class": "F5", "authority": "verifier", "scope": "citation"}, "verify"),
    ("verification.completed", {"verifier_id": "nli", "level": "claim", "passed": True}, "verify"),
    ("verification.completed", {"verifier_id": "safety_flag", "level": "ungrounded_claims", "passed": False}, "verify"),
    ("checkpoint.written", {"unit_id": "turn1"}, "checkpoint"),
    ("cost.updated", {"cost_usd_total": 0.0025, "input_tokens_total": 1000, "output_tokens_total": 130}, None),
    ("run.completed", {"terminal_state": "SUCCEEDED", "latency_ms": 1500.0}, None),
]


def _build(events: list[tuple[str, dict[str, Any], str | None]] = _EVENTS, run_id: str = RUN_ID,
           **header: Any) -> Run:
    writer = RunWriter(header_dict(run_id, **header), lambda line: None, clock=Clock())
    for event_type, attrs, stage in events:
        writer.emit(event_type, attrs, stage_id=stage)
    return writer.run()


@pytest.fixture(scope="module")
def run() -> Run:
    return _build()


def test_the_fixture_touches_every_event_type_but_cancellation(run: Run) -> None:
    assert {e.type for e in run.events} == set(EVENT_TYPES) - {"run.failed", "run.cancelled"}


class TestEveryRequiredDimension:
    def test_run(self, run: Run) -> None:
        info = explorer.run_info(run)
        assert info["run_id"] == RUN_ID and info["kind"] == "request" and info["n_events"] == len(_EVENTS)
        assert info["code"]["git_sha"] and info["environment"]["torch_num_threads"] == 4

    def test_workflow_and_route(self, run: Run) -> None:
        route = explorer.route(run)
        assert route["workflow"] == "graphrag"
        assert route["decisions"] == [{"route": "graphrag", "router_id": ROUTER, "deterministic": True,
                                       "escalated": False, "stage_id": "route"}]

    def test_task_model_tool(self, run: Run) -> None:
        tmt = explorer.tasks_models_tools(run)
        assert tmt["stages"][:3] == ["route", "cache", "rewrite"] and "synthesize" in tmt["stages"]
        assert [(m["role"], m["model"], m["input_tokens"]) for m in tmt["models"]] == [("synthesis", MODEL, 900)]
        assert [(t["tool_id"], t["ok"]) for t in tmt["tools"]] == [("pubmed_search", False)]

    def test_retrieval_package(self, run: Run) -> None:
        assert explorer.retrieval_package(run) == {"header": PACKAGE, "per_retrieval": [PACKAGE], "packages": [PACKAGE]}

    def test_rewrites_are_kind_and_count(self, run: Run) -> None:
        assert explorer.rewrites(run) == [{"rewrite_kind": "ontology_normalisation", "n_variants": 2,
                                           "rewriter_id": "rewrite.mondo", "stage_id": "rewrite"}]

    def test_retriever_scores_and_ranks(self, run: Run) -> None:
        tables = {t["ranker"]: t for t in explorer.rank_tables(run)}
        assert set(tables) == {"dense.bge", "sparse.bm25", "fusion.dbsf", "rerank.medcpt"}
        dense = tables["dense.bge"]
        assert [(r["doc_id"], r["rank"], r["raw_score"]) for r in dense["rows"]] == [("PMC1", 1, 0.9), ("PMC2", 2, 0.7)]
        assert dense["latency_ms"] == 40.0 and dense["rows"][0]["score_scale"] == "cosine"
        assert [r["doc_id"] for r in tables["rerank.medcpt"]["rows"]] == ["PMC2", "PMC1"]

    def test_fused_ranks_with_leg_ranks(self, run: Run) -> None:
        assert explorer.fused_ranks(run)["PMC2"] == {"fused_rank": 2, "fused_score": 1.1,
                                                     "leg_ranks": {"dense": 2, "sparse": 1}}

    def test_entity_and_graph_contribution(self, run: Run) -> None:
        assert explorer.graph_contribution(run) == [{"kind": "graph", "n_entities": 3, "n_nodes": 7,
                                                     "n_documents_contributed": 1, "stage_id": "retrieve.expand"}]

    def test_evidence_and_sources(self, run: Run) -> None:
        ev = explorer.evidence(run)
        assert ev["sources"] == ["PMC2", "PMC1"] and ev["selections"][0]["evidence_ids"] == ["c2_b", "c2_a"]

    def test_tokens(self, run: Run) -> None:
        tokens = explorer.tokens(run)
        assert (tokens["input_tokens"], tokens["output_tokens"], tokens["source"]) == (1000, 130, "cost.updated")
        assert tokens["model_calls"] == {"input_tokens": 900, "output_tokens": 120}

    def test_latency(self, run: Run) -> None:
        lat = explorer.latency(run)
        assert lat["run_ms"] == 1500.0
        assert lat["per_stage_ms"] == {"retrieve.dense": 40.0, "retrieve.sparse": 5.0, "tool.1": 210.0,
                                       "synthesize": 800.0}

    def test_cost(self, run: Run) -> None:
        assert explorer.cost(run) == {"cost_usd": 0.0025, "source": "cost.updated", "model_calls_usd": 0.002}

    def test_cache(self, run: Run) -> None:
        assert {k: explorer.cache(run)[k] for k in ("hits", "misses")} == {"hits": 1, "misses": 1}

    def test_retries_repairs_fallbacks(self, run: Run) -> None:
        rec = explorer.recovery(run)
        assert [r["failure_class"] for r in rec["retries"]] == ["F3"]
        assert [r["scope"] for r in rec["repairs"]] == ["citation"]
        assert [(f["from"], f["to"]) for f in rec["fallbacks"]] == [("retrieval.hybrid", "empty_result")]

    def test_verification(self, run: Run) -> None:
        ver = explorer.verification(run)
        assert (ver["n_passed"], ver["n_failed"]) == (1, 1)

    def test_terminal_state(self, run: Run) -> None:
        assert explorer.terminal_state(run) == {"state": "SUCCEEDED"}

    def test_the_summary_carries_every_dimension(self, run: Run) -> None:
        summary = explorer.run_summary(run)
        assert set(summary) == set(explorer.DIMENSIONS)
        assert {"run", "route", "tasks_models_tools", "retrieval_package", "rewrites", "rank_tables", "fused_ranks",
                "graph_contribution", "evidence", "tokens", "latency", "cost", "cache", "recovery", "verification",
                "terminal_state"} == set(summary)


class TestTerminalStates:
    def test_failed(self) -> None:
        run = _build([("run.started", {}, None), ("run.failed", {"failure_class": "F2", "reason_token": "timeout"}, None)])
        assert explorer.terminal_state(run) == {"state": "FAILED", "failure_class": "F2", "reason_token": "timeout"}

    def test_cancelled(self) -> None:
        assert explorer.terminal_state(_build([("run.started", {}, None), ("run.cancelled", {}, None)])) == {
            "state": "CANCELLED"}

    def test_open_without_a_terminal_event(self) -> None:
        run = _build([("run.started", {}, None)])
        assert explorer.terminal_state(run) == {"state": explorer.OPEN_STATE}
        assert explorer.latency(run)["run_ms"] is None

    def test_tokens_and_cost_fall_back_to_model_calls(self) -> None:
        run = _build([e for e in _EVENTS if e[0] not in ("cost.updated",)])
        assert explorer.tokens(run)["source"] == "model.called" and explorer.tokens(run)["input_tokens"] == 900
        assert explorer.cost(run)["cost_usd"] == 0.002


class TestTreeListingAndSets:
    def test_tree_groups_events_by_stage_in_seq_order(self, run: Run) -> None:
        tree = explorer.run_tree(run)
        assert [e["type"] for e in tree["events"]] == ["run.started", "cost.updated", "run.completed"]
        stages = {s["stage_id"]: [e["seq"] for e in s["events"]] for s in tree["stages"]}
        assert stages["cache"] == sorted(stages["cache"]) and len(stages["cache"]) == 2
        assert sum(len(s["events"]) for s in tree["stages"]) + len(tree["events"]) == len(run.events)

    def test_filters(self, run: Run) -> None:
        other = _build([("run.started", {}, None)], run_id="run_" + "c" * 32, kind="request", workflow="clinical")
        runs = [run, other]
        assert explorer.filter_runs(runs, workflow="clinical") == [other]
        assert explorer.filter_runs(runs, identity=PACKAGE) == [run, other]
        assert explorer.filter_runs(runs, identity=MODEL, state="SUCCEEDED") == [run]
        assert explorer.filter_runs(runs, kind="benchmark") == []

    def test_row(self, run: Run) -> None:
        assert explorer.run_row(run) == {"run_id": RUN_ID, "kind": "request", "workflow": "graphrag",
                                         "started_at": "2026-09-27T10:00:00.000000Z", "state": "SUCCEEDED",
                                         "latency_ms": 1500.0, "n_events": len(_EVENTS), "package": PACKAGE}

    @pytest.mark.parametrize("values, q, expected", [
        ([], 50, None), ([5.0], 95, 5.0), ([1, 2, 3, 4], 50, 2.0), ([1, 2, 3, 4], 95, 4.0),
        (list(range(1, 101)), 95, 95.0), (list(range(1, 101)), 50, 50.0),
    ])
    def test_nearest_rank_percentile(self, values: list[float], q: float, expected: float | None) -> None:
        assert explorer.percentile(values, q) == expected

    def test_latency_percentiles_pool_per_unit_stages(self) -> None:
        runs = []
        for i, ms in enumerate([100.0, 200.0, 300.0]):
            runs.append(_build([
                ("run.started", {}, None),
                ("retrieval.completed", {"retriever_id": "f", "n_results": 0, "latency_ms": ms / 10}, "u0001.fusion"),
                ("retrieval.completed", {"retriever_id": "f", "n_results": 0, "latency_ms": ms / 5}, "u0002.fusion"),
                ("run.completed", {"terminal_state": "SUCCEEDED", "latency_ms": ms}, None),
            ], run_id=f"run_{i:032x}"))
        stats = explorer.latency_percentiles(runs)
        assert (stats["n_runs"], stats["p50_ms"], stats["p95_ms"]) == (3, 200.0, 300.0)
        assert stats["per_stage"]["fusion"]["n"] == 6 and stats["per_stage"]["fusion"]["p95_ms"] == 60.0

    def test_load_run_set_reports_refused_files(self, run: Run, tmp_path: Path) -> None:
        write_run(tmp_path, run)
        (tmp_path / ("run_" + "d" * 32 + ".jsonl")).write_text("{}\n", encoding="utf-8")
        runs, refused = explorer.load_run_set(tmp_path)
        assert [r.run_id for r in runs] == [RUN_ID] and [name for name, _ in refused] == ["run_" + "d" * 32 + ".jsonl"]
