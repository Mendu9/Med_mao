"""Group-D Join (MAO-P2-GD J2): the Join-owned wiring of the three waves.

* request runs: `emit_trace` projects every traced request into one valid,
  content-free RE-1 run, with the retrieval events its bound recorder captured,
  and a broken run path never changes the trace or raises;
* the read-only runs API is operator-only and OFF unless an operator key is
  configured - over HTTP against the real app, because a dependency declared
  but not wired is the failure this guards;
* the Streamlit app shows the Evaluation Lab and the Run Explorer only in
  operator mode;
* the Group-D context profiles resolve from the Join-owned registry;
* the request path imports neither the control kernel nor the Evaluation Lab
  nor the benchmark harness (gd_request_path_clean), checked in a fresh process.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mao.api.operator_access import OPERATOR_API_KEY_ENV, OPERATOR_KEY_HEADER
from mao.learning.experience_store import InMemoryExperienceStore
from mao.observability import environment as env_module
from mao.observability.reader import load_runs
from mao.observability.recorder import record_event

ROOT = Path(__file__).resolve().parents[2]
GIT_SHA = "0" * 40
PATIENT_QUERY = "Patient John Smith DOB 1950-01-01 MRN 4471 chest pain donepezil dose"


def _result(**overrides: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "intent": "graphrag", "risk_level": "low", "response": PATIENT_QUERY,
        "metadata": {"chunks_retrieved": 3, "sources": [{}, {}, {}], "top_scores": [0.9]},
    }
    result.update(overrides)
    return result


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from mao.observability import sink

    monkeypatch.setenv("MAO_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("MAO_RUN_EVENTS", raising=False)
    monkeypatch.setenv("MAO_GIT_SHA", GIT_SHA)
    monkeypatch.setenv("MAO_GIT_DIRTY", "0")
    env_module.code_identity.cache_clear()
    monkeypatch.setattr(sink, "_default_sink", None)
    yield tmp_path
    if sink._default_sink is not None:
        sink._default_sink.flush()
    env_module.code_identity.cache_clear()


class TestRequestRuns:
    def _emit(self, result: dict[str, Any], trace_id: str = "ab" * 16) -> InMemoryExperienceStore:
        from mao.api.tracing import emit_trace, request_run
        from mao.observability import sink

        store = InMemoryExperienceStore()
        with request_run():
            record_event("retrieval.started", {"retriever_id": "fusion.dbsf", "k": 3,
                                               "package": "component:package/mao-retrieval@1.0.0#b00a8ef71ab0"},
                         stage_id="retrieve.fusion")
            emit_trace(trace_id=trace_id, result=result, latency_ms=12.0, store=store)
        sink.default_sink().flush()
        return store

    def test_a_traced_request_writes_one_valid_request_run(self, run_dir: Path) -> None:
        store = self._emit(_result())
        runs, refused = load_runs(run_dir)
        assert refused == [] and len(runs) == 1
        run = runs[0]
        assert run.header.kind == "request" and run.header.run_id == "run_" + "ab" * 16
        assert run.header.identities["package"].startswith("component:package/mao-retrieval@1.0.0#")
        assert "retrieval.started" in [e.type for e in run.events]
        assert len(store.recent()) == 1  # the TraceSchema still reaches the ExperienceStore

    def test_the_request_run_carries_no_content(self, run_dir: Path) -> None:
        self._emit(_result())
        text = "".join(p.read_text(encoding="utf-8") for p in run_dir.glob("*.jsonl"))
        for fragment in ("John", "Smith", "1950-01-01", "4471", "donepezil"):
            assert fragment not in text

    def test_a_disabled_sink_writes_nothing_and_keeps_the_trace(self, run_dir: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MAO_RUN_EVENTS", "0")
        store = self._emit(_result())
        assert list(run_dir.glob("*")) == [] and len(store.recent()) == 1

    def test_a_broken_run_path_never_raises(self, run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom() -> Any:
            raise RuntimeError("package unavailable")

        monkeypatch.setattr("mao.rag.retrieval.pipeline.promoted_package", boom)
        store = self._emit(_result())
        assert len(store.recent()) == 1 and list(run_dir.glob("*.jsonl")) == []

    def test_events_outside_a_request_run_are_not_recorded(self) -> None:
        from mao.observability.recorder import current_recorder

        assert current_recorder() is None
        record_event("cache.hit")  # no recorder bound: a no-op, never an error


@pytest.fixture
def client() -> TestClient:
    from mao.api.main import app

    return TestClient(app)  # no lifespan: the gate does not depend on warm-up


class TestRunsApiIsOperatorOnly:
    ROUTES = ("/runs", "/runs/stats", "/runs/run_" + "ab" * 16, "/runs/run_" + "ab" * 16 + "/tree")

    @pytest.mark.parametrize("route", ROUTES)
    def test_disabled_without_an_operator_key(self, client: TestClient, route: str,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(OPERATOR_API_KEY_ENV, raising=False)
        assert client.get(route, headers={OPERATOR_KEY_HEADER: "anything"}).status_code == 404

    @pytest.mark.parametrize("route", ROUTES)
    def test_refused_without_the_right_key(self, client: TestClient, route: str,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(OPERATOR_API_KEY_ENV, "op-key")
        assert client.get(route).status_code == 401
        assert client.get(route, headers={OPERATOR_KEY_HEADER: "wrong"}).status_code == 401
        assert client.get(route, headers={OPERATOR_KEY_HEADER: "op-kéy".encode("utf-8")}).status_code == 401

    def test_served_read_only_with_the_key(self, client: TestClient, run_dir: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(OPERATOR_API_KEY_ENV, "op-key")
        TestRequestRuns()._emit(_result())
        listed = client.get("/runs", headers={OPERATOR_KEY_HEADER: "op-key"})
        assert listed.status_code == 200 and listed.json()["n_runs"] == 1
        assert client.post("/runs", headers={OPERATOR_KEY_HEADER: "op-key"}).status_code == 405

    def test_the_operator_routes_are_not_advertised(self, client: TestClient) -> None:
        assert not [p for p in client.app.openapi()["paths"] if p.startswith("/runs")]


class TestStreamlitNavigation:
    def test_operator_pages_absent_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import app.streamlit_app as ui

        monkeypatch.delenv(ui.OPERATOR_KEY_ENV, raising=False)
        assert [title for title, _, _ in ui.navigation_spec()] == ["Med MAO"]

    def test_operator_pages_present_with_a_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import app.streamlit_app as ui

        monkeypatch.setenv(ui.OPERATOR_KEY_ENV, "op-key")
        titles = [title for title, _, _ in ui.navigation_spec()]
        assert titles == ["Med MAO", "Evaluation Lab", "Run Explorer", "Run detail"]
        for _, path, _ in ui.OPERATOR_PAGES:
            assert (ROOT / "app" / path).is_file()

    def test_an_operator_page_renders_nothing_until_unlocked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from streamlit.testing.v1 import AppTest

        monkeypatch.setenv("MAO_OPERATOR_API_KEY", "op-key")

        def page() -> None:
            import app.streamlit_app as ui

            ui._operator_page("run_explorer/run_list.py")()

        at = AppTest.from_function(page).run(timeout=30)
        assert not at.exception
        assert [i.value for i in at.info] == ["Operator pages need the operator key."]
        assert not at.title  # the run list itself did not render

        at.sidebar.text_input(key="_operator_key").input("op-key").run(timeout=30)
        assert not at.exception
        assert at.title and "Operator pages need the operator key." not in [i.value for i in at.info]


class TestGroupDProfiles:
    @pytest.mark.parametrize("name", ["w8_models", "w9_evallab", "w10_runs", "groupd_join", "groupd_gate_review"])
    def test_profile_resolves_from_the_group_d_contract_within_budget(self, name: str) -> None:
        from mao.control.context import PROFILES, ContextLayer, resolve
        from mao.control.task import RecoveryBudget

        pack = resolve(PROFILES[name], RecoveryBudget())
        assert pack.sources[0].layer is ContextLayer.CORE_CONTRACT
        assert "gd_contract" in pack.source_ids
        assert pack.expansion_limit <= RecoveryBudget().lazy_context_expansion_max

    def test_every_tracked_group_d_source_exists(self) -> None:
        from mao.control.context import missing_tracked_sources

        assert missing_tracked_sources(ROOT) == ()

    def test_the_gate_reviewer_does_not_inherit_the_implementers_references(self) -> None:
        from mao.control.context import PROFILES

        review = PROFILES["groupd_gate_review"]
        assert {"mao_engineering_ref", "agent_core_ref", "engineering_bridge"} <= set(review.exclude)


def test_the_request_path_imports_no_control_lab_benchmark_or_offline_graph_code() -> None:
    probe = ("import json, sys; import mao.api.main; "
             "print(json.dumps(sorted(m for m in sys.modules "
             "if m.split('.')[:2] in (['mao', 'control'], ['mao', 'evallab'], ['mao', 'benchmarks']) "
             "or m.split('.')[:3] in (['mao', 'rag', 'graph_w7s1'], ['mao', 'rag', 'graph_w9']))))")
    done = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []
