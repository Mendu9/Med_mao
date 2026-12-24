"""O1X: the read-only Run Explorer API serves run ids and content-free fields only, GET only."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mao.api.routes import runs as runs_route
from mao.observability.sink import RUN_DIR_ENV
from mao.observability.writer import write_run
from tests.observability.factories import PACKAGE
from tests.observability.test_explorer import RUN_ID, _build

OTHER = "run_" + "c" * 32


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv(RUN_DIR_ENV, str(tmp_path))
    write_run(tmp_path, _build())
    write_run(tmp_path, _build([("run.started", {}, None)], run_id=OTHER, workflow="clinical"))
    app = FastAPI()
    app.include_router(runs_route.router)
    with TestClient(app) as test_client:
        yield test_client, tmp_path


class TestListing:
    def test_lists_rows_with_filters(self, client: Any) -> None:
        http, _ = client
        body = http.get("/runs").json()
        assert body["n_runs"] == 2 and body["n_refused_files"] == 0
        assert {r["run_id"] for r in body["runs"]} == {RUN_ID, OTHER}
        assert [r["run_id"] for r in http.get("/runs", params={"state": "OPEN"}).json()["runs"]] == [OTHER]
        assert http.get("/runs", params={"identity": PACKAGE, "workflow": "graphrag"}).json()["n_runs"] == 1

    def test_limit_is_bounded(self, client: Any) -> None:
        http, _ = client
        assert len(http.get("/runs", params={"limit": 1}).json()["runs"]) == 1
        assert http.get("/runs", params={"limit": runs_route.MAX_LIST + 1}).status_code == 422

    @pytest.mark.parametrize("value", ["what dose for my father", "x" * 300, "a b"])
    def test_a_free_text_filter_is_refused_and_not_echoed(self, client: Any, value: str) -> None:
        http, _ = client
        response = http.get("/runs", params={"workflow": value})
        assert response.status_code == 422 and value not in response.text

    def test_a_corrupt_file_is_counted_not_served(self, client: Any) -> None:
        http, directory = client
        (directory / ("run_" + "e" * 32 + ".jsonl")).write_text('{"query": "patient text"}\n', encoding="utf-8")
        body = http.get("/runs").json()
        assert body["n_refused_files"] == 1 and "patient text" not in str(body)

    def test_stats(self, client: Any) -> None:
        http, _ = client
        latency = http.get("/runs/stats").json()["latency"]
        assert latency["n_runs"] == 1 and latency["p50_ms"] == 1500.0


class TestOneRun:
    def test_summary_carries_every_dimension(self, client: Any) -> None:
        http, _ = client
        body = http.get(f"/runs/{RUN_ID}").json()
        assert body["terminal_state"] == {"state": "SUCCEEDED"}
        assert body["retrieval_package"]["header"] == PACKAGE
        assert {t["ranker"] for t in body["rank_tables"]} >= {"dense.bge", "fusion.dbsf"}

    def test_tree(self, client: Any) -> None:
        http, _ = client
        tree = http.get(f"/runs/{RUN_ID}/tree").json()
        assert tree["run_id"] == RUN_ID and tree["stages"]

    @pytest.mark.parametrize("run_id, status", [("run_" + "f" * 32, 404), ("not-a-run", 400), ("run_..%2F..%2Fx", 404)])
    def test_unknown_or_malformed_ids(self, client: Any, run_id: str, status: int) -> None:
        http, _ = client
        assert http.get(f"/runs/{run_id}").status_code in (status, 400, 404)

    def test_a_malformed_id_never_builds_a_path(self, client: Any) -> None:
        http, _ = client
        assert http.get("/runs/run_ABC").status_code == 400

    def test_a_tampered_run_is_refused(self, client: Any) -> None:
        http, directory = client
        path = directory / f"{RUN_ID}.jsonl"
        path.write_text(path.read_text(encoding="utf-8").replace('"graphrag"', '"graph rag"'), encoding="utf-8")
        assert http.get(f"/runs/{RUN_ID}").status_code == 422


class TestReadOnly:
    @pytest.mark.parametrize("method", ["post", "put", "delete", "patch"])
    def test_no_write_verbs(self, client: Any, method: str) -> None:
        http, _ = client
        assert getattr(http, method)(f"/runs/{RUN_ID}").status_code == 405

    def test_every_route_is_get(self) -> None:
        assert all(route.methods <= {"GET", "HEAD"} for route in runs_route.router.routes)  # type: ignore[attr-defined]
