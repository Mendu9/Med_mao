"""The health check and topology endpoint must not depend on deleted modules.

Track B removed `mao/agents/sql_agent.py` (P0-3). `_check_postgres` imported
`_get_engine` from it, so the Postgres health probe would report a permanent
ImportError and `/health` would sit at `degraded` forever. The probe belongs on
the same engine the rest of the system uses (P1-10) anyway.
"""
from __future__ import annotations

import ast
import asyncio
import inspect


def _imported_modules(module) -> set[str]:
    tree = ast.parse(inspect.getsource(module))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


class TestHealthCheckIndependence:
    def test_api_does_not_import_the_deleted_sql_agent(self) -> None:
        import mao.api.main as main

        assert not any("sql_agent" in m for m in _imported_modules(main))

    def test_postgres_probe_uses_the_shared_database_layer(self) -> None:
        from mao.api.routes import health

        source = inspect.getsource(health._check_postgres)
        assert "mao.db" in source


class TestGraphEndpointIsDerived:
    def test_endpoint_delegates_to_the_topology_module(self) -> None:
        from mao.api.routes import health

        assert "topology" in inspect.getsource(health.graph_topology_endpoint)

    def test_no_hardcoded_node_or_intent_literals_remain(self) -> None:
        """P1-6 — the endpoint advertised code_node/sql_node long after deletion."""
        import mao.api.main as main
        from mao.api.routes import health

        source = inspect.getsource(main) + inspect.getsource(health)
        for stale in ('"code_node"', '"sql_node"', '"code"', '"sql"'):
            assert stale not in source, f"stale topology literal {stale} still present"


class TestHealthReportsWhichCorpusThisProcessAddresses:
    """Audit §7.1 — "ok" says a store answered, not WHICH collection it answered for.

    Under three concurrent worktrees that is the question that matters, and a
    worker who believes it is isolated and is not has nowhere else to look. The
    resolved target is reported beside the probe that says the store is alive.
    """

    @staticmethod
    def _health(monkeypatch):
        from mao.api.routes import health as health_module

        async def _ok() -> str:
            return "ok"

        for probe in ("_check_groq", "_check_vector_store", "_check_postgres", "_check_redis"):
            monkeypatch.setattr(health_module, probe, _ok)
        return asyncio.run(health_module.health())

    def test_the_response_names_the_resolved_collection(self, monkeypatch) -> None:
        from mao.rag.vector_store import describe_target

        response = self._health(monkeypatch)
        assert response.vector_target == str(describe_target())
        assert describe_target().collection in response.vector_target

    def test_the_response_names_the_workspace_and_how_it_was_derived(
        self, monkeypatch
    ) -> None:
        from mao.core.workspace import describe_workspace

        response = self._health(monkeypatch)
        assert response.workspace == str(describe_workspace())
        assert describe_workspace().kind in response.workspace

    def test_an_unresolvable_target_degrades_the_field_not_the_endpoint(
        self, monkeypatch
    ) -> None:
        """This field must never be the one that takes /health down."""
        from mao.api.routes import health as health_module
        from mao.rag import vector_store

        def _boom(*args, **kwargs):
            raise vector_store.VectorStoreError("VECTOR_BACKEND=qdrnat")

        monkeypatch.setattr(vector_store, "describe_target", _boom)
        response = self._health(monkeypatch)
        assert response.vector_target.startswith("error:")
        assert response.status == "ok"
        assert health_module  # the endpoint returned rather than raising
