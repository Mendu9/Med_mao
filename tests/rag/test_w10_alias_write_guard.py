"""W7-R9 (W10 / O1R): ingestion and every vector_store write path refuse a served target, resolved first.

Tested against a store double and an in-process ``QdrantClient(":memory:")``. No test here reaches
the shared cluster: the guard's whole point is that nothing should write there, and a test that
needed a live write to prove it would be the defect.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mao.rag import vector_store
from mao.rag.vector_store import (
    QDRANT,
    ProtectedTargetError,
    QdrantVectorWriter,
    VectorStoreError,
    require_writable_target,
)
from tests.rag.vector_doubles import FakeCfg, FakeQdrantClient

DIM = 3


def _chunk(chunk_id: str = "chunk-1") -> dict[str, Any]:
    return {"chunk_id": chunk_id, "doc_id": "PMC1", "source": "PMC1", "text": "amyloid"}


def _embed(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0, 0.0] for _ in texts]


def _configure(monkeypatch: pytest.MonkeyPatch, collection: str) -> None:
    monkeypatch.setattr(vector_store, "cfg", FakeCfg(vector_backend=QDRANT, qdrant_collection=collection))


@pytest.fixture()
def memory_cluster() -> Any:
    """An in-memory Qdrant shaped like the served deployment: a replay behind the served alias."""
    from qdrant_client import QdrantClient, models

    client = QdrantClient(":memory:")
    for name in ("mao_knowledge", "mao_knowledge__hx_73380376ef0e", "legacy_served"):
        client.create_collection(name, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    client.update_collection_aliases(change_aliases_operations=[
        models.CreateAliasOperation(create_alias=models.CreateAlias(
            collection_name="mao_knowledge__hx_73380376ef0e", alias_name="mao_retrieval")),
        models.CreateAliasOperation(create_alias=models.CreateAlias(
            collection_name="legacy_served", alias_name="old_alias")),
    ])
    yield client
    client.close()


def _points(client: Any, name: str) -> int:
    return int(client.count(name, exact=True).count)


class TestTheWriterRefusesProtectedTargets:
    @pytest.mark.parametrize("configured, protected", [
        ("mao_retrieval", "mao_knowledge__hx_73380376ef0e"),  # the served alias: resolves into the replay
        ("old_alias", "legacy_served"),                       # any alias
        ("legacy_served", "legacy_served"),                   # the target of an alias
        ("mao_knowledge__hx_73380376ef0e", "mao_knowledge__hx_73380376ef0e"),  # an identity-addressed replay
    ])
    def test_upsert_through_a_protected_name_is_refused_before_any_write(
        self, memory_cluster: Any, monkeypatch: pytest.MonkeyPatch, configured: str, protected: str
    ) -> None:
        _configure(monkeypatch, configured)
        before = _points(memory_cluster, protected)
        with pytest.raises(ProtectedTargetError, match="W7-R9"):
            vector_store.write_chunks([_chunk()], writer=QdrantVectorWriter(memory_cluster), embed=_embed)
        assert _points(memory_cluster, protected) == before
        assert {c.name for c in memory_cluster.get_collections().collections} == {
            "mao_knowledge", "mao_knowledge__hx_73380376ef0e", "legacy_served"
        }  # nothing was created either

    def test_the_ingestion_target_is_still_written(self, memory_cluster: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        _configure(monkeypatch, "mao_knowledge")
        written = vector_store.write_chunks([_chunk()], writer=QdrantVectorWriter(memory_cluster), embed=_embed)
        assert written == 1 and _points(memory_cluster, "mao_knowledge") == 1

    @pytest.mark.parametrize("configured", ["mao_retrieval", "legacy_served", "mao_knowledge__dx_e9e0f4cda01f"])
    def test_drop_through_a_protected_name_is_refused(self, memory_cluster: Any, monkeypatch: pytest.MonkeyPatch,
                                                      configured: str) -> None:
        _configure(monkeypatch, configured)
        with pytest.raises(ProtectedTargetError):
            QdrantVectorWriter(memory_cluster).drop_collection()
        assert "legacy_served" in {c.name for c in memory_cluster.get_collections().collections}

    def test_an_unresolvable_alias_listing_fails_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class NoAliases(FakeQdrantClient):
            def get_aliases(self) -> Any:
                raise ConnectionError("cluster unreachable")

        _configure(monkeypatch, "mao_knowledge")
        client = NoAliases()
        with pytest.raises(ProtectedTargetError, match="could not resolve aliases"):
            vector_store.write_chunks([_chunk()], writer=QdrantVectorWriter(client), embed=_embed)
        assert client.upsert_calls == []

    def test_a_double_with_aliases_resolves_through_them(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Aliased(FakeQdrantClient):
            def get_aliases(self) -> Any:
                return SimpleNamespace(aliases=[SimpleNamespace(alias_name="served_x", collection_name="mao_knowledge")])

        _configure(monkeypatch, "mao_knowledge")
        client = Aliased()
        with pytest.raises(ProtectedTargetError, match="served through alias"):
            vector_store.write_chunks([_chunk()], writer=QdrantVectorWriter(client), embed=_embed)
        assert client.upsert_calls == []

    def test_the_refusal_is_typed_and_not_swallowed_as_a_transport_failure(self) -> None:
        assert issubclass(ProtectedTargetError, VectorStoreError)

    def test_the_resolver_uses_the_resolved_target_not_the_configured_name(self, memory_cluster: Any) -> None:
        """G7D-4: a name-only guard passes 'mao_retrieval_copy'-style spellings; resolution does not."""
        assert require_writable_target(memory_cluster, "mao_knowledge") == "mao_knowledge"
        with pytest.raises(ProtectedTargetError, match="alias"):
            require_writable_target(memory_cluster, "old_alias")

    def test_chroma_refuses_a_protected_name_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.rag.vector_doubles import FakeChromaClient

        monkeypatch.setattr(vector_store, "cfg", FakeCfg(vector_backend="chromadb", chroma_collection="mao_retrieval"))
        client = FakeChromaClient()
        with pytest.raises(ProtectedTargetError):
            vector_store.write_chunks([_chunk()], writer=vector_store.ChromaVectorWriter(client=client), embed=_embed)

    def test_the_served_alias_constant_is_the_promoted_package_alias(self) -> None:
        from mao.rag.retrieval_package import PROMOTED_PACKAGE_PATH, load_package

        assert load_package(PROMOTED_PACKAGE_PATH).alias == vector_store.SERVED_ALIAS

    def test_the_topology_alias_reader_agrees_with_the_guard(self, memory_cluster: Any) -> None:
        from mao.rag.vector_topology import alias_target

        aliases = vector_store.alias_map(memory_cluster)
        assert aliases is not None
        assert {alias: alias_target(memory_cluster, alias) for alias in aliases} == aliases


_KEY = "w10-ingest-key"


@pytest.fixture()
def ingestion_app(monkeypatch: pytest.MonkeyPatch) -> Any:
    from mao.api.routes import ingestion
    from mao.core.config import INGEST_API_KEY_ENV

    monkeypatch.setenv(INGEST_API_KEY_ENV, _KEY)
    ran: list[str] = []
    for name in ("_run_ingestion", "_run_alzheimers_ingestion", "_run_knowledge_base_ingestion",
                 "_run_pubmed_ingestion"):
        monkeypatch.setattr(ingestion, name, (lambda n: lambda *a, **k: ran.append(n))(name))
    app = FastAPI()
    app.include_router(ingestion.router)
    with TestClient(app) as client:
        yield client, ran


_ROUTES = [("/ingest", {"topics": ["Alzheimer's disease"], "max_articles": 1}), ("/ingest/alzheimers", {}),
           ("/ingest/knowledge-bases", {}), ("/ingest/pubmed", {})]


class TestTheIngestionRouteRefusesProtectedTargets:
    @pytest.mark.parametrize("path, body", _ROUTES)
    @pytest.mark.parametrize("configured", ["mao_retrieval", "mao_knowledge__hx_73380376ef0e"])
    def test_refused_with_409_and_nothing_scheduled(self, ingestion_app: Any, monkeypatch: pytest.MonkeyPatch,
                                                    path: str, body: dict[str, Any], configured: str) -> None:
        client, ran = ingestion_app
        _configure(monkeypatch, configured)
        response = client.post(path, json=body, headers={"X-MAO-Ingest-Key": _KEY})
        assert response.status_code == 409 and "W7-R9" in response.json()["detail"]
        assert ran == []

    def test_the_ingestion_target_is_accepted(self, ingestion_app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        client, ran = ingestion_app
        _configure(monkeypatch, "mao_knowledge")
        response = client.post("/ingest/pubmed", json={}, headers={"X-MAO-Ingest-Key": _KEY})
        assert response.status_code == 200 and ran == ["_run_pubmed_ingestion"]

    def test_an_unauthorised_caller_learns_nothing_about_the_target(self, ingestion_app: Any,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
        client, ran = ingestion_app
        _configure(monkeypatch, "mao_retrieval")
        response = client.post("/ingest/pubmed", json={}, headers={"X-MAO-Ingest-Key": "wrong"})
        assert response.status_code == 401 and ran == []


class TestCorpusV2AliasGuard:
    """P08B B1.11: the corpus-v2 slice alias is protected like the promoted one (a second constant)."""

    def test_v2_alias_constant(self) -> None:
        assert vector_store.SLICE_V2_ALIAS == "mao_retrieval_v2"
        assert vector_store.SERVED_ALIAS == "mao_retrieval"

    @pytest.mark.parametrize("name", ["mao_retrieval_v2"])
    def test_v2_alias_is_protected_by_name(self, name: str) -> None:
        assert vector_store.protected_name_reason(name) is not None

    def test_v2_alias_is_protected_workspace_qualified(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from mao.core.workspace import qualify_collection

        assert vector_store.protected_name_reason(qualify_collection("mao_retrieval_v2")) is not None
