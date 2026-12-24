"""Phase-3 entry E4 (GD-R7 = E-W10-1 / E-W10-2): no path writes to a served vector collection.

E-W10-2: `mao/data/mirror_to_qdrant.py` created/upserted through `ensure_qdrant_collection` without the W7-R9
resolved-target guard. E-W10-1: the legacy read client (`mao/rag/retrieval/dense.py`) skipped payload indexing only
when the configured NAME contained a replay marker, so a configured alias still added two payload indexes to the served
replay it resolves to. In-process `QdrantClient(":memory:")` only; nothing here reaches a real cluster."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from mao.rag.vector_store import ProtectedTargetError, ensure_qdrant_collection

DIM = 3
REPLAY = "mao_knowledge__hx_73380376ef0e"


@pytest.fixture()
def cluster() -> Any:
    from qdrant_client import QdrantClient, models

    client = QdrantClient(":memory:")
    for name in ("mao_knowledge", REPLAY, "legacy_served"):
        client.create_collection(name, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    client.update_collection_aliases(change_aliases_operations=[
        models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=REPLAY, alias_name="mao_retrieval")),
        models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name="legacy_served", alias_name="old_alias")),
    ])
    yield client
    client.close()


def _names(client: Any) -> set[str]:
    return {c.name for c in client.get_collections().collections}


def _indexed_fields(client: Any, name: str) -> set[str]:
    return set((client.get_collection(name).payload_schema or {}).keys())


PROTECTED = ["mao_retrieval", "old_alias", "legacy_served", REPLAY, "mao_knowledge__dx_e9e0f4cda01f"]


class TestEnsureCollectionAdmitsOnlyWritableTargets:
    @pytest.mark.parametrize("name", PROTECTED)
    def test_a_protected_target_is_refused_before_anything_is_created(self, cluster: Any, name: str) -> None:
        before = _names(cluster)
        with pytest.raises(ProtectedTargetError, match="W7-R9"):
            ensure_qdrant_collection(cluster, name, DIM)
        assert _names(cluster) == before

    def test_an_ordinary_ingestion_target_is_still_created(self, cluster: Any) -> None:
        ensure_qdrant_collection(cluster, "new_ingest", DIM)
        assert "new_ingest" in _names(cluster)

    def test_the_existing_ingestion_collection_is_still_verified(self, cluster: Any) -> None:
        ensure_qdrant_collection(cluster, "mao_knowledge", DIM)  # exists, same dim: no error


class _FakeChroma:
    def count(self) -> int:
        return 1

    def get(self, limit: int = 1, offset: int = 0, include: list[str] | None = None) -> dict[str, Any]:
        if offset:
            return {"ids": []}
        return {"ids": ["c1"], "embeddings": [[1.0, 0.0, 0.0]], "documents": ["amyloid"],
                "metadatas": [{"doc_id": "PMC1", "source": "PMC1"}]}


class TestTheMirrorCannotWriteTheServedCollection:
    @pytest.mark.parametrize("target", ["mao_retrieval", REPLAY, "legacy_served"])
    def test_mirroring_into_a_protected_target_is_refused_before_any_upsert(
            self, cluster: Any, monkeypatch: pytest.MonkeyPatch, target: str) -> None:
        from mao.data import mirror_to_qdrant as M

        monkeypatch.setattr(M, "collection_name", lambda backend: target)
        monkeypatch.setattr(M, "_get_chroma_collection", lambda: _FakeChroma())
        monkeypatch.setattr(M, "_get_qdrant_client", lambda: cluster)
        resolved = REPLAY if target == "mao_retrieval" else target
        before = int(cluster.count(resolved, exact=True).count)
        with pytest.raises(ProtectedTargetError):
            M.mirror()
        assert int(cluster.count(resolved, exact=True).count) == before


class _RecordingClient:
    """The real in-memory client, recording payload-index calls: local Qdrant accepts them but records no schema
    ("Payload indexes have no effect in the local Qdrant"), so the schema itself cannot be the observable."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.indexed: list[str] = []

    def create_payload_index(self, collection_name: str, **kwargs: Any) -> Any:
        self.indexed.append(collection_name)
        return self._inner.create_payload_index(collection_name=collection_name, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class TestTheReadClientAddsNoSchemaThroughAnAlias:
    def _client_for(self, cluster: Any, monkeypatch: pytest.MonkeyPatch, configured: str) -> _RecordingClient:
        from mao.rag.retrieval import dense as D

        recorder = _RecordingClient(cluster)
        monkeypatch.setattr(D, "_qdrant_client", None)
        monkeypatch.setattr(D, "cfg", SimpleNamespace(qdrant_url="http://example.invalid", qdrant_api_key="k"))
        monkeypatch.setattr(D, "describe_target", lambda backend: SimpleNamespace(collection=configured))
        monkeypatch.setattr(D, "collection_name", lambda backend: configured)
        import qdrant_client

        monkeypatch.setattr(qdrant_client, "QdrantClient", lambda *a, **k: recorder)
        D._get_qdrant_client()
        return recorder

    @pytest.mark.parametrize("configured", ["mao_retrieval", "old_alias", "legacy_served", REPLAY])
    def test_no_payload_index_is_created_on_or_through_a_served_name(
            self, cluster: Any, monkeypatch: pytest.MonkeyPatch, configured: str) -> None:
        assert self._client_for(cluster, monkeypatch, configured).indexed == []

    def test_the_ordinary_legacy_read_target_is_still_indexed(self, cluster: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        assert self._client_for(cluster, monkeypatch, "mao_knowledge").indexed == ["mao_knowledge", "mao_knowledge"]
