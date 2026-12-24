"""G7-1 (W7): the legacy dense client adds payload indexes to the legacy target only, never to a replay."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from mao.rag.retrieval import dense
from mao.rag.vector_store import QDRANT, VectorTarget


class _Client:
    instances: ClassVar[list["_Client"]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.indexed: list[str] = []
        _Client.instances.append(self)

    def count(self, name: str) -> Any:
        return SimpleNamespace(count=1)

    def create_payload_index(self, collection_name: str, field_name: str, field_schema: Any) -> None:
        self.indexed.append(f"{collection_name}:{field_name}")


@pytest.fixture()
def client_for(monkeypatch: pytest.MonkeyPatch):
    import qdrant_client

    def build(collection: str) -> _Client:
        _Client.instances.clear()
        monkeypatch.setattr(qdrant_client, "QdrantClient", _Client)
        monkeypatch.setattr(dense, "_qdrant_client", None)
        monkeypatch.setattr(dense, "cfg", SimpleNamespace(qdrant_url="https://x", qdrant_api_key="k"))
        monkeypatch.setattr(dense, "describe_target", lambda backend: VectorTarget(QDRANT, collection, "https://x"))
        monkeypatch.setattr(dense, "collection_name", lambda backend: collection)
        dense._get_qdrant_client()
        return _Client.instances[-1]

    return build


@pytest.mark.parametrize("replay", ["mao_knowledge__dx_e9e0f4cda01f", "mao_knowledge__hx_73380376ef0e"])
def test_an_identity_addressed_replay_gets_no_payload_index(client_for, replay: str) -> None:
    assert client_for(replay).indexed == []


def test_the_legacy_target_keeps_its_two_indexes(client_for) -> None:
    assert client_for("mao_knowledge").indexed == ["mao_knowledge:entities", "mao_knowledge:domain"]
