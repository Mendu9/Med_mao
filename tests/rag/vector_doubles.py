"""Doubles at the vector-client seam.

No test in this repository may require a live Qdrant or a live ChromaDB server
(``00_RULES.md`` Testing Rules: "CI and normal unit tests use small
deterministic fixtures"). These stand in for the two clients at exactly the
boundary the production code crosses — ``chromadb.HttpClient`` and
``qdrant_client.QdrantClient`` — so a test can drive a real write through
:mod:`mao.rag.vector_store` and then a real read through
:mod:`mao.rag.retrieval.dense` against the same store.

They are deliberately *stores*, not recorders: a recorder can only prove that a
write happened, and B4 is about whether the write and the read address the same
thing. Holding the data is what lets a round trip assert that the keys the
writer wrote are the keys the reader reads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

__all__ = [
    "FakeCfg",
    "FakeChromaClient",
    "FakeChromaCollection",
    "FakeQdrantClient",
    "cosine",
]


def cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(a * a for a in left)) or 1.0
    right_norm = math.sqrt(sum(b * b for b in right)) or 1.0
    return numerator / (left_norm * right_norm)


@dataclass
class FakeCfg:
    """A stand-in for ``mao.core.config.cfg``.

    ``cfg`` is a frozen dataclass built once at import, so ``monkeypatch.setattr``
    cannot change a field on it. Tests patch the ``cfg`` *name* inside
    :mod:`mao.rag.vector_store` instead — and because that module holds the only
    reading of ``vector_backend`` and the only backend-to-collection mapping,
    patching that one name moves the read path and the write path together. A
    test that has to patch two names to move both has found a second dispatch.
    """

    vector_backend: str = "chromadb"
    chroma_host: str = "chroma.invalid"
    chroma_port: int = 8000
    chroma_collection: str = "mao_knowledge"
    qdrant_url: str | None = "https://qdrant.invalid"
    qdrant_api_key: str | None = "test-key"
    qdrant_collection: str = "mao_knowledge"
    embed_dim: int = 3


class FakeChromaCollection:
    """Holds what was upserted and answers ``query`` from it."""

    def __init__(self, name: str = "mao_knowledge", metadata: dict[str, Any] | None = None) -> None:
        self.name = name
        self.metadata = metadata
        self.rows: dict[str, dict[str, Any]] = {}
        self.upsert_calls: list[dict[str, Any]] = []

    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        self.upsert_calls.append(
            {
                "ids": list(ids),
                "documents": list(documents),
                "metadatas": [dict(m) for m in metadatas],
                "embeddings": [list(e) for e in embeddings],
            }
        )
        for point_id, document, metadata, embedding in zip(
            ids, documents, metadatas, embeddings, strict=True
        ):
            self.rows[point_id] = {
                "document": document,
                "metadata": dict(metadata),
                "embedding": list(embedding),
            }

    def add_legacy_row(
        self, point_id: str, document: str, metadata: dict[str, Any], embedding: list[float]
    ) -> None:
        """Seed a row the way data written before the payload contract looks."""
        self.rows[point_id] = {
            "document": document,
            "metadata": dict(metadata),
            "embedding": list(embedding),
        }

    def count(self) -> int:
        return len(self.rows)

    def get(
        self,
        limit: int | None = None,
        offset: int = 0,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        ordered = list(self.rows.items())[offset : None if limit is None else offset + limit]
        return {
            "ids": [point_id for point_id, _ in ordered],
            "embeddings": [row["embedding"] for _, row in ordered],
            "documents": [row["document"] for _, row in ordered],
            "metadatas": [row["metadata"] for _, row in ordered],
        }

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        probe = query_embeddings[0]
        ranked = sorted(
            self.rows.items(), key=lambda item: -cosine(probe, item[1]["embedding"])
        )[:n_results]
        return {
            "ids": [[point_id for point_id, _ in ranked]],
            "documents": [[row["document"] for _, row in ranked]],
            "metadatas": [[row["metadata"] for _, row in ranked]],
            "distances": [[1.0 - cosine(probe, row["embedding"]) for _, row in ranked]],
        }


class FakeChromaClient:
    """``chromadb.HttpClient`` stand-in. One collection per name."""

    def __init__(self, host: str | None = None, port: int | None = None, settings: Any = None) -> None:
        self.host = host
        self.port = port
        self.settings = settings
        self.collections: dict[str, FakeChromaCollection] = {}

    def get_or_create_collection(
        self, name: str, metadata: dict[str, Any] | None = None
    ) -> FakeChromaCollection:
        if name not in self.collections:
            self.collections[name] = FakeChromaCollection(name=name, metadata=metadata)
        return self.collections[name]

    def get_collection(self, name: str) -> FakeChromaCollection:
        if name not in self.collections:
            raise ValueError(f"collection {name!r} does not exist")
        return self.collections[name]

    def list_collections(self) -> list[FakeChromaCollection]:
        return list(self.collections.values())

    def delete_collection(self, name: str) -> None:
        # Real ChromaDB raises on a collection that is not there, and the
        # "nothing to drop" branch of `vector_store.drop_collection` only exists
        # because of that — a double that popped silently would make the branch
        # untestable.
        if name not in self.collections:
            raise ValueError(f"collection {name!r} does not exist")
        del self.collections[name]

    def heartbeat(self) -> int:
        return 1


class FakeQdrantClient:
    """``qdrant_client.QdrantClient`` stand-in, holding points per collection."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        prefer_grpc: bool = False,
    ) -> None:
        self.url = url
        self.api_key = api_key
        self.dims: dict[str, int] = {}
        self.points: dict[str, dict[int, dict[str, Any]]] = {}
        self.upsert_calls: list[dict[str, Any]] = []
        self.payload_indexes: list[tuple[str, str]] = []
        #: Every collection name a READ addressed. The write side records its own
        #: in `upsert_calls`; comparing the two is how a test sees B4 drift.
        self.query_collections: list[str] = []

    # -- collection management ------------------------------------------------

    def get_collections(self) -> Any:
        return SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in sorted(self.dims)]
        )

    def get_collection(self, collection_name: str) -> Any:
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=SimpleNamespace(size=self.dims[collection_name])
                )
            )
        )

    def create_collection(self, collection_name: str, vectors_config: Any) -> None:
        self.dims[collection_name] = vectors_config.size
        self.points.setdefault(collection_name, {})

    def create_payload_index(self, collection_name: str, field_name: str, **kwargs: Any) -> None:
        self.payload_indexes.append((collection_name, field_name))

    def delete_collection(self, collection_name: str) -> None:
        # Qdrant, like Chroma, does not silently ignore a missing collection.
        if collection_name not in self.dims:
            raise ValueError(f"collection {collection_name!r} does not exist")
        del self.dims[collection_name]
        self.points.pop(collection_name, None)

    def count(self, collection_name: str) -> Any:
        return SimpleNamespace(count=len(self.points.get(collection_name, {})))

    # -- data -----------------------------------------------------------------

    def upsert(self, collection_name: str, points: list[Any]) -> None:
        self.upsert_calls.append({"collection_name": collection_name, "points": list(points)})
        held = self.points.setdefault(collection_name, {})
        for point in points:
            held[point.id] = {"vector": list(point.vector), "payload": dict(point.payload or {})}

    def add_legacy_point(
        self, collection_name: str, point_id: int, vector: list[float], payload: dict[str, Any]
    ) -> None:
        """Seed a point the way data written before the payload contract looks."""
        self.points.setdefault(collection_name, {})[point_id] = {
            "vector": list(vector),
            "payload": dict(payload),
        }

    def query_points(
        self,
        collection_name: str,
        query: list[float],
        limit: int,
        with_payload: bool = True,
    ) -> Any:
        self.query_collections.append(collection_name)
        held = self.points.get(collection_name, {})
        ranked = sorted(held.items(), key=lambda item: -cosine(query, item[1]["vector"]))[:limit]
        return SimpleNamespace(
            points=[
                SimpleNamespace(
                    id=point_id,
                    score=cosine(query, row["vector"]),
                    payload=dict(row["payload"]),
                )
                for point_id, row in ranked
            ]
        )

    def scroll(
        self,
        collection_name: str,
        scroll_filter: Any = None,
        limit: int = 10,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> tuple[list[Any], None]:
        self.query_collections.append(collection_name)
        held = self.points.get(collection_name, {})
        hits = [
            SimpleNamespace(id=point_id, payload=dict(row["payload"]))
            for point_id, row in list(held.items())[:limit]
        ]
        return hits, None
