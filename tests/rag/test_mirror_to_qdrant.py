"""`mao.data.mirror_to_qdrant` had zero importers and zero tests. This is the tests.

Audit B4 named the bridge between the two databases as the thing nothing covered:

    data.mirror_to_qdrant     the bridge, ZERO importers     orphan

R-5 keeps it, deliberately, as a **one-way migration for pre-existing Chroma
data** — the operator's route out of a corpus that was ingested before W3.4 made
ingestion write the configured backend. It is not automated and nothing imports
it (``tests/rag/test_one_vector_write_path.py`` asserts that separately). What it
needs, and did not have, is evidence that it actually works and that it lands on
the same points, with the same payload keys, as the steady-state writer.

The last property is the one that matters most. If the migration and the
steady-state write derived different point ids, an operator who migrated and
then ingested would silently double every chunk — B4 again, one level down. So
the two share :func:`mao.rag.vector_store.point_id_for` and the ``PAYLOAD_*``
keys, and that sharing is asserted here rather than assumed.

No live Chroma and no live Qdrant: the doubles sit at the client seam.
"""

from __future__ import annotations

import pytest

from mao.domains import ALZHEIMERS

from mao.data import mirror_to_qdrant
from mao.rag import vector_store
from mao.rag.retrieval import dense
from mao.rag.vector_store import (
    PAYLOAD_CHUNK_ID,
    PAYLOAD_DOC_ID,
    PAYLOAD_SOURCE,
    PAYLOAD_TEXT,
    QDRANT,
    QdrantVectorWriter,
    VectorStoreError,
)

from .vector_doubles import FakeCfg, FakeChromaCollection, FakeQdrantClient


class _FakeNumpyish:
    """Stands in for the numpy arrays ChromaDB hands back.

    `_safe_list` exists precisely because `not val` and `val or []` raise
    ValueError on one of these, so the double has to be truthiness-hostile in
    the same way or the test proves nothing.
    """

    def __init__(self, values: list) -> None:
        self._values = values

    def __bool__(self) -> bool:
        raise ValueError("truth value of an array with more than one element is ambiguous")

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, index: int):
        return self._values[index]

    def tolist(self) -> list:
        return list(self._values)


@pytest.fixture()
def qdrant_configured(monkeypatch) -> FakeCfg:
    fake = FakeCfg(
        vector_backend=QDRANT,
        qdrant_collection="w34_qdrant",
        chroma_collection="w34_chroma",
    )
    monkeypatch.setattr(vector_store, "cfg", fake)
    return fake


@pytest.fixture()
def populated_chroma() -> FakeChromaCollection:
    collection = FakeChromaCollection(name="w34_chroma")
    for index in range(5):
        collection.add_legacy_row(
            f"legacy-{index}",
            f"passage number {index}",
            {PAYLOAD_SOURCE: f"PMC{index}", "domain": ALZHEIMERS, "unstorable": ["x"]},
            [1.0, float(index) / 10.0, 0.0],
        )
    return collection


@pytest.fixture()
def wired(monkeypatch, qdrant_configured, populated_chroma):
    """`mirror()` against two doubles. Returns the Qdrant double."""
    client = FakeQdrantClient()
    monkeypatch.setattr(mirror_to_qdrant, "_get_chroma_collection", lambda: populated_chroma)
    monkeypatch.setattr(mirror_to_qdrant, "_get_qdrant_client", lambda: client)
    return client


class TestSafeList:
    """ChromaDB returns numpy arrays; the conversion is not incidental."""

    def test_none_becomes_empty(self) -> None:
        assert mirror_to_qdrant._safe_list(None) == []

    def test_an_array_like_is_converted_without_being_truth_tested(self) -> None:
        assert mirror_to_qdrant._safe_list(_FakeNumpyish([1, 2, 3])) == [1, 2, 3]

    def test_a_plain_sequence_survives(self) -> None:
        assert mirror_to_qdrant._safe_list((1, 2)) == [1, 2]


class TestPointIdDerivation:
    def test_the_mirror_and_the_write_path_derive_the_same_point_id(self) -> None:
        """The single most important assertion in this file.

        Two derivations would double every chunk for an operator who migrated
        and then ingested — the same undetected divergence as B4, one level down.
        """
        for chunk_id in ("legacy-0", "c2_" + "a" * 64, "0123456789ab"):
            assert mirror_to_qdrant._chroma_id_to_qdrant_id(chunk_id) == (
                vector_store.point_id_for(chunk_id)
            )

    def test_it_is_deterministic_and_inside_qdrant_s_range(self) -> None:
        first = mirror_to_qdrant._chroma_id_to_qdrant_id("legacy-0")
        assert first == mirror_to_qdrant._chroma_id_to_qdrant_id("legacy-0")
        assert 0 <= first < 2**63
        assert first != mirror_to_qdrant._chroma_id_to_qdrant_id("legacy-1")


class TestBuildPoints:
    def test_the_payload_carries_the_declared_keys(self) -> None:
        points = mirror_to_qdrant._build_points(
            ids=["legacy-0"],
            embeddings=[[1.0, 0.0, 0.0]],
            documents=["passage number 0"],
            metadatas=[{PAYLOAD_SOURCE: "PMC0", "domain": ALZHEIMERS}],
        )
        (point,) = points
        assert point.payload[PAYLOAD_CHUNK_ID] == "legacy-0"
        assert point.payload[PAYLOAD_TEXT] == "passage number 0"
        assert point.payload[PAYLOAD_SOURCE] == "PMC0"
        assert point.payload[PAYLOAD_DOC_ID] == "PMC0"
        assert point.payload["domain"] == ALZHEIMERS

    def test_a_row_with_no_source_falls_back_to_its_chroma_id(self) -> None:
        """Pre-W3.4 rows may carry no `source` at all; they still need a doc_id."""
        (point,) = mirror_to_qdrant._build_points(
            ids=["legacy-0"], embeddings=[[1.0, 0.0]], documents=["text"], metadatas=[{}]
        )
        assert point.payload[PAYLOAD_SOURCE] == "legacy-0"
        assert point.payload[PAYLOAD_DOC_ID] == "legacy-0"

    def test_a_row_with_no_embedding_is_skipped_not_written_empty(self) -> None:
        points = mirror_to_qdrant._build_points(
            ids=["a", "b"],
            embeddings=[[], [1.0, 0.0]],
            documents=["", "text"],
            metadatas=[{}, {}],
        )
        assert [point.payload[PAYLOAD_CHUNK_ID] for point in points] == ["b"]

    def test_non_scalar_metadata_is_dropped_rather_than_sent(self) -> None:
        (point,) = mirror_to_qdrant._build_points(
            ids=["legacy-0"],
            embeddings=[[1.0, 0.0]],
            documents=["text"],
            metadatas=[{PAYLOAD_SOURCE: "PMC0", "sections": ["intro"]}],
        )
        assert "sections" not in point.payload


class TestMirrorRun:
    def test_a_dry_run_counts_and_touches_no_qdrant(
        self, monkeypatch, qdrant_configured, populated_chroma
    ) -> None:
        monkeypatch.setattr(mirror_to_qdrant, "_get_chroma_collection", lambda: populated_chroma)

        def _refuse():
            raise AssertionError("a dry run opened a Qdrant client")

        monkeypatch.setattr(mirror_to_qdrant, "_get_qdrant_client", _refuse)
        assert mirror_to_qdrant.mirror(dry_run=True) == 0

    def test_it_creates_the_collection_at_the_observed_dimension(self, wired) -> None:
        mirror_to_qdrant.mirror(batch_size=2)
        assert wired.dims == {"w34_qdrant": 3}

    def test_every_document_is_migrated_across_batches(self, wired) -> None:
        """Batch size smaller than the corpus: the pagination loop is the risk."""
        assert mirror_to_qdrant.mirror(batch_size=2) == 5
        assert len(wired.points["w34_qdrant"]) == 5
        assert len(wired.upsert_calls) == 3, "5 documents at batch_size=2 is 3 upserts"

    def test_it_writes_the_collection_the_read_path_queries(
        self, monkeypatch, wired, qdrant_configured
    ) -> None:
        """The migration target is resolved by `collection_name`, like everything else."""
        mirror_to_qdrant.mirror(batch_size=10)
        monkeypatch.setattr(dense, "_get_qdrant_client", lambda: wired)
        monkeypatch.setattr(dense, "embed_query", lambda query: [1.0, 0.0, 0.0])
        results = dense._vector_search_qdrant("passage", 5)
        assert wired.query_collections == ["w34_qdrant"]
        assert {hit[PAYLOAD_CHUNK_ID] for hit in results} == {f"legacy-{i}" for i in range(5)}
        assert all(hit[PAYLOAD_DOC_ID].startswith("PMC") for hit in results)

    def test_a_dimension_mismatch_refuses_rather_than_mixing_two_spaces(
        self, monkeypatch, wired
    ) -> None:
        wired.create_collection("w34_qdrant", type("V", (), {"size": 768})())
        with pytest.raises(VectorStoreError, match="dim=768"):
            mirror_to_qdrant.mirror(batch_size=10)

    def test_a_collection_with_no_stored_embeddings_raises(
        self, monkeypatch, qdrant_configured
    ) -> None:
        empty = FakeChromaCollection(name="w34_chroma")
        empty.add_legacy_row("legacy-0", "text", {}, [])
        monkeypatch.setattr(mirror_to_qdrant, "_get_chroma_collection", lambda: empty)
        monkeypatch.setattr(mirror_to_qdrant, "_get_qdrant_client", FakeQdrantClient)
        with pytest.raises(RuntimeError, match="no embeddings"):
            mirror_to_qdrant.mirror(batch_size=10)


class TestMigratedAndIngestedDataAgree:
    """The property that makes the retained mirror safe to run."""

    def test_a_migrated_chunk_and_an_ingested_chunk_land_on_one_point(
        self, monkeypatch, qdrant_configured
    ) -> None:
        chroma = FakeChromaCollection(name="w34_chroma")
        chroma.add_legacy_row(
            "shared-chunk", "the same passage", {PAYLOAD_SOURCE: "PMC7"}, [1.0, 0.0, 0.0]
        )
        client = FakeQdrantClient()
        monkeypatch.setattr(mirror_to_qdrant, "_get_chroma_collection", lambda: chroma)
        monkeypatch.setattr(mirror_to_qdrant, "_get_qdrant_client", lambda: client)
        mirror_to_qdrant.mirror(batch_size=10)
        migrated = dict(client.points["w34_qdrant"])

        vector_store.write_chunks(
            [
                {
                    PAYLOAD_CHUNK_ID: "shared-chunk",
                    PAYLOAD_TEXT: "the same passage",
                    PAYLOAD_SOURCE: "PMC7",
                }
            ],
            writer=QdrantVectorWriter(client),
            embed=lambda texts: [[1.0, 0.0, 0.0] for _ in texts],
        )

        assert set(client.points["w34_qdrant"]) == set(migrated), (
            "ingesting a chunk that was already migrated created a SECOND point. "
            "The mirror and the write path must derive one point id per chunk id."
        )
        stored = client.points["w34_qdrant"][vector_store.point_id_for("shared-chunk")]
        assert stored["payload"][PAYLOAD_CHUNK_ID] == "shared-chunk"
        assert stored["payload"][PAYLOAD_DOC_ID] == "PMC7"
