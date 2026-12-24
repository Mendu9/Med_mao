"""W3.4 / audit blocker B4: one vector write path, and drift that is visible.

B4 was not "ingestion uses the wrong database". It was **undetected
divergence**: all ingestion wrote ChromaDB, ``cfg.vector_backend`` defaulted to
Qdrant, the bridge between them had zero importers and zero tests, and a
benchmark could measure a Qdrant collection that no longer reflected what was
ingested with nothing saying so. Unifying the write path without making
divergence visible would not close it — the next edit would re-open it in
silence.

So this file asserts four separable properties, each of which fails loudly on
its own:

1. **One resolution.** Read and write take the SAME reading of
   ``cfg.vector_backend`` and the SAME backend-to-collection mapping. The tests
   patch exactly one name — ``mao.rag.vector_store.cfg`` — and both sides move.
   A test that needed two patches would have found a second dispatch.
2. **One key contract.** A chunk written through
   :func:`mao.rag.vector_store.write_chunks` is read back by
   :mod:`mao.rag.retrieval.dense` with its ``chunk_id`` and ``doc_id`` intact,
   on both backends, through the same store double. A one-sided key rename
   fails the round trip.
3. **One writer.** No ingestion module constructs a vector client of its own,
   and the full set of modules in ``mao/`` that construct one is pinned with a
   reason for each. Adding a second write path is a red build.
4. **The mirror is off the steady-state path** (R-5): nothing in ``mao/``
   imports it.

No test here requires a live Qdrant or a live ChromaDB. The doubles live in
``tests/rag/vector_doubles.py`` and sit at the client seam.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from mao.domains import ALZHEIMERS

from mao.rag import vector_store
from mao.rag.retrieval import dense
from mao.rag.vector_store import (
    CHROMADB,
    PAYLOAD_CHUNK_ID,
    PAYLOAD_DOC_ID,
    PAYLOAD_SOURCE,
    PAYLOAD_TEXT,
    QDRANT,
    ChromaVectorWriter,
    QdrantVectorWriter,
    VectorStoreError,
)

from .vector_doubles import FakeChromaClient, FakeChromaCollection, FakeCfg, FakeQdrantClient

REPO = pathlib.Path(__file__).resolve().parents[2]
MAO = REPO / "mao"

#: One 3-dim embedding space for every double in this file.
_PROBE = [1.0, 0.0, 0.0]


def _embed(texts: list[str]) -> list[list[float]]:
    """Deterministic 3-dim embeddings. Never loads sentence-transformers."""
    return [[1.0, float(len(text) % 7) / 10.0, 0.0] for text in texts]


def _chunk(chunk_id: str = "chunk-a", source: str = "PMC123", **extra: object) -> dict:
    base = {
        PAYLOAD_CHUNK_ID: chunk_id,
        PAYLOAD_TEXT: "amyloid beta aggregation in the hippocampus",
        PAYLOAD_SOURCE: source,
        "title": "A paper",
        "domain": ALZHEIMERS,
        "chunk_index": 3,
        "entities": "amyloid,hippocampus",
    }
    base.update(extra)
    return base


@pytest.fixture()
def chromadb_configured(monkeypatch) -> FakeCfg:
    """Point the ONE config reading at Chroma. Read and write both follow."""
    fake = FakeCfg(vector_backend=CHROMADB, chroma_collection="w34_chroma")
    monkeypatch.setattr(vector_store, "cfg", fake)
    return fake


@pytest.fixture()
def qdrant_configured(monkeypatch) -> FakeCfg:
    """Point the ONE config reading at Qdrant. Read and write both follow."""
    fake = FakeCfg(
        vector_backend=QDRANT,
        qdrant_collection="w34_qdrant",
        chroma_collection="w34_chroma",
    )
    monkeypatch.setattr(vector_store, "cfg", fake)
    return fake


# ---------------------------------------------------------------------------
# 1. One resolution
# ---------------------------------------------------------------------------


class TestReadAndWriteResolveOneTarget:
    """The half of B4 that is about *selection*: which database, which collection."""

    @pytest.mark.parametrize(
        ("backend", "expected_collection"),
        [(CHROMADB, "w34_chroma"), (QDRANT, "w34_qdrant")],
    )
    def test_one_config_reading_moves_both_sides(
        self, monkeypatch, backend: str, expected_collection: str
    ) -> None:
        """Patch one name; the read dispatch and the write dispatch both follow.

        This is the property that makes B4 structurally unreachable. Before
        W3.4 the read leg read ``cfg.vector_backend`` and ingestion read nothing
        at all — it just opened Chroma. Now both call
        ``vector_store.resolve_backend()``, so there is one place to get wrong.
        """
        monkeypatch.setattr(
            vector_store,
            "cfg",
            FakeCfg(
                vector_backend=backend,
                chroma_collection="w34_chroma",
                qdrant_collection="w34_qdrant",
            ),
        )

        legs: list[str] = []
        monkeypatch.setattr(dense, "_vector_search_chroma", lambda q, n: legs.append(CHROMADB) or [])
        monkeypatch.setattr(dense, "_vector_search_qdrant", lambda q, n: legs.append(QDRANT) or [])
        dense._vector_search("amyloid", 3)

        writer = vector_store.get_vector_writer()

        assert legs == [backend], f"the read leg did not follow vector_backend={backend!r}"
        assert writer.target.backend == backend
        assert writer.target.collection == expected_collection
        assert vector_store.collection_name() == expected_collection

    def test_the_entity_leg_dispatches_from_the_same_reading(
        self, monkeypatch, chromadb_configured: FakeCfg
    ) -> None:
        """`_entity_search` is the second read leg and it dispatched separately.

        Configured to CHROMADB deliberately, against a repository whose `.env`
        says `VECTOR_BACKEND=qdrant`: a leg that took its own reading of the real
        config would dispatch to Qdrant here and be caught. Asserting the
        *configured* value would have been satisfied by the ambient one.
        """
        from mao.rag.retrieval import graph

        legs: list[str] = []
        monkeypatch.setattr(graph, "_entity_search_chroma", lambda e, n: legs.append(CHROMADB) or [])
        monkeypatch.setattr(graph, "_entity_search_qdrant", lambda e, n: legs.append(QDRANT) or [])
        graph._entity_search(["amyloid"], 3)
        assert legs == [CHROMADB]

    def test_an_unrecognised_backend_is_refused_rather_than_silently_local(
        self, monkeypatch
    ) -> None:
        """``VECTOR_BACKEND=qdrnat`` used to select the local store in silence.

        That is the shape B4 hid behind: a typo that makes the read path and
        the write path agree on the *wrong* database, or disagree, with no
        signal either way.
        """
        monkeypatch.setattr(vector_store, "cfg", FakeCfg(vector_backend="qdrnat"))
        with pytest.raises(VectorStoreError, match="qdrnat"):
            vector_store.resolve_backend()
        with pytest.raises(VectorStoreError):
            vector_store.collection_name()
        with pytest.raises(VectorStoreError):
            vector_store.get_vector_writer()

    def test_the_resolved_target_names_backend_collection_and_endpoint(
        self, qdrant_configured: FakeCfg
    ) -> None:
        """What a person sees in an ingestion log, and in the dense leg's log."""
        target = vector_store.describe_target()
        assert target.backend == QDRANT
        assert target.collection == "w34_qdrant"
        assert target.endpoint == "https://qdrant.invalid"
        assert str(target) == "qdrant:w34_qdrant @ https://qdrant.invalid"

    def test_the_qdrant_read_queries_the_collection_the_write_wrote(
        self, monkeypatch, qdrant_configured: FakeCfg
    ) -> None:
        """The collection name, end to end, through one client double.

        ``chroma_collection`` and ``qdrant_collection`` are deliberately
        different here, so a read that consulted the wrong one addresses a
        collection that does not exist rather than coincidentally the right one.
        """
        client = FakeQdrantClient()
        vector_store.write_chunks([_chunk()], writer=QdrantVectorWriter(client), embed=_embed)

        monkeypatch.setattr(dense, "_get_qdrant_client", lambda: client)
        monkeypatch.setattr(dense, "embed_query", lambda query: _PROBE)
        dense._vector_search_qdrant("amyloid", 5)

        assert [call["collection_name"] for call in client.upsert_calls] == ["w34_qdrant"]
        assert client.query_collections == ["w34_qdrant"]

    def test_the_chroma_read_opens_the_collection_the_write_wrote(
        self, monkeypatch, chromadb_configured: FakeCfg
    ) -> None:
        """Same property on the Chroma side, through the real `_get_collection`."""
        import chromadb

        clients: list[FakeChromaClient] = []
        # One server behind both clients: the writer opens its own connection
        # and the read leg opens another, exactly as an ingestion process and a
        # serving process would. They must still land on one collection.
        server: dict = {}

        def _factory(**kwargs: object) -> FakeChromaClient:
            client = FakeChromaClient(**kwargs)  # type: ignore[arg-type]
            client.collections = server
            clients.append(client)
            return client

        monkeypatch.setattr(chromadb, "HttpClient", _factory)
        # The dense leg caches its collection in a module global; clear it so
        # this test opens one rather than reusing whatever a previous test left.
        monkeypatch.setattr(dense, "_chroma_client", None)
        monkeypatch.setattr(dense, "_chroma_collection", None)

        write_writer = ChromaVectorWriter()
        vector_store.write_chunks([_chunk()], writer=write_writer, embed=_embed)
        read_collection = dense._get_collection()

        assert len(clients) == 2, "the writer and the read leg each opened a connection"
        assert sorted(server) == ["w34_chroma"], "two clients, one collection"
        assert read_collection.name == "w34_chroma"
        assert read_collection.count() == 1, (
            "the read leg opened a different collection from the one just written"
        )


# ---------------------------------------------------------------------------
# 2. One key contract
# ---------------------------------------------------------------------------


class TestThePayloadKeyContract:
    """The half of B4 that is about *shape*: a read and a write that disagree
    about the payload key for ``chunk_id`` re-create the defect one level down."""

    def test_the_declared_keys_are_the_spellings_already_on_disk(self) -> None:
        """These are literals on purpose: data written before W3.4 uses them.

        Renaming a constant would move the writer and the reader together and a
        round-trip test alone would still pass — while every already-stored
        point became unreadable. So the spellings are pinned as well.
        """
        assert PAYLOAD_CHUNK_ID == "chunk_id"
        assert PAYLOAD_DOC_ID == "doc_id"
        assert PAYLOAD_SOURCE == "source"
        assert PAYLOAD_TEXT == "text"
        assert vector_store.PAYLOAD_KEYS == ("chunk_id", "doc_id", "source", "text")

    def test_a_chroma_write_is_read_back_with_its_ids(
        self, monkeypatch, chromadb_configured: FakeCfg
    ) -> None:
        collection = FakeChromaCollection()
        vector_store.write_chunks(
            [_chunk(chunk_id="chunk-a", source="PMC123")],
            writer=ChromaVectorWriter(collection),
            embed=_embed,
        )

        monkeypatch.setattr(dense, "_get_collection", lambda: collection)
        monkeypatch.setattr(dense, "embed_query", lambda query: _PROBE)
        results = dense._vector_search_chroma("amyloid", 5)

        assert results, "the write landed but the read returned nothing"
        hit = results[0]
        assert hit[PAYLOAD_CHUNK_ID] == "chunk-a"
        assert hit[PAYLOAD_DOC_ID] == "PMC123"
        assert hit[PAYLOAD_SOURCE] == "PMC123"
        assert hit[PAYLOAD_TEXT].startswith("amyloid beta")
        assert hit["domain"] == ALZHEIMERS

    def test_a_qdrant_write_is_read_back_with_its_ids(
        self, monkeypatch, qdrant_configured: FakeCfg
    ) -> None:
        client = FakeQdrantClient()
        vector_store.write_chunks(
            [_chunk(chunk_id="chunk-a", source="PMC123")],
            writer=QdrantVectorWriter(client),
            embed=_embed,
        )

        monkeypatch.setattr(dense, "_get_qdrant_client", lambda: client)
        monkeypatch.setattr(dense, "embed_query", lambda query: _PROBE)
        results = dense._vector_search_qdrant("amyloid", 5)

        assert results, "the write landed but the read returned nothing"
        hit = results[0]
        assert hit[PAYLOAD_CHUNK_ID] == "chunk-a"
        assert hit[PAYLOAD_DOC_ID] == "PMC123"
        assert hit[PAYLOAD_SOURCE] == "PMC123"
        assert hit[PAYLOAD_TEXT].startswith("amyloid beta")
        assert hit["domain"] == ALZHEIMERS

    def test_both_backends_read_back_the_same_chunk_identically(
        self, monkeypatch, qdrant_configured: FakeCfg
    ) -> None:
        """One chunk, written to both stores, read back to the same identity.

        This is B4 stated as an assertion: whatever ``vector_backend`` names,
        the corpus a query sees is the corpus that was ingested.
        """
        chunk = _chunk(chunk_id="chunk-a", source="PMC123")
        collection = FakeChromaCollection()
        client = FakeQdrantClient()
        # Writing BOTH stores is exactly the mismatch F1 refuses by default, and
        # exactly the case an override exists for: the point of this test is to
        # compare the two read-backs, and it says so at the call site.
        both = vector_store.BackendOverride("comparing read-back across both backends")
        vector_store.write_chunks(
            [chunk], writer=ChromaVectorWriter(collection), embed=_embed, override=both
        )
        vector_store.write_chunks([chunk], writer=QdrantVectorWriter(client), embed=_embed)

        monkeypatch.setattr(dense, "_get_collection", lambda: collection)
        monkeypatch.setattr(dense, "_get_qdrant_client", lambda: client)
        monkeypatch.setattr(dense, "embed_query", lambda query: _PROBE)

        from_chroma = dense._vector_search_chroma("amyloid", 5)[0]
        from_qdrant = dense._vector_search_qdrant("amyloid", 5)[0]

        identity = (PAYLOAD_CHUNK_ID, PAYLOAD_DOC_ID, PAYLOAD_SOURCE, PAYLOAD_TEXT, "domain")
        assert {key: from_chroma[key] for key in identity} == {
            key: from_qdrant[key] for key in identity
        }

    def test_the_qdrant_point_id_is_derived_from_the_chunk_id(
        self, qdrant_configured: FakeCfg
    ) -> None:
        """Qdrant takes only an int or a UUID, so the chunk id cannot be the point id.

        The derivation is shared with `mao.data.mirror_to_qdrant`, so a migrated
        chunk and an ingested chunk land on one point instead of two.
        """
        client = FakeQdrantClient()
        vector_store.write_chunks([_chunk(chunk_id="chunk-a")], writer=QdrantVectorWriter(client), embed=_embed)
        (point,) = client.upsert_calls[0]["points"]
        assert point.id == vector_store.point_id_for("chunk-a")
        assert 0 <= point.id < 2**63
        assert point.payload[PAYLOAD_CHUNK_ID] == "chunk-a"

    def test_a_chunk_with_no_chunk_id_is_refused_not_silently_written(
        self, chromadb_configured: FakeCfg
    ) -> None:
        """The chunk id is the join key for every later benchmark."""
        collection = FakeChromaCollection()
        broken = _chunk()
        del broken[PAYLOAD_CHUNK_ID]
        with pytest.raises(VectorStoreError, match="chunk_id"):
            vector_store.write_chunks([broken], writer=ChromaVectorWriter(collection), embed=_embed)
        assert collection.count() == 0

    def test_a_chunk_with_no_doc_id_or_source_is_refused(
        self, chromadb_configured: FakeCfg
    ) -> None:
        collection = FakeChromaCollection()
        broken = _chunk()
        del broken[PAYLOAD_SOURCE]
        with pytest.raises(VectorStoreError, match="doc_id"):
            vector_store.write_chunks([broken], writer=ChromaVectorWriter(collection), embed=_embed)
        assert collection.count() == 0

    def test_an_explicit_doc_id_beats_the_source_fallback(
        self, chromadb_configured: FakeCfg
    ) -> None:
        collection = FakeChromaCollection()
        vector_store.write_chunks(
            [_chunk(source="ingest-run-7", **{PAYLOAD_DOC_ID: "PMC999"})],
            writer=ChromaVectorWriter(collection),
            embed=_embed,
        )
        (row,) = collection.rows.values()
        assert row["metadata"][PAYLOAD_DOC_ID] == "PMC999"
        assert row["metadata"][PAYLOAD_SOURCE] == "ingest-run-7"

    def test_legacy_rows_with_no_ids_still_fall_back_to_the_store_id(
        self, monkeypatch, qdrant_configured: FakeCfg
    ) -> None:
        """Tolerance for data written before this contract, deliberately kept.

        The brief is explicit: new writes must carry explicit ids, but the read
        side must keep tolerating rows that do not.
        """
        collection = FakeChromaCollection()
        collection.add_legacy_row("legacy-chroma-id", "older text", {}, [1.0, 0.0, 0.0])
        client = FakeQdrantClient()
        client.add_legacy_point("w34_qdrant", 4242, [1.0, 0.0, 0.0], {PAYLOAD_TEXT: "older text"})

        monkeypatch.setattr(dense, "_get_collection", lambda: collection)
        monkeypatch.setattr(dense, "_get_qdrant_client", lambda: client)
        monkeypatch.setattr(dense, "embed_query", lambda query: _PROBE)

        assert dense._vector_search_chroma("older", 5)[0][PAYLOAD_CHUNK_ID] == "legacy-chroma-id"
        assert dense._vector_search_qdrant("older", 5)[0][PAYLOAD_CHUNK_ID] == "4242"

    def test_an_empty_stored_id_does_not_beat_the_store_id_fallback(
        self, monkeypatch, qdrant_configured: FakeCfg
    ) -> None:
        """W3.4/F5. The `**payload` splat let a present-but-EMPTY key win.

        `doc_id` was fixed for this in the first round and `chunk_id` was not —
        the same class of bug as Task 3's F5. An empty chunk_id is a join key that
        joins to nothing, and it would have reached a benchmark looking like data.
        """
        blank = {PAYLOAD_CHUNK_ID: "", PAYLOAD_DOC_ID: "", PAYLOAD_SOURCE: "PMC9"}
        collection = FakeChromaCollection()
        collection.add_legacy_row("chroma-store-id", "older text", blank, [1.0, 0.0, 0.0])
        client = FakeQdrantClient()
        client.add_legacy_point(
            "w34_qdrant", 777, [1.0, 0.0, 0.0], {**blank, PAYLOAD_TEXT: "older text"}
        )

        monkeypatch.setattr(dense, "_get_collection", lambda: collection)
        monkeypatch.setattr(dense, "_get_qdrant_client", lambda: client)
        monkeypatch.setattr(dense, "embed_query", lambda query: _PROBE)

        from_chroma = dense._vector_search_chroma("older", 5)[0]
        from_qdrant = dense._vector_search_qdrant("older", 5)[0]
        assert from_chroma[PAYLOAD_CHUNK_ID] == "chroma-store-id"
        assert from_qdrant[PAYLOAD_CHUNK_ID] == "777"
        assert from_chroma[PAYLOAD_DOC_ID] == "PMC9"
        assert from_qdrant[PAYLOAD_DOC_ID] == "PMC9"

    def test_a_non_scalar_metadata_value_is_coerced_not_dropped(
        self, chromadb_configured: FakeCfg
    ) -> None:
        """Chroma metadata must be a scalar; the coercion is applied for both
        backends so the two stores hold the same values."""
        collection = FakeChromaCollection()
        vector_store.write_chunks(
            [_chunk(sections=["intro", "methods"], reviewed=None)],
            writer=ChromaVectorWriter(collection),
            embed=_embed,
        )
        (row,) = collection.rows.values()
        assert row["metadata"]["sections"] == "['intro', 'methods']"
        assert "reviewed" not in row["metadata"], "None is dropped, not stringified"


# ---------------------------------------------------------------------------
# 3. One writer
# ---------------------------------------------------------------------------


class TestWriteChunksDispatchesOnTheConfiguredBackend:
    """Both values of ``cfg.vector_backend``, through the real client seam."""

    def test_the_default_writer_is_chroma_when_chromadb_is_configured(
        self, monkeypatch, chromadb_configured: FakeCfg
    ) -> None:
        import chromadb
        import qdrant_client

        clients: list[FakeChromaClient] = []
        monkeypatch.setattr(
            chromadb,
            "HttpClient",
            lambda **kwargs: clients.append(FakeChromaClient(**kwargs)) or clients[-1],
        )
        qdrant_clients: list[FakeQdrantClient] = []
        monkeypatch.setattr(
            qdrant_client,
            "QdrantClient",
            lambda **kwargs: qdrant_clients.append(FakeQdrantClient(**kwargs)) or qdrant_clients[-1],
        )

        assert vector_store.write_chunks([_chunk()], embed=_embed) == 1
        assert clients[0].collections["w34_chroma"].count() == 1
        assert qdrant_clients == [], "a chromadb-configured write reached Qdrant"

    def test_the_default_writer_is_qdrant_when_qdrant_is_configured(
        self, monkeypatch, qdrant_configured: FakeCfg
    ) -> None:
        import chromadb
        import qdrant_client

        chroma_clients: list[FakeChromaClient] = []
        monkeypatch.setattr(
            chromadb,
            "HttpClient",
            lambda **kwargs: chroma_clients.append(FakeChromaClient(**kwargs)) or chroma_clients[-1],
        )
        clients: list[FakeQdrantClient] = []
        monkeypatch.setattr(
            qdrant_client,
            "QdrantClient",
            lambda **kwargs: clients.append(FakeQdrantClient(**kwargs)) or clients[-1],
        )

        assert vector_store.write_chunks([_chunk()], embed=_embed) == 1
        assert clients[0].dims == {"w34_qdrant": 3}, "the collection was not created at the embedding dim"
        assert len(clients[0].points["w34_qdrant"]) == 1
        assert chroma_clients == [], "a qdrant-configured write reached ChromaDB"

    def test_a_qdrant_dimension_mismatch_is_refused(self, qdrant_configured: FakeCfg) -> None:
        client = FakeQdrantClient()
        client.create_collection("w34_qdrant", type("V", (), {"size": 768})())
        with pytest.raises(VectorStoreError, match="dim=768"):
            vector_store.write_chunks([_chunk()], writer=QdrantVectorWriter(client), embed=_embed)

    def test_a_transport_failure_is_logged_and_the_shortfall_is_returned(
        self, chromadb_configured: FakeCfg, caplog
    ) -> None:
        """Today's ingestion swallowed a failed upsert and kept counting. The
        count now reflects what actually landed, and the log says so."""

        class _Flaky(ChromaVectorWriter):
            def upsert(self, records):  # type: ignore[override]
                raise RuntimeError("chroma unreachable")

        with caplog.at_level("WARNING"):
            written = vector_store.write_chunks(
                [_chunk(chunk_id="a"), _chunk(chunk_id="b")],
                writer=_Flaky(FakeChromaCollection()),
                embed=_embed,
                batch_size=1,
            )
        assert written == 0
        assert "shortfall" in caplog.text
        assert "chroma unreachable" in caplog.text

    def test_batch_size_one_writes_every_chunk(self, chromadb_configured: FakeCfg) -> None:
        """`ingest_alzheimers` passes batch_size=1 to bound embedder memory."""
        collection = FakeChromaCollection()
        chunks = [_chunk(chunk_id=f"chunk-{i}") for i in range(5)]
        written = vector_store.write_chunks(
            chunks, writer=ChromaVectorWriter(collection), embed=_embed, batch_size=1
        )
        assert written == 5
        assert len(collection.upsert_calls) == 5
        assert collection.count() == 5

    def test_an_empty_write_resolves_no_target_at_all(
        self, monkeypatch, chromadb_configured: FakeCfg
    ) -> None:
        """An ingestion step that found nothing to write must not resolve a
        backend, so it cannot fail on a misconfigured VECTOR_BACKEND it never
        needed — and cannot open a connection for zero chunks."""

        def _refuse(*args: object, **kwargs: object):
            pytest.fail("an empty write resolved a vector target")

        monkeypatch.setattr(vector_store, "get_vector_writer", _refuse)
        assert vector_store.write_chunks([], embed=_embed) == 0


# ---------------------------------------------------------------------------
# 4. No second write path, and the mirror is off the steady-state path
# ---------------------------------------------------------------------------


#: Every module in `mao/` allowed to construct a vector-store client, and why.
#: This is a census, not a style rule: a second construction site is how the
#: write path and the read path came to be different databases in the first
#: place. Adding an entry here is a deliberate act with a reason attached.
VECTOR_CLIENT_SITES: dict[str, str] = {
    "mao/rag/vector_store.py": "the declared write path (W3.4)",
    "mao/rag/retrieval/dense.py": "the declared read path; owns the client singletons",
    "mao/data/mirror_to_qdrant.py": "the explicitly-invoked one-way migration (R-5)",
    "mao/api/routes/health.py": "a liveness ping; reads and writes no corpus data",
    "scripts/w8_downstream.py": "W8 M8D package check: one read-only get_aliases listing (Group-D Join JC-1)",
    # Was a KNOWN RESIDUAL under W3.4 — it hardcoded the literal "mao_knowledge"
    # and its own localhost:8000, so it could follow neither a backend nor a
    # per-worktree suffix. §7.1 makes a bare name a trap rather than merely stale
    # (it would audit the unsuffixed collection and report coverage for a corpus
    # no worktree serves), so it now resolves through `describe_target(CHROMADB)`
    # and REFUSES when the configured backend is not ChromaDB. Still RETIRE-marked
    # in audit 3.1 with zero importers; it is honest now rather than alive.
    "mao/eval/audit_dataset.py": "eval-side ChromaDB reader; derives its target from "
                                 "vector_store and refuses under a non-chroma backend; "
                                 "zero importers, RETIRE in audit 3.1",
    # W3.4/F7: outside `mao/`, which is why the first census never saw it.
    "deploy/huggingface/space_entrypoint.py": "HF Space keep-alive ping; reads and "
                                              "writes no corpus data",
    # Wave 5 B2, moved from vector_topology.py by D-03 HA (C-1): `local_qdrant_client()`
    # opens ":memory:" or a local DIRECTORY — an in-process store with no server. It cannot
    # address the configured backend, so it is not a second write path; the cluster is
    # reached only via vector_store. The D-03 HA replica and its scripts use this one.
    "mao/rag/local_qdrant.py": "Qdrant local mode (':memory:' or a directory) for replay tests, the "
                               "native-sparse leg and the read-only D-03 replica; never the cluster",
}

#: Every module in `mao/` allowed to read `cfg.vector_backend` directly, and why.
#: Two readings that disagree is B4's exact mechanism, so the set is pinned even
#: though one of the entries is deliberately a different store.
VECTOR_BACKEND_READERS: dict[str, str] = {
    "mao/rag/vector_store.py": "declares resolve_backend(); the reading everything "
                               "on the evidence-corpus path shares",
    # W3.4/F2: the census now also catches the raw env var, which bypasses cfg.
    # This is the file that legitimately turns the env var into cfg.vector_backend.
    "mao/core/config.py": "reads the VECTOR_BACKEND environment variable to build "
                          "cfg.vector_backend; the one env read",
    "mao/memory/mem0_handler.py": "the 'mao_memory' collection — per-user conversation "
                                  "memory, a different store for a different purpose, "
                                  "and it falls back to Chroma when Qdrant credentials "
                                  "are absent where the corpus path refuses",
}

INGESTION_MODULES = (
    "mao/data/ingest_alzheimers.py",
    "mao/data/ingest_pubmed.py",
    "mao/data/ingest_wikipedia.py",
)


#: Every spelling of "build a vector-store client" a contributor might reach for.
#: W3.4/F2: the first version of this census matched `chromadb.HttpClient(...)` and
#: a bare `QdrantClient(...)` only, so three ordinary idioms walked through it —
#: `from chromadb import HttpClient`, `import qdrant_client as qc; qc.QdrantClient(...)`
#: and any other alias. A guard that catches only the spelling the author happened
#: to use is most of the way to no guard, and this census IS what keeps B4 closed.
#: R-33b (Task 8): three more spellings were still GREEN, and the first of them is
#: not an exotic one — `chromadb.Client()` is the ORDINARY in-process constructor
#: a contributor adding a local-dev ingester reaches for, and it opens a store
#: with no host, no port and no relation to the configured backend at all.
_CLIENT_CONSTRUCTORS = frozenset(
    {
        "HttpClient",
        "PersistentClient",
        "AsyncHttpClient",
        "QdrantClient",
        "AsyncQdrantClient",
        "Client",
        "EphemeralClient",
        "CloudClient",
    }
)

#: The modules whose `X()` calls are vector-store constructions. Needed because
#: `Client` is far too common a name to match on its own: `openai.Client()` and
#: `groq.Client()` are not vector stores. An attribute call is checked against the
#: attribute's own root (`chromadb.Client` -> `chromadb`); a bare call is checked
#: against what the file imported it FROM.
_CLIENT_MODULES = frozenset({"chromadb", "qdrant_client"})

#: Constructor names distinctive enough that the module they came from does not
#: have to be established. Kept separate so widening `_CLIENT_CONSTRUCTORS` with
#: another generic word cannot silently widen this set too.
_UNAMBIGUOUS_CONSTRUCTORS = frozenset(
    {"HttpClient", "PersistentClient", "AsyncHttpClient", "QdrantClient", "AsyncQdrantClient"}
)

#: W3.4/F7: the guard scopes to where the code actually lives, not just `mao/`.
#: `deploy/huggingface/space_entrypoint.py` builds a QdrantClient outside `mao/`.
SCANNED_ROOTS = ("mao", "app", "scripts", "deploy")


def _python_files() -> list[pathlib.Path]:
    return sorted(
        path
        for root in SCANNED_ROOTS
        for path in (REPO / root).rglob("*.py")
    )


def _relative(path: pathlib.Path) -> str:
    return str(path.relative_to(REPO)).replace("\\", "/")


def _import_bindings(tree: ast.AST) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """What each local name in this file was imported as.

    Two maps, because the two spellings need different treatment:

    * ``modules``: ``import chromadb as cdb`` -> ``{"cdb": "chromadb"}``, so an
      attribute call can be traced back to the package it came from.
    * ``names``: ``from chromadb import HttpClient as HC`` ->
      ``{"HC": ("chromadb", "HttpClient")}``. R-33b: the aliased import was GREEN
      because the census matched the CALL-SITE name, and the call site says
      ``HC``. Resolving the alias is what closes it — and it closes the whole
      shape, not the one alias someone happened to write.
    """
    modules: dict[str, str] = {}
    names: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules[alias.asname or alias.name.split(".")[0]] = alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            root = node.module.split(".")[0]
            for alias in node.names:
                names[alias.asname or alias.name] = (root, alias.name)
    return modules, names


def _attribute_root(node: ast.expr) -> str | None:
    """The leftmost name of an attribute chain: ``a.b.c`` -> ``"a"``."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _constructs_a_vector_client(path: pathlib.Path) -> set[str]:
    """Which vector-store clients this file builds, by AST rather than by grep.

    Matches the constructor by its ORIGINAL name wherever it appears as a call —
    as an attribute (``chromadb.HttpClient``, ``qc.QdrantClient``), bare after a
    ``from chromadb import HttpClient``, or bare under an alias
    (``from chromadb import HttpClient as HC``; R-33b).

    A distinctive constructor name matches on its own. A GENERIC one —
    ``Client``, ``EphemeralClient``, ``CloudClient`` — matches only when it can
    be traced to ``chromadb`` or ``qdrant_client``, because ``groq.Client()`` and
    ``openai.Client()`` are not vector stores and a census that flagged them
    would be turned off within a week.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules, names = _import_bindings(tree)

    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            constructor = func.attr
            root = _attribute_root(func.value)
            origin = modules.get(root or "", root or "")
        elif isinstance(func, ast.Name):
            origin, constructor = names.get(func.id, ("", func.id))
        else:
            continue
        if constructor not in _CLIENT_CONSTRUCTORS:
            continue
        if constructor in _UNAMBIGUOUS_CONSTRUCTORS or origin in _CLIENT_MODULES:
            found.add(constructor)
    return found


def _reads_vector_backend(path: pathlib.Path) -> bool:
    """Does this file decide the backend for itself?

    Two spellings, because both were reachable: an attribute read
    (`cfg.vector_backend`, or any object's) and the raw environment variable
    (`os.getenv("VECTOR_BACKEND")`, `os.environ["VECTOR_BACKEND"]`), which bypasses
    `cfg` entirely — W3.4/F2.
    """
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Attribute) and node.attr == "vector_backend":
            return True
        if isinstance(node, ast.Constant) and node.value == "VECTOR_BACKEND":
            return True
    return False


def _instantiates_a_writer(path: pathlib.Path) -> set[str]:
    """Which vector WRITER classes this file constructs (W3.4/F1).

    `write_chunks` and `get_vector_writer` both refuse a backend that disagrees
    with the configured one. Building a writer directly and calling `.upsert()`
    on it would go round both checks, so the set of files allowed to name a
    writer class is pinned to the module that declares them.
    """
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name in {"ChromaVectorWriter", "QdrantVectorWriter"}:
            found.add(name)
    return found


def _imported_names(path: pathlib.Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


class TestNoSecondWritePath:
    def test_no_ingestion_module_constructs_a_vector_client(self) -> None:
        """The literal shape of B4: three modules, three hardcoded Chroma clients."""
        offenders = {
            module: sorted(_constructs_a_vector_client(REPO / module))
            for module in INGESTION_MODULES
            if _constructs_a_vector_client(REPO / module)
        }
        assert not offenders, (
            f"an ingestion module builds its own vector client again: {offenders}. "
            "Ingestion writes the configured backend through "
            "mao.rag.vector_store.write_chunks, which is the single place the "
            "backend, the collection and the payload keys are decided (B4)."
        )

    def test_every_ingestion_module_writes_through_the_declared_path(self) -> None:
        for module in INGESTION_MODULES:
            names = _imported_names(REPO / module)
            assert "mao.rag.vector_store.write_chunks" in names, (
                f"{module} does not import write_chunks; it cannot be writing through "
                "the declared path"
            )

    def test_the_set_of_modules_reading_vector_backend_is_pinned(self) -> None:
        """Two readings that disagree is B4's exact mechanism.

        Before W3.4 the dense leg, the graph leg and the health probe each read
        ``cfg.vector_backend`` for themselves and ingestion read nothing — four
        opinions about one setting. They now share
        :func:`mao.rag.vector_store.resolve_backend`. ``mem0_handler`` is the one
        deliberate exception and is named, with its reason, rather than left to
        be found later.
        """
        observed = {_relative(path) for path in _python_files() if _reads_vector_backend(path)}
        assert observed == set(VECTOR_BACKEND_READERS), (
            f"new readers of cfg.vector_backend: {sorted(observed - set(VECTOR_BACKEND_READERS))}; "
            f"readers that went away: {sorted(set(VECTOR_BACKEND_READERS) - observed)}. "
            "Everything on the evidence-corpus path must dispatch through "
            "mao.rag.vector_store.resolve_backend()."
        )

    def test_the_set_of_vector_client_construction_sites_is_pinned(self) -> None:
        """A census with a reason per entry.

        Loosening this to "ingestion modules only" would let a fourth ingester
        appear under a new name with its own client — which is precisely how the
        three that existed came to be three.
        """
        observed = {
            _relative(path) for path in _python_files() if _constructs_a_vector_client(path)
        }
        assert observed == set(VECTOR_CLIENT_SITES), (
            f"new construction sites: {sorted(observed - set(VECTOR_CLIENT_SITES))}; "
            f"sites that no longer construct one: {sorted(set(VECTOR_CLIENT_SITES) - observed)}. "
            "Each entry in VECTOR_CLIENT_SITES carries a reason; add one only with a reason."
        )


class TestTheCensusSeesTheOrdinaryIdioms:
    """R-33b — three shapes were GREEN, and none of them is adversarial.

    R-33(a) accepted that an AST census cannot be completed against an author
    deliberately evading it. These are the other half: things a contributor
    writes by accident. `chromadb.Client()` in particular is the ORDINARY
    in-process constructor someone adding a local-dev ingester reaches for, and
    it opens a store with no host, no port and no relation to the configured
    backend at all.

    Each case is a real source file parsed by the real census function, not a
    mocked answer.
    """

    @staticmethod
    def _scan(tmp_path: pathlib.Path, source: str) -> set[str]:
        probe = tmp_path / "probe.py"
        probe.write_text(source, encoding="utf-8")
        return _constructs_a_vector_client(probe)

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("import chromadb\nchromadb.Client()\n", {"Client"}),
            ("import chromadb\nchromadb.EphemeralClient()\n", {"EphemeralClient"}),
            ("import chromadb\nchromadb.CloudClient()\n", {"CloudClient"}),
            ("from chromadb import Client\nClient()\n", {"Client"}),
            ("import chromadb as cdb\ncdb.Client()\n", {"Client"}),
        ],
    )
    def test_the_in_process_chroma_constructors_are_seen(
        self, tmp_path: pathlib.Path, source: str, expected: set[str]
    ) -> None:
        assert self._scan(tmp_path, source) == expected

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("from chromadb import HttpClient as HC\nHC()\n", {"HttpClient"}),
            ("from qdrant_client import QdrantClient as QC\nQC()\n", {"QdrantClient"}),
            ("from chromadb import Client as _C\n_C()\n", {"Client"}),
        ],
    )
    def test_an_aliased_import_is_seen_under_its_original_name(
        self, tmp_path: pathlib.Path, source: str, expected: set[str]
    ) -> None:
        """The census used to match the CALL-SITE name, and the call site says `HC`.

        Reported under the ORIGINAL name so the census entry a contributor must
        justify is the constructor, not whatever local letter they chose.
        """
        assert self._scan(tmp_path, source) == expected

    @pytest.mark.parametrize(
        "source",
        [
            "import groq\ngroq.Client()\n",
            "from openai import Client\nClient()\n",
            "class Client:\n    pass\nClient()\n",
        ],
    )
    def test_a_client_that_is_not_a_vector_store_is_not_flagged(
        self, tmp_path: pathlib.Path, source: str
    ) -> None:
        """`Client` is too common a word to match on its own.

        A census that flagged `groq.Client()` would be switched off inside a
        week, and a census that is off catches nothing. Generic names match only
        when they can be traced to chromadb or qdrant_client.
        """
        assert self._scan(tmp_path, source) == set()


class TestTheScanPathIsAuthorisedToo:
    """R-33b — `corpus_size("chromadb")` under qdrant was unguarded.

    The writers refuse a backend that disagrees with the configured one; the two
    corpus SCAN functions honoured a named backend with no check at all, on the
    benchmark path. No caller passes one today, which is why it was a latent
    trap rather than a live defect — and why closing it costs nothing.
    """

    def test_corpus_size_refuses_a_backend_the_config_does_not_name(
        self, qdrant_configured: FakeCfg
    ) -> None:
        with pytest.raises(VectorStoreError, match="corpus_size targets"):
            vector_store.corpus_size(CHROMADB)

    def test_sample_corpus_refuses_a_backend_the_config_does_not_name(
        self, qdrant_configured: FakeCfg
    ) -> None:
        with pytest.raises(VectorStoreError, match="sample_corpus targets"):
            vector_store.sample_corpus(10, backend=CHROMADB)

    def test_a_declared_override_is_still_allowed(self, qdrant_configured, monkeypatch) -> None:
        """R-32: the seam stays usable; only the silence is removed."""
        chroma = FakeChromaClient()
        chroma.get_or_create_collection("w34_chroma")
        monkeypatch.setattr(vector_store, "build_chroma_client", lambda: chroma)
        assert (
            vector_store.corpus_size(
                CHROMADB, override=vector_store.BackendOverride("reading the old store")
            )
            == 0
        )


class TestAWriterCannotSilentlyTargetAnotherBackend:
    """W3.4/F1 — the code-path divergence the review constructed.

    The review could not construct a *configuration* divergence: one cfg, one
    `resolve_backend()`, one `collection_name()`, shared by read, write, drop,
    scan, both graph legs and the health probe. It constructed a *code-path* one
    instead, and it stayed green, because it needed neither a client construction
    nor a cfg reading and so passed all three censuses and both round trips.

    The seam is kept — the doubles are why the tests above can round-trip a write
    into a read through one object — and the silence is removed.
    """

    def test_the_reviewers_construction_is_now_refused(
        self, monkeypatch, qdrant_configured: FakeCfg
    ) -> None:
        """Verbatim: `write_chunks(chunks, writer=ChromaVectorWriter())` under qdrant."""
        monkeypatch.setattr(vector_store, "build_chroma_client", FakeChromaClient)
        with pytest.raises(VectorStoreError, match="B4"):
            vector_store.write_chunks([_chunk()], writer=ChromaVectorWriter(), embed=_embed)

    def test_the_refusal_names_both_backends(
        self, monkeypatch, qdrant_configured: FakeCfg
    ) -> None:
        collection = FakeChromaCollection()
        with pytest.raises(VectorStoreError) as excinfo:
            vector_store.write_chunks(
                [_chunk()], writer=ChromaVectorWriter(collection), embed=_embed
            )
        message = str(excinfo.value)
        assert "chromadb" in message and "qdrant" in message
        assert collection.count() == 0, "the refused write still reached the store"

    def test_the_mirror_image_is_refused_too(
        self, monkeypatch, chromadb_configured: FakeCfg
    ) -> None:
        """Not a special case for Chroma: any disagreement is refused."""
        with pytest.raises(VectorStoreError, match="B4"):
            vector_store.write_chunks(
                [_chunk()], writer=QdrantVectorWriter(FakeQdrantClient()), embed=_embed
            )

    def test_get_vector_writer_refuses_a_non_configured_backend(
        self, qdrant_configured: FakeCfg
    ) -> None:
        """The other way in. `drop_collection(backend=...)` rides on this."""
        with pytest.raises(VectorStoreError, match="B4"):
            vector_store.get_vector_writer(CHROMADB)
        with pytest.raises(VectorStoreError, match="B4"):
            vector_store.drop_collection(CHROMADB)

    def test_a_matching_writer_is_still_accepted(
        self, chromadb_configured: FakeCfg
    ) -> None:
        """The seam must keep working, or the doubles go and the tests get worse."""
        collection = FakeChromaCollection()
        written = vector_store.write_chunks(
            [_chunk()], writer=ChromaVectorWriter(collection), embed=_embed
        )
        assert written == 1

    def test_a_declared_override_is_allowed_and_logged(
        self, qdrant_configured: FakeCfg, caplog
    ) -> None:
        """An override is reachable only on purpose, and never quietly."""
        collection = FakeChromaCollection()
        with caplog.at_level("WARNING"):
            written = vector_store.write_chunks(
                [_chunk()],
                writer=ChromaVectorWriter(collection),
                embed=_embed,
                override=vector_store.BackendOverride("migrating pre-existing Chroma data"),
            )
        assert written == 1
        assert "BACKEND OVERRIDE" in caplog.text
        assert "migrating pre-existing Chroma data" in caplog.text

    def test_an_override_without_a_reason_cannot_be_constructed(self) -> None:
        """`override=True` is not spellable, and neither is a blank excuse."""
        with pytest.raises(VectorStoreError, match="reason"):
            vector_store.BackendOverride("")
        with pytest.raises(VectorStoreError, match="reason"):
            vector_store.BackendOverride("   ")


class TestTheSingleStoreOwnsDroppingAndScanning:
    """W3.4/C1 and C2 — the two operations that were still backend-blind.

    Dropping a collection and scanning a corpus are not queries, so they had no
    home on the read path and grew their own Chroma clients: `reingest_all`
    dropped Chroma while the ingesters wrote Qdrant, and `retrieval_metrics`
    sampled Chroma while retrieval read Qdrant. Both now dispatch here.
    """

    @pytest.mark.parametrize("backend", [CHROMADB, QDRANT])
    def test_drop_collection_drops_the_configured_backend(
        self, monkeypatch, backend: str
    ) -> None:
        monkeypatch.setattr(
            vector_store,
            "cfg",
            FakeCfg(
                vector_backend=backend,
                chroma_collection="w34_chroma",
                qdrant_collection="w34_qdrant",
            ),
        )
        chroma = FakeChromaClient()
        chroma.get_or_create_collection("w34_chroma")
        qdrant = FakeQdrantClient()
        qdrant.create_collection("w34_qdrant", type("V", (), {"size": 3})())
        monkeypatch.setattr(vector_store, "build_chroma_client", lambda: chroma)
        monkeypatch.setattr(vector_store, "build_qdrant_client", lambda: qdrant)

        assert vector_store.drop_collection() is True
        if backend == CHROMADB:
            assert chroma.collections == {}, "the chroma collection survived the drop"
            assert "w34_qdrant" in qdrant.dims, "a chromadb-configured drop reached Qdrant"
        else:
            assert "w34_qdrant" not in qdrant.dims, "the qdrant collection survived the drop"
            assert "w34_chroma" in chroma.collections, "a qdrant-configured drop reached Chroma"

    def test_dropping_what_is_not_there_is_false_not_an_error(self, monkeypatch) -> None:
        """A first run has no collection yet; that is not a failure."""
        monkeypatch.setattr(vector_store, "cfg", FakeCfg(vector_backend=CHROMADB))
        monkeypatch.setattr(vector_store, "build_chroma_client", FakeChromaClient)
        assert vector_store.drop_collection() is False

    @pytest.mark.parametrize("backend", [CHROMADB, QDRANT])
    def test_a_drop_that_failed_raises_rather_than_reporting_nothing_to_drop(
        self, monkeypatch, backend: str
    ) -> None:
        """W3.4/F3. `False` means "absent"; it must never also mean "it broke".

        The caller's next act is to re-ingest. A failed drop reported as an empty
        collection is the C1 defect coming back through the error path — a
        reassuring log line while new vectors layer over stale ones.
        """
        monkeypatch.setattr(
            vector_store,
            "cfg",
            FakeCfg(
                vector_backend=backend,
                chroma_collection="w34_chroma",
                qdrant_collection="w34_qdrant",
            ),
        )
        chroma = FakeChromaClient()
        chroma.get_or_create_collection("w34_chroma")
        qdrant = FakeQdrantClient()
        qdrant.create_collection("w34_qdrant", type("V", (), {"size": 3})())

        def _boom(*args: object, **kwargs: object):
            raise RuntimeError("connection reset by peer")

        monkeypatch.setattr(chroma, "delete_collection", _boom)
        monkeypatch.setattr(qdrant, "delete_collection", _boom)
        monkeypatch.setattr(vector_store, "build_chroma_client", lambda: chroma)
        monkeypatch.setattr(vector_store, "build_qdrant_client", lambda: qdrant)

        with pytest.raises(VectorStoreError, match="failed to drop"):
            vector_store.drop_collection()

    def test_an_unreachable_store_raises_rather_than_reporting_nothing_to_drop(
        self, monkeypatch, chromadb_configured: FakeCfg
    ) -> None:
        chroma = FakeChromaClient()

        def _boom(*args: object, **kwargs: object):
            raise RuntimeError("no route to host")

        monkeypatch.setattr(chroma, "list_collections", _boom)
        monkeypatch.setattr(vector_store, "build_chroma_client", lambda: chroma)
        with pytest.raises(VectorStoreError, match="could not reach"):
            vector_store.drop_collection()

    @pytest.mark.parametrize("backend", [CHROMADB, QDRANT])
    def test_a_scan_of_an_absent_collection_errors_instead_of_creating_one(
        self, monkeypatch, backend: str
    ) -> None:
        """W3.4/F6. `get_or_create_collection` on the benchmark path means an
        absent collection is silently created and the benchmark then reports an
        empty corpus as a result — B3's failure mode in a different hat."""
        monkeypatch.setattr(
            vector_store,
            "cfg",
            FakeCfg(
                vector_backend=backend,
                chroma_collection="w34_chroma",
                qdrant_collection="w34_qdrant",
            ),
        )
        chroma = FakeChromaClient()
        qdrant = FakeQdrantClient()
        monkeypatch.setattr(vector_store, "build_chroma_client", lambda: chroma)
        monkeypatch.setattr(vector_store, "build_qdrant_client", lambda: qdrant)

        with pytest.raises(VectorStoreError, match="does not exist"):
            vector_store.corpus_size()
        with pytest.raises(VectorStoreError, match="does not exist"):
            vector_store.sample_corpus(10)
        assert chroma.collections == {}, "the scan created a Chroma collection"
        assert qdrant.dims == {}, "the scan created a Qdrant collection"

    @pytest.mark.parametrize("backend", [CHROMADB, QDRANT])
    def test_a_scan_returns_the_declared_keys_on_both_backends(
        self, monkeypatch, backend: str
    ) -> None:
        """The benchmark samples the corpus; it must get the same keys a query does."""
        monkeypatch.setattr(
            vector_store,
            "cfg",
            FakeCfg(
                vector_backend=backend,
                chroma_collection="w34_chroma",
                qdrant_collection="w34_qdrant",
            ),
        )
        chroma = FakeChromaClient()
        qdrant = FakeQdrantClient()
        monkeypatch.setattr(vector_store, "build_chroma_client", lambda: chroma)
        monkeypatch.setattr(vector_store, "build_qdrant_client", lambda: qdrant)
        writer = (
            QdrantVectorWriter(qdrant)
            if backend == QDRANT
            else ChromaVectorWriter(chroma.get_or_create_collection("w34_chroma"))
        )
        vector_store.write_chunks([_chunk()], writer=writer, embed=_embed)

        assert vector_store.corpus_size() == 1
        (sampled,) = vector_store.sample_corpus(10)
        assert sampled[PAYLOAD_CHUNK_ID] == "chunk-a"
        assert sampled[PAYLOAD_DOC_ID] == "PMC123"
        assert sampled[PAYLOAD_SOURCE] == "PMC123"
        assert sampled[PAYLOAD_TEXT].startswith("amyloid beta")
        assert sampled["metadata"]["domain"] == ALZHEIMERS

    def test_a_scan_does_not_fetch_vectors(self, monkeypatch) -> None:
        """768 floats per chunk over a 750-chunk oversample is the difference
        between a scan and an OOM; the old code pulled the whole corpus."""
        monkeypatch.setattr(
            vector_store, "cfg", FakeCfg(vector_backend=QDRANT, qdrant_collection="w34_qdrant")
        )
        qdrant = FakeQdrantClient()
        monkeypatch.setattr(vector_store, "build_qdrant_client", lambda: qdrant)
        vector_store.write_chunks([_chunk()], writer=QdrantVectorWriter(qdrant), embed=_embed)

        calls: list[bool] = []
        original = qdrant.scroll

        def _record(*args, **kwargs):
            calls.append(kwargs.get("with_vectors", True))
            return original(*args, **kwargs)

        monkeypatch.setattr(qdrant, "scroll", _record)
        vector_store.sample_corpus(10)
        assert calls == [False]

    def test_a_scan_of_nothing_never_reaches_the_store(
        self, monkeypatch, chromadb_configured: FakeCfg
    ) -> None:
        """The caller's arithmetic is `min(total, ...)`, which can reach zero.

        A non-positive limit is meaningless to both backends and undefined at
        the wire, so it is answered here rather than sent.
        """

        def _refuse(*args: object, **kwargs: object):
            pytest.fail("a non-positive limit reached the vector store")

        monkeypatch.setattr(vector_store, "build_chroma_client", _refuse)
        monkeypatch.setattr(vector_store, "build_qdrant_client", _refuse)
        assert vector_store.sample_corpus(0) == []
        assert vector_store.sample_corpus(-1) == []


class TestReingestDropsWhatIngestionWrites:
    """W3.4/C1. `reingest_all` is the documented procedure for an embedding-model
    change, which is exactly Wave 5 B1. Dropping the wrong store there layers two
    embedding generations into one index with nothing detecting it."""

    def test_it_drops_through_the_single_store(self, monkeypatch) -> None:
        from mao.data import reingest_all as reingest

        monkeypatch.setattr(
            vector_store, "cfg", FakeCfg(vector_backend=QDRANT, qdrant_collection="w34_qdrant")
        )
        qdrant = FakeQdrantClient()
        qdrant.create_collection("w34_qdrant", type("V", (), {"size": 3})())
        chroma = FakeChromaClient()
        chroma.get_or_create_collection("w34_chroma")
        monkeypatch.setattr(vector_store, "build_qdrant_client", lambda: qdrant)
        monkeypatch.setattr(vector_store, "build_chroma_client", lambda: chroma)

        reingest.drop_collection()

        assert "w34_qdrant" not in qdrant.dims, (
            "reingest_all dropped something other than the collection ingestion writes"
        )
        assert chroma.collections, "reingest_all dropped Chroma while ingestion writes Qdrant"

    def test_it_constructs_no_vector_client_of_its_own(self) -> None:
        assert not _constructs_a_vector_client(REPO / "mao/data/reingest_all.py")

    def test_nothing_an_operator_reads_still_names_the_wrong_database(self) -> None:
        """W3.4/F4. `--help` and the docstrings still said ChromaDB.

        This is a destructive command. Help text that names a database the command
        will not touch is worse than no help text, because the operator confirms on
        it. Only the one paragraph that explains the historical defect may say it.
        """
        source = (REPO / "mao/data/reingest_all.py").read_text(encoding="utf-8")
        offenders = [
            line.strip()
            for line in source.splitlines()
            if "Chroma" in line and "W3.4/C1" not in line and "**ChromaDB**" not in line
        ]
        assert not offenders, (
            f"operator-facing text still names ChromaDB: {offenders}. The collection "
            "dropped is whichever one VECTOR_BACKEND names."
        )


class TestTheMirrorIsNotOnTheSteadyStatePath:
    """R-5: `mirror_to_qdrant` is retained as an explicit migration and is not
    automated. Wiring it into ingestion would restore the two-database
    invariant B4 is about."""

    def test_only_the_store_itself_instantiates_a_writer(self) -> None:
        """W3.4/F1: the two enforcement points must be the only way in.

        `write_chunks` and `get_vector_writer` both refuse a writer whose backend
        disagrees with `resolve_backend()`. `ChromaVectorWriter().upsert(...)`
        called directly would go round both, so the set of files allowed to name a
        writer class is pinned to the one that declares them.
        """
        offenders = {
            _relative(path): sorted(_instantiates_a_writer(path))
            for path in _python_files()
            if _instantiates_a_writer(path)
        }
        assert offenders == {
            "mao/rag/vector_store.py": ["ChromaVectorWriter", "QdrantVectorWriter"]
        }, (
            f"a module builds a vector writer outside the store: {offenders}. Go through "
            "write_chunks() or get_vector_writer(), which refuse a backend that "
            "disagrees with VECTOR_BACKEND."
        )

    def test_nothing_in_mao_imports_the_mirror(self) -> None:
        importers = sorted(
            str(path.relative_to(REPO)).replace("\\", "/")
            for path in MAO.rglob("*.py")
            if path.name != "mirror_to_qdrant.py"
            and any(
                name == "mao.data.mirror_to_qdrant"
                or name.startswith("mao.data.mirror_to_qdrant.")
                for name in _imported_names(path)
            )
        )
        assert not importers, (
            f"{importers} imports mao.data.mirror_to_qdrant. R-5: the mirror is an "
            "explicitly-invoked one-way migration for pre-existing Chroma data, not a "
            "synchronisation step. Automating it keeps two databases and adds a step "
            "to keep them equal; the steady-state path writes the configured backend."
        )

    def test_the_module_says_plainly_what_it_is(self) -> None:
        import mao.data.mirror_to_qdrant as mirror_module

        doc = (mirror_module.__doc__ or "").lower()
        assert "one-way migration" in doc
        assert "not** a synchronisation" in doc or "not a synchronisation" in doc
        assert "steady-state" in doc
