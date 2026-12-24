"""The payload keys a hybrid replay writes: one definition for the build path and the query path.

A leaf: it imports only modules the query path already loads, so ``mao.rag.vector_topology`` (build)
and ``mao.rag.retrieval.replica_identity`` (query) can both use it without putting ingestion code or
the artifact resolver on the query path (R-18, ``tests/rag/test_query_path_cannot_fetch.py``).
"""
from __future__ import annotations

from mao.rag.hybrid_index import PAYLOAD_HYBRID_IDENTITY, PAYLOAD_ROW
from mao.rag.vector_store import PAYLOAD_CHUNK_ID, PAYLOAD_DOC_ID, PAYLOAD_SOURCE, PAYLOAD_TEXT

PAYLOAD_INDEX_IDENTITY = "index_identity"
PAYLOAD_CHUNKER_ID = "chunker_id"
PAYLOAD_DOC_SHA256 = "doc_sha256"
PAYLOAD_SPAN_START = "span_start"
PAYLOAD_SPAN_END = "span_end"
PAYLOAD_SECTION = "section"

#: Every key a replayed point carries. The first four are the read/write join
#: contract of :mod:`mao.rag.vector_store`, so the production dense leg can read a
#: candidate collection unchanged; the rest are its C2 identity and its artifact.
PAYLOAD_FIELDS: tuple[str, ...] = (
    PAYLOAD_CHUNK_ID,
    PAYLOAD_DOC_ID,
    PAYLOAD_SOURCE,
    PAYLOAD_TEXT,
    PAYLOAD_CHUNKER_ID,
    PAYLOAD_DOC_SHA256,
    PAYLOAD_SPAN_START,
    PAYLOAD_SPAN_END,
    PAYLOAD_SECTION,
    PAYLOAD_INDEX_IDENTITY,
)

HYBRID_PAYLOAD_FIELDS: tuple[str, ...] = (*PAYLOAD_FIELDS, PAYLOAD_ROW, PAYLOAD_HYBRID_IDENTITY)

#: Qdrant local mode reports no dense datatype. Unreported is the declared default; a store that
#: REPORTS another datatype is refused. ``vector_topology``'s rule, stated where both sides read it.
DENSE_DATATYPE_MAY_BE_UNREPORTED = True
DENSE_DATATYPE_WHEN_UNREPORTED = "float32"
