"""
mao/rag/retrieval/dense.py
--------------------------
The dense (vector-store) retrieval leg.

Owns the ChromaDB and Qdrant client singletons for the whole retrieval package.
`graph.py` imports them from here rather than opening its own — two client
singletons for one server would be a new defect.

Moved verbatim out of `mao/rag/retriever.py` (W3.5). Behaviour-preserving.

W3.4 (B4): backend selection, collection naming and the payload key contract are
no longer decided here. They come from `mao.rag.vector_store`, which is also the
single path ingestion writes through — so the read side and the write side
cannot resolve different databases, different collections or different keys from
one config. Anything this module needs to name about the target belongs there.
"""

from __future__ import annotations

import logging
from typing import Any

from mao.core.config import cfg
from mao.rag.contracts import COSINE
from mao.rag.embedder import embed_query
from mao.rag.retrieval.scales import (
    CHROMA_RETRIEVER_ID,
    QDRANT_RETRIEVER_ID,
    RETRIEVER_ID_KEY,
    SCORE_SCALE_KEY,
)
from mao.rag.vector_store import (
    CHROMADB,
    PAYLOAD_CHUNK_ID,
    PAYLOAD_DOC_ID,
    PAYLOAD_SOURCE,
    PAYLOAD_TEXT,
    QDRANT,
    collection_name,
    describe_target,
    resolve_backend,
)

_chroma_client = None   # lazy-initialised only when vector_backend == "chromadb"
_chroma_collection = None
_qdrant_client: Any | None = None

logger = logging.getLogger(__name__)


def _get_collection():
    global _chroma_client, _chroma_collection
    if _chroma_collection is None:
        import chromadb  # deferred — only needed when vector_backend == "chromadb"
        target = describe_target(CHROMADB)
        _chroma_client = chromadb.HttpClient(host=cfg.chroma_host, port=cfg.chroma_port)
        _chroma_collection = _chroma_client.get_or_create_collection(target.collection)
        logger.info("Reading vector target %s (%d docs)", target, _chroma_collection.count())
    return _chroma_collection


def _get_qdrant_client():
    """Return lazy Qdrant client singleton. Raises if credentials missing.

    Also ensures payload indexes exist for 'entities' (TEXT) and 'domain' (KEYWORD)
    so that entity-filter scrolls and domain-filter queries use an index rather than
    scanning all points. create_payload_index is idempotent — safe to call every startup.
    """
    global _qdrant_client
    if _qdrant_client is None:
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ImportError("qdrant-client not installed. Run: pip install qdrant-client") from exc
        if not cfg.qdrant_url or not cfg.qdrant_api_key:
            raise ValueError(
                "VECTOR_BACKEND=qdrant requires QDRANT_CLUSTER_ENDPOINT and QDRANT_API_KEY in .env"
            )
        target = describe_target(QDRANT)
        _qdrant_client = QdrantClient(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key, prefer_grpc=False)
        count = _qdrant_client.count(target.collection).count
        logger.info("Reading vector target %s (%d points)", target, count)

        # Ensure payload indexes for fast filtered search (idempotent) - on the
        # legacy/ingestion target only. An identity-addressed replay (`__dx_` /
        # `__hx_`) is written by `mao.rag.vector_topology` alone and verified
        # against its artifact; a read-side client must not add schema to it.
        # (G7-1: the W7 incumbent re-measurement read a replay through this
        # client and left these two indexes on it.)
        # Resolved on the cluster, not judged by the configured name: an alias (the served
        # `mao_retrieval` among them) resolves INTO a served replay, and indexing through it
        # adds schema to that replay (Phase-3 entry E4 / GD-R7 = E-W10-1). A failed alias
        # listing skips indexing - read-only is the fail-closed direction here.
        from mao.rag.vector_store import ProtectedTargetError, protected_target_reason

        indexed_name = collection_name(QDRANT)
        try:
            skip = protected_target_reason(_qdrant_client, indexed_name) is not None
        except ProtectedTargetError:
            skip = True
        if skip:
            logger.info("Not indexing %s: a served or identity-addressed target is read-only here", indexed_name)
            return _qdrant_client
        try:
            from qdrant_client.models import PayloadSchemaType, TextIndexParams, TokenizerType
            # Full-text index on comma-separated entity names
            _qdrant_client.create_payload_index(
                collection_name=collection_name(QDRANT),
                field_name="entities",
                field_schema=TextIndexParams(
                    type="text",
                    tokenizer=TokenizerType.WORD,
                    min_token_len=2,
                    max_token_len=40,
                    lowercase=True,
                ),
            )
            # Keyword index on domain for exact-match domain filtering
            _qdrant_client.create_payload_index(
                collection_name=collection_name(QDRANT),
                field_name="domain",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            logger.info("Qdrant payload indexes ready: entities (text), domain (keyword)")
        except Exception as _idx_exc:
            # Index creation may fail on read-only plans or older qdrant-client versions.
            # Non-fatal — entity search degrades to full-scan.
            logger.debug("Qdrant payload index creation skipped: %s", _idx_exc)
    return _qdrant_client


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _vector_search(query: str, n: int) -> list[dict[str, Any]]:
    """Embed query and fetch top-n chunks. Dispatches on the resolved backend."""
    # A-4. Authorised at the DISPATCH rather than inside either backend: both
    # `_vector_search_chroma` and `_vector_search_qdrant` wrap their bodies in
    # `except Exception: return []`, so an EgressRefused raised in there would
    # be swallowed into an empty result - fail-closed, but silently, which is
    # the one thing a de-identification failure reaching a sink must not be.
    #
    # Authorised unconditionally rather than only for a configured remote host.
    # A local store is not an external sink, but this call site cannot tell the
    # difference, and a deployment that turns on `chroma_host` must not quietly
    # acquire an unguarded egress. The identifier assertion costs nothing local.
    from mao.trust.egress.sinks import authorise_vector_query

    authorise_vector_query([query])

    # B4: `resolve_backend()` is the SAME call the write path makes. The two can
    # no longer be pointed at different databases by one config, and an
    # unrecognised VECTOR_BACKEND raises here instead of quietly reading the
    # local fallback while ingestion wrote somewhere else.
    if resolve_backend() == QDRANT:
        return _vector_search_qdrant(query, n)
    return _vector_search_chroma(query, n)


def _vector_search_chroma(query: str, n: int) -> list[dict[str, Any]]:
    try:
        col = _get_collection()
        query_embedding = embed_query(query)
        results = col.query(query_embeddings=[query_embedding], n_results=min(n, col.count()))
        chunks = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        for doc, meta, cid, dist in zip(docs, metas, ids, distances, strict=False):
            meta = meta or {}
            # The keys are `mao.rag.vector_store`'s, which is what the write path
            # wrote. `chunk_id` still falls back to the store's own id for data
            # written before that contract existed (B4 tolerance, preserved).
            source = meta.get(PAYLOAD_SOURCE, "")
            chunk = {
                PAYLOAD_TEXT: doc,
                PAYLOAD_SOURCE: source,
                "score": 1.0 - dist,
                "retrieval_method": "vector",
                **meta,
            }
            # Both ids are resolved AFTER the splat. A stored key that is present
            # but EMPTY must not beat the fallback (W3.4/F5): an empty chunk_id is
            # a join key that joins to nothing, and the splat would otherwise let
            # it win over the store's own id.
            chunk[PAYLOAD_CHUNK_ID] = meta.get(PAYLOAD_CHUNK_ID) or cid
            chunk[PAYLOAD_DOC_ID] = meta.get(PAYLOAD_DOC_ID) or source
            # R-15: the scale this leg's score is on, set after the splat so stored
            # metadata cannot claim one. Read by the no-reranker fallback.
            chunk[SCORE_SCALE_KEY] = COSINE
            chunk[RETRIEVER_ID_KEY] = CHROMA_RETRIEVER_ID
            chunks.append(chunk)
        return chunks
    except Exception as exc:
        logger.error("ChromaDB vector search failed: %s", exc)
        return []


def _vector_search_qdrant(query: str, n: int) -> list[dict[str, Any]]:
    try:
        client = _get_qdrant_client()
        query_embedding = embed_query(query)
        # qdrant-client >= 1.9: use query_points; < 1.9: use search
        try:
            response = client.query_points(
                collection_name=collection_name(QDRANT),
                query=query_embedding,
                limit=n,
                with_payload=True,
            )
            results = response.points
        except AttributeError:
            results = client.search(  # type: ignore[attr-defined]
                collection_name=collection_name(QDRANT),
                query_vector=query_embedding,
                limit=n,
                with_payload=True,
            )
        chunks = []
        for hit in results:
            payload = hit.payload or {}
            # Same key contract as the Chroma leg above and as the write path;
            # Qdrant carries the text in the payload because it has no separate
            # document field.
            source = payload.get(PAYLOAD_SOURCE, "")
            chunk = {
                PAYLOAD_TEXT: payload.get(PAYLOAD_TEXT, ""),
                PAYLOAD_SOURCE: source,
                "score": hit.score,
                "retrieval_method": "vector",
                **{k: v for k, v in payload.items() if k not in (PAYLOAD_TEXT,)},
            }
            # Both ids resolved after the splat — see the Chroma leg (W3.4/F5).
            chunk[PAYLOAD_CHUNK_ID] = payload.get(PAYLOAD_CHUNK_ID) or str(hit.id)
            chunk[PAYLOAD_DOC_ID] = payload.get(PAYLOAD_DOC_ID) or source
            chunk[SCORE_SCALE_KEY] = COSINE  # R-15, after the splat - see the Chroma leg
            chunk[RETRIEVER_ID_KEY] = QDRANT_RETRIEVER_ID
            chunks.append(chunk)
        return chunks
    except Exception as exc:
        logger.error("Qdrant vector search failed: %s", exc)
        return []
