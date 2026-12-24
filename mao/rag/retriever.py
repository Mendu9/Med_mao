"""
mao/rag/retriever.py
--------------------
Backwards-compatible facade over the `mao.rag.retrieval` package.

This module used to be a 41 KB god module holding every retrieval leg. W3.5
decomposed it so that each leg can be owned and edited independently:

    mao/rag/retrieval/dense.py      the vector-store leg + client singletons
    mao/rag/retrieval/sparse.py     the BM25 leg, its corpus and its lock
    mao/rag/retrieval/fusion.py     combining, ranking and dedupe
    mao/rag/retrieval/graph.py      the ontology + graph leg
    mao/rag/retrieval/pipeline.py   orchestration only

Nothing moved changed behaviour. This file exists only so that existing
importers keep working; `tests/rag/test_retriever_facade.py` pins its surface
so a later wave cannot silently drop a name.

WHAT THIS FACADE DOES NOT DO — read before writing a test against it
--------------------------------------------------------------------
A re-export binds a REFERENCE. Rebinding a name here does not change the name
the moved function actually reads:

  * `monkeypatch.setattr(retriever, "_BM25_JSON_PATH", ...)` rebinds a name in
    THIS module. `_load_bm25_from_disk` lives in `retrieval/sparse.py` and reads
    `sparse._BM25_JSON_PATH`, so the loader would run against the real path and
    the test would assert against a stale re-exported reference. Green, and
    worthless. Patch `mao.rag.retrieval.sparse` instead.
  * `monkeypatch.setattr(retriever, "_cache", ...)` likewise does not reach
    `retrieve()`, which reads `pipeline._cache`. Patch
    `mao.rag.retrieval.pipeline` instead.
  * Reading the source text of this file (`Path(retriever.__file__).read_text()`)
    proves nothing about the loader any more. Read `sparse.__file__`.

`patch("mao.rag.retriever.retrieve", ...)` still works exactly as it did before
the decomposition: it replaces the attribute on this module, which is what a
later `from mao.rag.retriever import retrieve` resolves. It did not, and still
does not, reach a module that bound `retrieve` at its own import time.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

from mao.core.config import cfg, CACHE_TTL
from mao.core.query_cache import QueryCache
from mao.rag.embedder import embed_query
from mao.rag.graph_builder import extract_entities, expand_via_graph, load_graph
from mao.rag.reranker import RankedChunk, rerank
from mao.rag.retrieval.dense import (
    _chroma_client,
    _chroma_collection,
    _get_collection,
    _get_qdrant_client,
    _qdrant_client,
    _vector_search,
    _vector_search_chroma,
    _vector_search_qdrant,
)
from mao.rag.retrieval.fusion import (
    _apply_domain_boost,
    _merge_deduplicate,
    _mmr_dedup,
    _reciprocal_rank_fusion,
)
from mao.rag.retrieval.graph import (
    _entity_search,
    _entity_search_chroma,
    _entity_search_qdrant,
    _expand_query,
    _expand_query_with_synonyms,
)
from mao.rag.retrieval.pipeline import _cache, retrieve
from mao.rag.retrieval.sparse import (
    _BM25_JSON_PATH,
    _BM25_PICKLE_PATH,
    _bm25_chunk_ids,
    _bm25_corpus,
    _bm25_index,
    _bm25_loaded,
    _bm25_lock,
    _bm25_metadata,
    _bm25_search,
    _build_bm25_index,
    _load_bm25_from_disk,
)

logger = logging.getLogger(__name__)

#: The exact module-level surface `mao.rag.retriever` carried before W3.5
#: decomposed it, so that no importer had to change. Everything except
#: `annotations` (a `__future__` import) is listed; the names that were
#: imported rather than defined here are re-exported too, because they were
#: importable from this module before and dropping one would be a silent
#: surface change. Pinned by `tests/rag/test_retriever_facade.py`.
__all__ = [
    "Any",
    "CACHE_TTL",
    "QueryCache",
    "RankedChunk",
    "TYPE_CHECKING",
    "_BM25_JSON_PATH",
    "_BM25_PICKLE_PATH",
    "_apply_domain_boost",
    "_bm25_chunk_ids",
    "_bm25_corpus",
    "_bm25_index",
    "_bm25_loaded",
    "_bm25_lock",
    "_bm25_metadata",
    "_bm25_search",
    "_build_bm25_index",
    "_cache",
    "_chroma_client",
    "_chroma_collection",
    "_entity_search",
    "_entity_search_chroma",
    "_entity_search_qdrant",
    "_expand_query",
    "_expand_query_with_synonyms",
    "_get_collection",
    "_get_qdrant_client",
    "_load_bm25_from_disk",
    "_merge_deduplicate",
    "_mmr_dedup",
    "_qdrant_client",
    "_reciprocal_rank_fusion",
    "_vector_search",
    "_vector_search_chroma",
    "_vector_search_qdrant",
    "cfg",
    "embed_query",
    "expand_via_graph",
    "extract_entities",
    "load_graph",
    "logger",
    "logging",
    "rerank",
    "retrieve",
    "threading",
]
