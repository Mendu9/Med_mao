"""R-15: how a retrieval leg declares what its candidates' scores mean.

Every leg stamps two keys on each candidate dict it emits: the C3 score scale
(:data:`mao.rag.contracts.SCORE_SCALES`) and the id of the leg that produced the
score. Nothing ranks on them. They exist for the one place that compares scores
across candidates without re-scoring them - the reranker's passthrough fallback -
which may sort by score only when every candidate provably shares one scale
(:func:`mao.rag.contracts.require_comparable_scores`), and otherwise keeps the
fusion order.

Kept in its own module so a leg can import it without pulling in the pipeline,
the reranker or the embedder.
"""
from __future__ import annotations

SCORE_SCALE_KEY = "score_scale"
RETRIEVER_ID_KEY = "retriever_id"

QDRANT_RETRIEVER_ID = "dense.qdrant"
CHROMA_RETRIEVER_ID = "dense.chroma"
BM25_RETRIEVER_ID = "sparse.bm25"
#: Qdrant payload-filter hits. The leg assigns every hit the constant 0.5, which
#: is a placeholder, not a similarity - so it is declared uncalibrated.
GRAPH_PAYLOAD_RETRIEVER_ID = "graph.entity_payload"
#: Chroma's entity search: a vector search on the entity names (1 - distance).
GRAPH_VECTOR_RETRIEVER_ID = "graph.entity_vector"

__all__ = [
    "BM25_RETRIEVER_ID",
    "CHROMA_RETRIEVER_ID",
    "GRAPH_PAYLOAD_RETRIEVER_ID",
    "GRAPH_VECTOR_RETRIEVER_ID",
    "QDRANT_RETRIEVER_ID",
    "RETRIEVER_ID_KEY",
    "SCORE_SCALE_KEY",
]
