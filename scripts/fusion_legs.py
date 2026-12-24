"""Wave 6: the two retrieval legs, as shipped, over ONE common C2 chunk identity.

Shared by the C1 fusion benchmark and the C2 reranker benchmark, so the reranker
is measured on exactly the candidate lists fusion produced - the same code, not a
copy of it (W6 resolution R3):

``dense``   the accepted J2 dense-index artifact (NeuML/pubmedbert-base-embeddings
            @ b79526d6 x whole-document@1.0.0), searched exactly (cosine over unit
            vectors, ties by artifact row order - W5's ``run_dense_benchmark.search``);
``sparse``  the shipped BM25 (``manifests/sparse.manifest.json``: lowercase-whitespace
            @1.0.0, k1 1.5, b 0.75) over the shipped whole-document sparse corpus,
            through ``mao.rag.retrieval.sparse``'s own index/score functions (W4's
            ``run_sparse_benchmark.rank_query``, ties by corpus order).

Both legs are fed the production query expansion (``retrieval.graph._expand_query``,
R5). :func:`load_common_identity` refuses to proceed unless the dense artifact's
chunk set, the sparse corpus's chunk ids and the shipped chunk manifest agree.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mao.artifacts.index_manifest import combined_manifest_checksum, digest_of_items, shipped_index_manifest
from mao.rag.contracts import RetrievalResult
from mao.rag.dense_index import DenseIndexArtifact, load_artifact
from mao.rag.embedding_registry import INCUMBENT_SPEC_ID
from mao.rag.retrieval.sparse import INCUMBENT_BM25, BM25Parameters, build_bm25_index
from scripts.run_dense_benchmark import search as dense_search
from scripts.run_sparse_benchmark import SparseCorpus, load_whole_document_corpus, rank_query

#: The accepted J2 artifact (PROJECT_STATE "accepted J2 collection").
ACCEPTED_DENSE_DIRECTORY = "dx_e9e0f4cda01f19e66a63f025b6112674cde951c3fb58d8455656b22efcdfb518"
DEFAULT_ARTIFACT_ROOT = Path.home() / ".cache" / "mao" / "artifacts" / "mao-dense"
DEFAULT_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
DENSE_RETRIEVER_ID = "dense.pubmedbert-base"
MAX_DEPTH = 200


class CommonIdentityError(RuntimeError):
    """The two legs do not index the same C2 chunk set; fusing them would join nothing to something."""


@dataclass(frozen=True)
class CommonIdentity:
    artifact: DenseIndexArtifact
    corpus: SparseCorpus
    sparse_params: BM25Parameters
    chunk_ids_digest: str

    def as_dict(self) -> dict[str, Any]:
        sparse = shipped_index_manifest("sparse")
        return {
            "chunker_id": self.artifact.identity.chunks.chunker_id,
            "chunk_ids_digest": self.chunk_ids_digest,
            "chunks": self.artifact.n_rows,
            "dense": {
                "artifact": self.artifact.directory.name,
                "identity": self.artifact.identity.digest,
                "model": f"{self.artifact.identity.embedding.model_id}@{self.artifact.identity.embedding.revision}",
                "vectors_sha256": self.artifact.vectors_sha256,
                "search": "exact cosine over unit float32 vectors, ties by artifact row order",
            },
            "sparse": {
                "manifest_id": sparse.manifest_id,
                "tokenizer_id": self.sparse_params.tokenizer_id,
                "k1": self.sparse_params.k1,
                "b": self.sparse_params.b,
                "ties": "corpus order",
            },
            "combined_manifest_checksum": combined_manifest_checksum(),
        }


def load_common_identity(artifact_root: Path = DEFAULT_ARTIFACT_ROOT) -> CommonIdentity:
    """Both legs, after proving they index one chunk set - the shipped chunk manifest's."""
    artifact = load_artifact(artifact_root / ACCEPTED_DENSE_DIRECTORY)
    corpus = load_whole_document_corpus()  # refuses unless its chunk-id digest is the shipped manifest's
    shipped = shipped_index_manifest("chunk").output.sha256
    dense_ids = sorted(ref.chunk_id for ref in artifact.refs)
    if digest_of_items(tuple(sorted(corpus.chunk_ids))) != digest_of_items(tuple(dense_ids)):
        raise CommonIdentityError("the dense artifact and the sparse corpus index different chunk sets")
    if artifact.identity.chunks.chunk_digest != shipped:
        raise CommonIdentityError(
            f"dense chunk digest {artifact.identity.chunks.chunk_digest} is not the shipped chunk manifest's {shipped}"
        )
    pairs_dense = sorted((ref.chunk_id, ref.doc_id) for ref in artifact.refs)
    pairs_sparse = sorted(zip(corpus.chunk_ids, corpus.doc_ids, strict=True))
    if pairs_dense != pairs_sparse:
        raise CommonIdentityError("the legs agree on chunk ids but attach them to different documents")
    return CommonIdentity(artifact=artifact, corpus=corpus, sparse_params=INCUMBENT_BM25, chunk_ids_digest=shipped)


def expand_queries(queries: Sequence[str]) -> list[str]:
    """The production expansion, applied once per query (R5)."""
    from mao.rag.retrieval.graph import _expand_query

    return [_expand_query(query) for query in queries]


def expansion_record(raw: Sequence[str], expanded: Sequence[str]) -> dict[str, Any]:
    return {
        "function": "mao.rag.retrieval.graph._expand_query",
        "queries": len(raw),
        "changed": sum(1 for a, b in zip(raw, expanded, strict=True) if a != b),
        "expanded_sha256": hashlib.sha256(json.dumps(list(expanded)).encode("utf-8")).hexdigest(),
    }


def encode_queries(expanded: Sequence[str], *, hf_cache: Path = DEFAULT_HF_CACHE) -> np.ndarray:
    from mao.rag.embedding_registry import resolver_at
    from scripts.dense_encoders import load_encoder

    encoder = load_encoder(INCUMBENT_SPEC_ID, resolve=resolver_at(hf_cache))
    return encoder.encode_queries(list(expanded), batch_size=32)


def dense_lists(
    identity: CommonIdentity, query_ids: Sequence[str], vectors: np.ndarray, *, depth: int = MAX_DEPTH
) -> dict[str, tuple[RetrievalResult, ...]]:
    return {
        query_id: dense_search(identity.artifact, vectors[i], DENSE_RETRIEVER_ID, min_docs=depth, max_chunks=depth)
        for i, query_id in enumerate(query_ids)
    }


def sparse_lists(
    identity: CommonIdentity, query_ids: Sequence[str], expanded: Sequence[str], *, depth: int = MAX_DEPTH
) -> dict[str, tuple[RetrievalResult, ...]]:
    index = build_bm25_index(identity.corpus.texts, identity.sparse_params)
    return {
        query_id: rank_query(index, identity.corpus, expanded[i], identity.sparse_params, top_k=depth)
        for i, query_id in enumerate(query_ids)
    }


def text_for(identity: CommonIdentity) -> Mapping[tuple[str, str], str]:
    """(chunk_id, doc_id) -> chunk text, for a reranker that must read the candidates."""
    return {(c, d): t for c, d, t in zip(identity.corpus.chunk_ids, identity.corpus.doc_ids, identity.corpus.texts, strict=True)}


def lists_digest(lists: Mapping[str, Sequence[RetrievalResult]]) -> str:
    """sha256 over every list's (chunk_id, doc_id, rank) - what fusion and reranking consume."""
    canonical = {q: [[r.chunk_id, r.doc_id, r.rank] for r in results] for q, results in sorted(lists.items())}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


__all__ = [
    "ACCEPTED_DENSE_DIRECTORY",
    "CommonIdentity",
    "CommonIdentityError",
    "dense_lists",
    "encode_queries",
    "expand_queries",
    "expansion_record",
    "lists_digest",
    "load_common_identity",
    "sparse_lists",
    "text_for",
]
