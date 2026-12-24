"""P2-12 (Wave 7): the native sparse leg of the promoted hybrid - vectors, vocabulary, identity.

The promoted fusion (``native_dbsf``, W6 C1, kept by W7 RULE-FUSION) runs inside Qdrant: a
dense prefetch and a native-sparse prefetch fused server-side. Its sparse leg is Qdrant's
sparse index with the ``IDF`` modifier over client-side BM25 term-frequency saturation - the
arm W6 measured in local mode (``scripts.run_fusion_benchmark.NativeHybrid``). This module is
that derivation, moved out of a benchmark script so the build step and the request path
compute the same thing:

* ``vocabulary``       the sorted unique tokens of the corpus under the declared tokenizer;
                       a token's index is its sparse dimension;
* ``document_vector``  per-document BM25 tf saturation ``tf*(k1+1) / (tf + k1*(1-b+b*dl/avgdl))``;
                       IDF is applied by Qdrant (modifier ``IDF``), not here;
* ``query_vector``     raw counts of in-vocabulary query tokens (out-of-vocabulary tokens
                       carry no dimension and are dropped, as in the measured arm).

:class:`HybridIdentity` digests everything that decides what a stored sparse vector means
(the dense artifact it is paired with, tokenizer, k1, b, vocabulary and avgdl), so a hybrid
collection built from another corpus, tokenizer or parameter set cannot pass for this one.

Pure: stdlib only, no torch, no network, no Qdrant client (R-18); the request path imports it.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from statistics import fmean
from types import MappingProxyType
from typing import Any

from mao.rag.retrieval.tokenize import get_tokenizer

SCHEMA = "mao.rag.hybrid_index/1.0.0"
IDF_MODIFIER = "idf"
TF_FORMULA = "bm25-saturation tf*(k1+1)/(tf+k1*(1-b+b*dl/avgdl)); idf applied by the server (Modifier.IDF)"
SHORT_LENGTH = 12

#: The served hybrid collection's named vectors and hybrid payload keys. Declared here (pure)
#: so the request-path leg and the build-time replay (mao.rag.vector_topology) share one spelling
#: without the request path importing the build-time module.
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"
PAYLOAD_ROW = "row"
PAYLOAD_HYBRID_IDENTITY = "hybrid_identity"


class HybridIndexError(ValueError):
    """A sparse vector or identity that is not the declared derivation."""


@dataclass(frozen=True)
class SparseVector:
    indices: tuple[int, ...]
    values: tuple[float, ...]


def vocabulary(texts: Sequence[str], tokenizer_id: str) -> Mapping[str, int]:
    """token -> dimension: the sorted unique tokens of *texts*."""
    tokenize = get_tokenizer(tokenizer_id)
    tokens = sorted({token for text in texts for token in tokenize(text)})
    return MappingProxyType({token: index for index, token in enumerate(tokens)})


def vocabulary_sha256(vocab: Mapping[str, int]) -> str:
    ordered = sorted(vocab, key=vocab.__getitem__)
    return hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()


def average_length(texts: Sequence[str], tokenizer_id: str) -> float:
    tokenize = get_tokenizer(tokenizer_id)
    if not texts:
        raise HybridIndexError("no texts: an average document length over nothing is undefined")
    return fmean(len(tokenize(text)) for text in texts)


def document_vector(tokens: Sequence[str], vocab: Mapping[str, int], *, avgdl: float, k1: float,
                    b: float) -> SparseVector:
    counts = Counter(tokens)
    unknown = [t for t in counts if t not in vocab]
    if unknown:
        raise HybridIndexError(f"{len(unknown)} document token(s) are not in the vocabulary it was built from")
    norm = k1 * (1 - b + b * len(tokens) / avgdl)
    terms = sorted(counts, key=vocab.__getitem__)
    return SparseVector(indices=tuple(vocab[t] for t in terms),
                        values=tuple(counts[t] * (k1 + 1) / (counts[t] + norm) for t in terms))


def query_vector(query: str, vocab: Mapping[str, int], tokenizer_id: str) -> SparseVector:
    """Counts of the in-vocabulary query tokens, indices ascending. May be empty."""
    counts = Counter(t for t in get_tokenizer(tokenizer_id)(query) if t in vocab)
    indices = sorted(vocab[t] for t in counts)
    by_index = {vocab[t]: float(n) for t, n in counts.items()}
    return SparseVector(indices=tuple(indices), values=tuple(by_index[i] for i in indices))


@dataclass(frozen=True)
class HybridIdentity:
    """What the stored sparse vectors mean, and which dense artifact they are paired with."""

    dense_identity: str
    tokenizer_id: str
    k1: float
    b: float
    vocabulary_sha256: str
    vocabulary_size: int
    avgdl: float
    modifier: str = IDF_MODIFIER
    tf_formula: str = TF_FORMULA
    schema: str = SCHEMA

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def digest(self) -> str:
        canonical = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def short(self) -> str:
        return self.digest[:SHORT_LENGTH]

    @classmethod
    def derive(cls, dense_identity: str, texts: Sequence[str], *, tokenizer_id: str, k1: float,
               b: float) -> tuple[HybridIdentity, Mapping[str, int]]:
        vocab = vocabulary(texts, tokenizer_id)
        return cls(dense_identity=dense_identity, tokenizer_id=tokenizer_id, k1=float(k1), b=float(b),
                   vocabulary_sha256=vocabulary_sha256(vocab), vocabulary_size=len(vocab),
                   avgdl=average_length(texts, tokenizer_id)), vocab

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HybridIdentity:
        if data.get("schema") != SCHEMA:
            raise HybridIndexError(f"schema {data.get('schema')!r} is not {SCHEMA!r}")
        return cls(**{k: data[k] for k in cls.__dataclass_fields__})


__all__ = [
    "DENSE_VECTOR",
    "PAYLOAD_HYBRID_IDENTITY",
    "PAYLOAD_ROW",
    "SPARSE_VECTOR",
    "HybridIdentity",
    "HybridIndexError",
    "IDF_MODIFIER",
    "SCHEMA",
    "SparseVector",
    "average_length",
    "document_vector",
    "query_vector",
    "vocabulary",
    "vocabulary_sha256",
]
