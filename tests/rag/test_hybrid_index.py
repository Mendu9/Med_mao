"""P2-12 (W7): the native sparse derivation is the one W6 measured, and its identity is what it means."""
from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import replace

import pytest

from mao.rag.hybrid_index import (
    HybridIdentity,
    HybridIndexError,
    document_vector,
    query_vector,
    vocabulary,
    vocabulary_sha256,
)
from mao.rag.retrieval.tokenize import INCUMBENT_TOKENIZER_ID, get_tokenizer

TEXTS = [
    "Amyloid beta plaques accumulate in Alzheimer disease",
    "Donepezil slows the heart rate; bradycardia is a known effect",
    "Plaques plaques plaques and tangles in the cortex",
]
K1, B = 1.5, 0.75


def _w6_native_hybrid_vectors(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    """scripts.run_fusion_benchmark.NativeHybrid.__init__'s derivation, verbatim - what W6 measured."""
    tokenized = [t.lower().split() for t in texts]
    vocab = {t: i for i, t in enumerate(sorted({t for doc in tokenized for t in doc}))}
    avgdl = statistics.fmean(len(doc) for doc in tokenized)
    out = []
    for doc in tokenized:
        counts = Counter(doc)
        norm = K1 * (1 - B + B * len(doc) / avgdl)
        terms = sorted(counts, key=vocab.__getitem__)
        out.append(([vocab[t] for t in terms], [counts[t] * (K1 + 1) / (counts[t] + norm) for t in terms]))
    return out


def test_the_incumbent_tokenizer_is_the_measured_one() -> None:
    for text in [*TEXTS, "Mixed\tCASE  and NBSP"]:
        assert get_tokenizer(INCUMBENT_TOKENIZER_ID)(text) == text.lower().split()


def test_document_vectors_equal_the_w6_derivation_exactly() -> None:
    identity, vocab = HybridIdentity.derive("e" * 64, TEXTS, tokenizer_id=INCUMBENT_TOKENIZER_ID, k1=K1, b=B)
    tokenize = get_tokenizer(INCUMBENT_TOKENIZER_ID)
    ours = [document_vector(tokenize(t), vocab, avgdl=identity.avgdl, k1=K1, b=B) for t in TEXTS]
    theirs = _w6_native_hybrid_vectors(TEXTS)
    assert [(list(v.indices), list(v.values)) for v in ours] == theirs  # exact float equality


def test_the_query_vector_counts_in_vocabulary_tokens_and_drops_the_rest() -> None:
    vocab = vocabulary(TEXTS, INCUMBENT_TOKENIZER_ID)
    vector = query_vector("plaques Plaques unseen-token donepezil", vocab, INCUMBENT_TOKENIZER_ID)
    assert list(vector.indices) == sorted(vector.indices)
    assert dict(zip(vector.indices, vector.values, strict=True)) == {vocab["plaques"]: 2.0, vocab["donepezil"]: 1.0}
    assert query_vector("entirely absent words", vocab, INCUMBENT_TOKENIZER_ID).indices == ()


def test_a_document_token_outside_the_vocabulary_is_refused() -> None:
    vocab = vocabulary(TEXTS[:1], INCUMBENT_TOKENIZER_ID)
    with pytest.raises(HybridIndexError):
        document_vector(["donepezil"], vocab, avgdl=5.0, k1=K1, b=B)


def test_the_identity_moves_with_every_input_that_changes_a_stored_vector() -> None:
    base, _ = HybridIdentity.derive("e" * 64, TEXTS, tokenizer_id=INCUMBENT_TOKENIZER_ID, k1=K1, b=B)
    variants = [
        HybridIdentity.derive("f" * 64, TEXTS, tokenizer_id=INCUMBENT_TOKENIZER_ID, k1=K1, b=B)[0],
        HybridIdentity.derive("e" * 64, TEXTS[:2], tokenizer_id=INCUMBENT_TOKENIZER_ID, k1=K1, b=B)[0],
        HybridIdentity.derive("e" * 64, TEXTS, tokenizer_id=INCUMBENT_TOKENIZER_ID, k1=2.0, b=B)[0],
        HybridIdentity.derive("e" * 64, TEXTS, tokenizer_id="biomedical@1.0.0", k1=K1, b=B)[0],
        replace(base, modifier="none"),
    ]
    assert len({base.digest, *(v.digest for v in variants)}) == len(variants) + 1
    assert HybridIdentity.from_dict(base.as_dict()) == base


def test_the_vocabulary_digest_is_order_independent_of_the_input_texts() -> None:
    assert vocabulary_sha256(vocabulary(TEXTS, INCUMBENT_TOKENIZER_ID)) == \
        vocabulary_sha256(vocabulary(list(reversed(TEXTS)), INCUMBENT_TOKENIZER_ID))
