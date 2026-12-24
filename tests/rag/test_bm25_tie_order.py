"""W4-A2-2: the production BM25 leg breaks score ties in corpus order, as the benchmark does."""
from __future__ import annotations

import pytest

from mao.rag.retrieval import sparse

#: Four byte-identical documents tie on every query; the fifth never matches.
TEXTS = ["amyloid plaque imaging"] * 4 + ["unrelated cardiology text"]


@pytest.fixture()
def tied_leg(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MAO_DISABLE_BM25", raising=False)
    monkeypatch.setattr(sparse, "_bm25_loaded", True)
    monkeypatch.setattr(sparse, "_bm25_index", sparse.build_bm25_index(TEXTS, sparse.INCUMBENT_BM25))
    monkeypatch.setattr(sparse, "_bm25_corpus", list(TEXTS))
    monkeypatch.setattr(sparse, "_bm25_chunk_ids", [f"c{i}" for i in range(len(TEXTS))])
    monkeypatch.setattr(sparse, "_bm25_metadata", [{"source": f"PMC{i}"} for i in range(len(TEXTS))])
    monkeypatch.setattr(sparse, "_bm25_parameters", sparse.INCUMBENT_BM25)
    return sparse


def test_tied_scores_come_back_in_corpus_order(tied_leg) -> None:
    hits = tied_leg._bm25_search("amyloid imaging", n=10)
    assert [h["chunk_id"] for h in hits] == ["c0", "c1", "c2", "c3"]
    assert len({h["score"] for h in hits}) == 1


def test_the_cut_keeps_the_earliest_of_the_tied_documents(tied_leg) -> None:
    assert [h["chunk_id"] for h in tied_leg._bm25_search("amyloid imaging", n=2)] == ["c0", "c1"]
