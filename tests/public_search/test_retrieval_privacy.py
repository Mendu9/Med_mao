"""P11 review M-b and LOW-1: the library search itself, through the real `retrieve` (only the Qdrant seam and the
ranking are stubbed), writes no word of the question to any log at the Space's most verbose setting, and on a
public Space it neither reads nor writes the retrieval cache, so the question is not stored there either.
"""
from __future__ import annotations

import pytest

from mao.rag.retrieval import pipeline
from mao.rag.retrieval.serving import TIER_CLOUD
from tests.public_search.test_no_model_and_nothing_logged import space_logging  # noqa: F401 - fixture

MARK = "zq7xvq"
#: "alzheimer" is in the fast-path synonym table, so query expansion acts on it.
QUESTION = f"Does alzheimer {MARK} memory decline get worse?"


@pytest.fixture
def offline_retrieval(monkeypatch):
    monkeypatch.setattr(pipeline, "serve_candidates", lambda q, package, n: (["fused"], TIER_CLOUD, None))
    monkeypatch.setattr(pipeline, "_passthrough", lambda fused, k: ["chunk"])
    monkeypatch.setattr(pipeline, "rerank", lambda q, fused, top_k: ["chunk"])
    monkeypatch.setattr(pipeline, "_mmr_dedup", lambda ranked, threshold: ["chunk"])
    used: list[str] = []

    class Cache:
        def make_semantic_key(self, *a, **k):
            return "key"

        def get(self, key):
            used.append("get")
            return None

        def set(self, key, value):
            used.append("set")

    monkeypatch.setattr(pipeline, "_cache", Cache())
    return used


def _space(monkeypatch, on: bool) -> None:
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE"):
        monkeypatch.delenv(name, raising=False)
    if on:
        monkeypatch.setenv("SPACE_ID", "owner/space")


def test_no_word_of_the_question_reaches_the_log_through_retrieval(offline_retrieval, space_logging,
                                                                     monkeypatch) -> None:
    _space(monkeypatch, True)
    assert list(pipeline.retrieve(QUESTION)) == ["chunk"]
    messages = [r.getMessage().lower() for r in space_logging.records]
    assert messages, "the capture saw nothing: the test would prove nothing"
    assert not [m for m in messages if MARK in m or "alzheimer" in m]


@pytest.mark.parametrize("on_space", [False, True])
def test_a_public_space_neither_reads_nor_writes_the_retrieval_cache(offline_retrieval, monkeypatch,
                                                                      on_space) -> None:
    _space(monkeypatch, on_space)
    pipeline.retrieve(QUESTION)
    assert offline_retrieval == ([] if on_space else ["get", "set"])
