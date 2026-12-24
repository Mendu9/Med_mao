"""retrieve() must build cache keys from stable digests only (P2-6, P1-19).

The retrieval algorithm itself is out of scope here — these tests only pin the
key construction, so gunicorn workers agree on keys and a reranker toggle or a
re-ingest cannot serve stale results.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

# W3.5 moved `retrieve()` out of the `mao/rag/retriever.py` god module into the
# orchestrator. The AST guard below reads source text and the two tests below
# patch module globals `retrieve()` reads (`_cache`, `embed_query`), so both must
# address the module that now DEFINES it. Pointed at the facade, the AST guard
# would find no `retrieve` FunctionDef and the monkeypatches would rebind names
# the function never reads.
RETRIEVER_SRC = (
    Path(__file__).resolve().parents[2] / "mao" / "rag" / "retrieval" / "pipeline.py"
)


def _retrieve_source() -> str:
    tree = ast.parse(RETRIEVER_SRC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "retrieve":
            return ast.get_source_segment(RETRIEVER_SRC.read_text(encoding="utf-8"), node) or ""
    raise AssertionError("retrieve() not found in mao/rag/retrieval/pipeline.py")


def test_retrieve_does_not_use_builtin_hash_for_cache_keys() -> None:
    """builtin hash() is PYTHONHASHSEED-salted — workers would fragment the cache (P2-6)."""
    tree = ast.parse(_retrieve_source())
    offenders = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "hash"
    ]
    assert not offenders, "retrieve() must not call builtin hash() when building cache keys"


def test_retrieve_passes_top_n_and_domain_into_both_cache_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both the semantic and the vector key must carry domain, top_n and top_k (P1-19)."""
    import mao.rag.retrieval.pipeline as retriever

    seen: dict[str, dict] = {}

    class _SpyCache:
        def make_semantic_key(self, query, **kwargs):
            seen["semantic"] = kwargs
            return "sem:spy"

        def make_key(self, embedding, **kwargs):
            seen["vector"] = kwargs
            return "vec:spy"

        def get(self, key):
            return ["sentinel"] if key == "sem:spy" else None

        def set(self, key, value):
            return None

    monkeypatch.setattr(retriever, "_cache", _SpyCache())
    monkeypatch.setattr(retriever, "embed_query", lambda q: [0.1, 0.2, 0.3])

    result = retriever.retrieve_incumbent("some query", top_n=37, top_k=7, domain="stroke")

    assert result == ["sentinel"]
    assert seen["semantic"]["domain"] == "stroke"
    assert seen["semantic"]["top_k"] == 7
    assert seen["semantic"]["top_n"] == 37


def test_retrieve_vector_key_receives_context_when_semantic_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mao.rag.retrieval.pipeline as retriever

    seen: dict[str, dict] = {}

    class _SpyCache:
        def make_semantic_key(self, query, **kwargs):
            seen["semantic"] = kwargs
            return "sem:spy"

        def make_key(self, embedding, **kwargs):
            seen["vector"] = kwargs
            return "vec:spy"

        def get(self, key):
            return ["sentinel"] if key == "vec:spy" else None

        def set(self, key, value):
            return None

    monkeypatch.setattr(retriever, "_cache", _SpyCache())
    monkeypatch.setattr(retriever, "embed_query", lambda q: [0.1, 0.2, 0.3])

    result = retriever.retrieve_incumbent("some query", top_n=37, top_k=7, domain="stroke")

    assert result == ["sentinel"]
    assert seen["vector"]["domain"] == "stroke"
    assert seen["vector"]["top_n"] == 37
    assert seen["vector"]["top_k"] == 7


def test_the_incumbent_and_the_promoted_package_never_share_a_key() -> None:
    """G7-10: the same query, domain, top_n and top_k key differently on the two pipelines."""
    from mao.core.query_cache import INCUMBENT_PIPELINE, QueryCache

    cache = QueryCache(ttl=1)
    promoted = cache.make_semantic_key("amyloid", domain="stroke", top_k=5, top_n=100)
    incumbent = cache.make_semantic_key("amyloid", domain="stroke", top_k=5, top_n=100, pipeline=INCUMBENT_PIPELINE)
    assert promoted != incumbent
    assert cache.make_key([0.1], domain="d", top_n=1, top_k=1) != cache.make_key(
        [0.1], domain="d", top_n=1, top_k=1, pipeline=INCUMBENT_PIPELINE)


def test_retrieve_incumbent_keys_carry_its_pipeline_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    import mao.rag.retrieval.pipeline as retriever
    from mao.core.query_cache import INCUMBENT_PIPELINE

    seen: dict[str, dict] = {}

    class _SpyCache:
        def make_semantic_key(self, query, **kwargs):
            seen["semantic"] = kwargs
            return "sem:spy"

        def get(self, key):
            return ["sentinel"]

    monkeypatch.setattr(retriever, "_cache", _SpyCache())
    retriever.retrieve_incumbent("some query", top_n=3, top_k=2)
    assert seen["semantic"]["pipeline"] == INCUMBENT_PIPELINE
