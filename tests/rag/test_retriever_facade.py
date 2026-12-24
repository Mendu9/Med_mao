"""W3.5 — `mao.rag.retriever` is now a facade; its surface must not drift.

The decomposition into `mao.rag.retrieval.{dense,sparse,fusion,graph,pipeline}`
is only behaviour-preserving for existing importers while every name that was
importable from `mao.rag.retriever` before the split is still importable from it
after. This file freezes that surface so a later wave cannot silently drop one.

The frozen list is the literal module namespace of `mao/rag/retriever.py` at
commit 2ecd365 (the commit before the decomposition), minus dunders. It includes
the names this module merely IMPORTED as well as the ones it DEFINED, because
`from mao.rag.retriever import cfg` worked before and dropping it would be just
as much a break as dropping `retrieve`.
"""
from __future__ import annotations

import importlib

import pytest

#: Exactly `sorted(n for n in vars(mao.rag.retriever) if not n.startswith("__"))`
#: as measured on the pre-decomposition module. Do not edit to make a change
#: pass — removing a name here is removing it from a published import surface.
PRE_DECOMPOSITION_SURFACE = frozenset({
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
    "annotations",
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
})

#: The names other modules actually reach for today, by direct import or by
#: attribute access. Listed separately from the frozen set so that a reader can
#: see which entries have a known caller; `tests/trust`, `tests/eval`,
#: `mao/agents/*` and `mao/data/ingest_*` break immediately if one disappears.
NAMES_WITH_KNOWN_CALLERS = (
    "retrieve",
    "_apply_domain_boost",
    "_bm25_search",
    "_build_bm25_index",
    "_vector_search",
    "_entity_search",
)


class TestTheFacadeSurfaceIsUnchanged:
    def test_no_name_was_dropped_and_none_was_added(self) -> None:
        retriever = importlib.import_module("mao.rag.retriever")
        observed = {name for name in vars(retriever) if not name.startswith("__")}
        assert observed == set(PRE_DECOMPOSITION_SURFACE), (
            f"dropped: {sorted(PRE_DECOMPOSITION_SURFACE - observed)}; "
            f"added: {sorted(observed - PRE_DECOMPOSITION_SURFACE)}"
        )

    def test_dunder_all_declares_the_same_surface(self) -> None:
        """`__all__` is what stops ruff deleting the re-exports as unused, so it
        has to stay in step with the namespace or the surface rots silently."""
        retriever = importlib.import_module("mao.rag.retriever")
        # `annotations` comes from `from __future__ import annotations` and
        # cannot be re-exported deliberately; it is the one documented gap.
        assert set(retriever.__all__) == set(PRE_DECOMPOSITION_SURFACE) - {"annotations"}

    @pytest.mark.parametrize("name", sorted(PRE_DECOMPOSITION_SURFACE - {"annotations"}))
    def test_every_frozen_name_is_importable_by_from_import(self, name: str) -> None:
        """`getattr` on the module is not the same check as `from x import y`
        under `--import-mode=importlib`; assert the form callers actually use."""
        module = importlib.import_module("mao.rag.retriever")
        assert hasattr(module, name)
        namespace: dict[str, object] = {}
        exec(f"from mao.rag.retriever import {name}", namespace)  # noqa: S102
        assert name in namespace

    @pytest.mark.parametrize("name", NAMES_WITH_KNOWN_CALLERS)
    def test_a_name_with_a_known_caller_resolves_to_the_owning_module(
        self, name: str
    ) -> None:
        """A re-export must bind the real object, not a copy: `tests/trust` calls
        `retriever._vector_search` and expects the egress authorisation inside
        `retrieval.dense` to fire."""
        retriever = importlib.import_module("mao.rag.retriever")
        obj = getattr(retriever, name)
        assert callable(obj)
        assert obj.__module__.startswith("mao.rag.retrieval."), obj.__module__


class TestTheFacadeHoldsNoRetrievalLogic:
    """The point of W3.5: a Wave-4/5/6 task must never need to edit this file."""

    def test_it_defines_no_function(self) -> None:
        import ast
        import pathlib

        source = pathlib.Path(
            importlib.import_module("mao.rag.retriever").__file__  # type: ignore[arg-type]
        ).read_text(encoding="utf-8")
        defined = [
            node.name
            for node in ast.parse(source).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        assert defined == [], f"the facade grew logic again: {defined}"

    def test_the_five_leg_modules_all_exist(self) -> None:
        for leg in ("dense", "sparse", "fusion", "graph", "pipeline"):
            importlib.import_module(f"mao.rag.retrieval.{leg}")
