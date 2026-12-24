"""R-18: the query path verifies local artifacts and never fetches the corpus.

Wiring the pinned artifact into the runtime (B2) has one obvious wrong shape —
putting an `hf_hub_download` back on the query path — and that shape would
re-break a finding R6 deliberately closed. The corpus the old loader downloaded
is the legacy 161 MB blob the P2-0 audit found unpublishable, so pinning that
download was never the fix; removing it was. What replaced it is a *derived*
artifact, built by an explicit entry point and checksum-verified before use.

This file holds the boundary from two directions:

* **Behaviourally** — drive a real ``retrieve()`` with nothing on disk and assert
  that no hub download and no artifact resolution happened. Calls are *recorded*,
  not raised, for the reason ``test_bm25_loader.py`` already gives: the loader
  catches broadly, so an exception would be swallowed and the test would pass
  without proving anything.
* **Structurally** — assert that ``mao.corpus.source``, the one module that can
  fetch the corpus, is not in the retrieval pipeline's import closure at all.
  A behavioural test only covers the paths it happens to walk; this covers the
  ones a future edit might add.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MAO = REPO / "mao"

#: The only module in `mao/` that resolves the pinned corpus, and therefore the
#: only one that can reach a network for it.
FETCHING_MODULE = "mao.corpus.source"

#: Where retrieval starts.
PIPELINE = "mao.rag.retrieval.pipeline"


class _EmptyGraph:
    def number_of_nodes(self) -> int:
        return 0


class _AlwaysMissCache:
    def make_semantic_key(self, query, **kwargs):
        return "sem:test"

    def make_key(self, embedding, **kwargs):
        return "vec:test"

    def get(self, key):
        return None

    def set(self, key, value):
        return None


@pytest.fixture()
def cold_query_path(monkeypatch, tmp_path):
    """A real `retrieve()` with every heavy leg stubbed and no corpus anywhere.

    The sparse leg is deliberately NOT stubbed — it is the leg under test, and it
    is the one that used to fetch.
    """
    import mao.rag.retrieval.pipeline as pipeline
    import mao.rag.retrieval.sparse as sparse

    # F1(b): pin the artifact cache to an empty directory. Without this the guards
    # are only as strong as the machine they run on: `resolve()` on an ALREADY
    # MATERIALIZED artifact re-verifies from disk and returns without fetching, so
    # "no hub download" would be satisfied by a warm cache rather than by the
    # absence of a fetch. A review probe passed 23 tests that way. Cold cache here
    # means a fetch is the only way any of these calls could succeed.
    monkeypatch.setenv("MAO_ARTIFACT_CACHE", str(tmp_path / "cold-artifact-cache"))
    monkeypatch.delenv("HF_HOME", raising=False)

    monkeypatch.setattr(pipeline, "_cache", _AlwaysMissCache())
    monkeypatch.setattr(pipeline, "embed_query", lambda query: [0.1, 0.2, 0.3])
    monkeypatch.setattr(pipeline, "_vector_search", lambda query, n: [])
    monkeypatch.setattr(pipeline, "extract_entities", lambda text: [])
    monkeypatch.setattr(pipeline, "load_graph", _EmptyGraph)
    monkeypatch.setattr(pipeline, "rerank", lambda query, chunks, top_k: [])

    # Nothing on disk: no derived artifact, no legacy corpus, no legacy pickle.
    monkeypatch.setattr(sparse, "_SPARSE_CORPUS_PATH", tmp_path / "absent-derived.json")
    monkeypatch.setattr(sparse, "_BM25_JSON_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(sparse, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
    monkeypatch.setattr(sparse, "_bm25_loaded", False)
    monkeypatch.setattr(sparse, "_bm25_index", None)
    monkeypatch.setattr(sparse, "_bm25_corpus", [])
    monkeypatch.delenv("MAO_DISABLE_BM25", raising=False)
    return pipeline


class TestRetrieveNeverFetches:
    def test_a_query_with_no_corpus_triggers_no_hub_download(
        self, cold_query_path, monkeypatch
    ) -> None:
        import huggingface_hub

        calls: list[dict] = []

        def record(*args: object, **kwargs: object) -> str:
            calls.append({"args": args, "kwargs": kwargs})
            return ""

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", record)
        cold_query_path.retrieve_incumbent("what causes amyloid plaques")

        assert calls == [], (
            "retrieve() fetched from the hub. R-18: pinned corpus materialization "
            "belongs to an explicit build path, never the query hot path"
        )

    def test_a_query_never_resolves_the_pinned_artifact(
        self, cold_query_path, monkeypatch
    ) -> None:
        """One level above the download: `resolve()` itself must not be called.

        Reached through ``sys.modules`` because ``mao.artifacts.__init__`` re-exports
        the *function* ``resolve``, which shadows the submodule of the same name —
        patching the attribute would rebind the wrong object and prove nothing.
        Recorded rather than raised, for the same reason as the test above.
        """
        import sys

        import mao.artifacts as artifacts_pkg
        import mao.corpus.source as corpus_source

        resolve_module = sys.modules["mao.artifacts.resolve"]
        calls: list[str] = []

        def record(*args: object, **kwargs: object) -> None:
            calls.append("resolve")
            return None

        # F1: `mao/artifacts/__init__.py` does `from mao.artifacts.resolve import
        # resolve`, which creates a SECOND binding — the package attribute — that
        # shadows the submodule. Patching only the submodule left
        # `from mao.artifacts import resolve` reaching the real function, and a
        # review probe written exactly that way passed this test. Both bindings are
        # now spied, so neither spelling escapes.
        monkeypatch.setattr(resolve_module, "resolve", record)
        monkeypatch.setattr(artifacts_pkg, "resolve", record)
        monkeypatch.setattr(corpus_source, "resolve", record)
        monkeypatch.setattr(resolve_module, "_hf_download", record)
        cold_query_path.retrieve_incumbent("what causes amyloid plaques")

        assert calls == [], "retrieve() resolved a pinned artifact; only build code may"

    def test_the_query_still_returns_rather_than_raising(self, cold_query_path) -> None:
        """Degrading to dense-only is the required behaviour, not an error."""
        assert cold_query_path.retrieve_incumbent("what causes amyloid plaques") == []


class TestThePromotedPathNeverFetches:
    """P2-12 (W7): the promoted package's path, cold, with no corpus: it refuses, and it fetches nothing.

    Unlike the incumbent it does not degrade: a hybrid query needs the vocabulary its collection
    was built from, and a query built without it would search an index nobody measured.
    """

    def test_no_corpus_is_a_typed_refusal_and_no_hub_call(self, cold_query_path, tmp_path, monkeypatch) -> None:
        import huggingface_hub

        from mao.rag.retrieval import hybrid
        from mao.rag.retrieval_package import RetrievalPackageError, parse_package
        from tests.rag.test_promoted_retrieval import _native_body

        calls: list[object] = []
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: calls.append(a) or "")
        monkeypatch.setattr(cold_query_path, "_package", parse_package(_native_body()))
        monkeypatch.setattr(hybrid, "_vocabulary", None)
        monkeypatch.setattr(hybrid, "embed_query", lambda q: [0.1, 0.2, 0.3])
        monkeypatch.setattr("mao.rag.retrieval.sparse._verified_texts", None)
        monkeypatch.setattr("mao.rag.retrieval.sparse.VOCABULARY_PATH", tmp_path / "absent.txt")
        monkeypatch.setattr(hybrid, "_read_client", lambda: (_ for _ in ()).throw(AssertionError("no client")))
        with pytest.raises(RetrievalPackageError) as caught:
            cold_query_path.retrieve("what causes amyloid plaques")
        # D-03 v1 (SR-01): still a typed refusal raised before any query, now spelled as the one
        # package failure the seam emits. Its message names types only (`/eval/retrieval` returns
        # `detail=str(exc)`); the missing corpus is named by the chained cause.
        assert isinstance(caught.value, hybrid.PackageUnavailable)
        assert caught.value.classification == "serving"
        assert "no verified sparse corpus" not in str(caught.value)
        assert "no verified sparse corpus" in str(caught.value.__cause__)
        assert calls == []


class TestTheFetchingModuleIsOutOfReach:
    """A behavioural test walks the paths it happens to walk. This one walks all of them."""

    @staticmethod
    def _imports(path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module)
                names.update(f"{node.module}.{alias.name}" for alias in node.names)
        return names

    @staticmethod
    def _path_for(module: str) -> Path | None:
        relative = Path(*module.split("."))
        for candidate in (REPO / relative.with_suffix(".py"), REPO / relative / "__init__.py"):
            if candidate.is_file():
                return candidate
        return None

    @classmethod
    def _closure(cls, root: str) -> set[str]:
        """Every `mao.*` module reachable from `root` by import, including through
        package `__init__` files — so nothing hides behind a package boundary."""
        seen: set[str] = set()
        pending = [root]
        while pending:
            module = pending.pop()
            if module in seen:
                continue
            seen.add(module)
            path = cls._path_for(module)
            if path is None:
                continue
            for name in cls._imports(path):
                if not name.startswith("mao."):
                    continue
                pending.append(name)
                # A submodule import also executes its parent packages.
                parts = name.split(".")
                for depth in range(2, len(parts)):
                    pending.append(".".join(parts[:depth]))
        return seen

    def test_the_corpus_resolver_is_not_reachable_from_the_pipeline(self) -> None:
        closure = self._closure(PIPELINE)
        assert FETCHING_MODULE not in closure, (
            f"{FETCHING_MODULE} is reachable from {PIPELINE}. It resolves the pinned "
            "corpus and can reach a network; R-18 keeps it off the query path entirely."
        )

    def test_nothing_on_the_query_path_names_the_resolver(self) -> None:
        """F1: the assertion above was scoped to the wrong module and a probe walked through it.

        `mao.corpus.source` was never in the pipeline's closure to begin with — it
        is a *build* module, so forbidding it forbade nothing. Meanwhile
        `mao.artifacts.resolve` IS in the closure, because importing
        `mao.artifacts.derived` executes `mao/artifacts/__init__.py`, which imports
        the resolver. A review probe exploited exactly that gap: a direct
        ``resolve(load_manifest(...))`` written into `_load_bm25_from_disk` passed
        every guard on a machine whose artifact cache was warm.

        So the assertion is inverted to name the capability rather than one module:
        no file the query path pulls in may reference `mao.artifacts.resolve` at
        all. `mao/artifacts/__init__.py` is the sole exemption — it is the
        package's own re-export surface, and removing `resolve` from it is a wider
        API decision than this task should take.
        """
        exempt = {"mao.artifacts"}  # the package __init__ re-exports; that is its job
        offenders: dict[str, set[str]] = {}
        for module in sorted(self._closure(PIPELINE)):
            if module in exempt:
                continue
            path = self._path_for(module)
            if path is None:
                continue
            named = {
                name
                for name in self._imports(path)
                if name == "mao.artifacts.resolve" or name.startswith("mao.artifacts.resolve.")
            }
            if named:
                offenders[module] = named

        assert not offenders, (
            "a module on the query path names mao.artifacts.resolve — that is the only "
            f"fetch route in the package, and R-18 forbids it on a query: {offenders}. "
            "Runtime verifies local artifacts through mao.artifacts.derived; only an "
            "explicit build entry point may resolve."
        )

    def test_the_resolver_is_reachable_only_through_the_package_init(self) -> None:
        """Guards the exemption above from silently covering a real offender.

        If `mao.artifacts.resolve` ever stops being in the closure, the test above
        becomes vacuous and nobody would notice. This pins the reason the
        exemption exists.
        """
        closure = self._closure(PIPELINE)
        assert "mao.artifacts" in closure
        assert "mao.artifacts.resolve" in closure, (
            "mao.artifacts.resolve is no longer in the pipeline's import closure. "
            "That is an improvement, but the exemption in the previous test is now "
            "dead weight and should be removed rather than left to hide an offender."
        )

    def test_the_sparse_leg_does_reach_the_verifier(self) -> None:
        """The other half of the same property: verification IS on the query path."""
        closure = self._closure("mao.rag.retrieval.sparse")
        assert "mao.artifacts.derived" in closure
        assert "mao.rag.retrieval.sparse_corpus" in closure

    def test_the_pipeline_reaches_the_sparse_leg(self) -> None:
        """Guards the two assertions above against being vacuously scoped."""
        assert "mao.rag.retrieval.sparse" in self._closure(PIPELINE)
