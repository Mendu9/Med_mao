"""C6's second half: each index manifest has a consumer that checks it before use.

``tests/artifacts/test_index_manifest.py`` proves the manifests parse and that the
verifiers refuse. That is not enough — a verifier nobody calls is the same
documentation-not-a-contract failure one layer down. These tests drive the real
consumers and prove the refusal reaches them:

====================  ==========================================================
manifest              consumer
====================  ==========================================================
chunk.manifest.json   ``sparse_corpus.load_verified_sparse_corpus`` (chunk digest)
sparse.manifest.json  ``sparse_corpus.load_verified_sparse_corpus`` (file digest)
index.manifest.json   ``embedder.get_embedding_model`` (the model IS the identity)
graph.manifest.json   ``graph_builder.load_graph`` (declared edge types)
====================  ==========================================================
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mao.artifacts.derived import write_descriptor
from mao.artifacts.index_manifest import (
    MANIFEST_DIR,
    MANIFEST_FILENAMES,
    IndexIntegrityError,
    IndexManifest,
    IndexManifestError,
    digest_of_items,
    parse_index_manifest,
    shipped_index_manifest,
)
from mao.artifacts.manifest import ArtifactFile, ArtifactManifest, sha256_file
from mao.rag.retrieval import sparse, sparse_corpus as sc


def _pinned_source() -> ArtifactManifest:
    manifest = shipped_index_manifest("sparse")
    return ArtifactManifest(
        artifact_id=manifest.source.artifact_id,
        repo=manifest.source.repo,
        repo_type="dataset",
        revision=manifest.source.revision,
        files=(ArtifactFile(path=manifest.source.file, sha256=manifest.source.sha256, size_bytes=1),),
    )


def _payload(**overrides: Any) -> dict[str, Any]:
    """A sparse-corpus payload claiming to be the artifact the manifests pin."""
    base: dict[str, Any] = {
        "schema": sc.SPARSE_CORPUS_SCHEMA,
        "chunker_id": shipped_index_manifest("sparse").chunker_id,
        "corpus_revision": shipped_index_manifest("sparse").source.revision,
        "corpus": ["some document text"],
        "chunk_ids": ["chunk-that-is-not-in-the-pinned-set"],
        "metadata": [{"doc_id": "PMC1", "source": "PMC1"}],
    }
    base.update(overrides)
    return base


def _shipped_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]) -> Path:
    """Write ``payload`` AS the shipped artifact, descriptor and all.

    The manifests describe the artifact at ``SPARSE_CORPUS_PATH``; relocating that
    constant is how a test drives the production branch rather than the
    explicit-path branch, without touching the real corpus on this machine.
    """
    location = tmp_path / sc.SPARSE_CORPUS_PATH.name
    location.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    write_descriptor(location, source=_pinned_source())
    monkeypatch.setattr(sc, "SPARSE_CORPUS_PATH", location)
    return location


def _describe(
    monkeypatch: pytest.MonkeyPatch, location: Path, payload: dict[str, Any]
) -> None:
    """Make the shipped manifests describe THIS artifact, truthfully.

    Only the two digests move — every identity field (revision, chunker id,
    build parameters) stays exactly as shipped, so the positive control proves
    the loader accepts a matching artifact rather than proving it was handed a
    manifest engineered to agree with anything.
    """
    sha, size = sha256_file(location)
    overrides = {
        "sparse": {"sha256": sha, "bytes": size},
        "chunk": {"sha256": digest_of_items(payload["chunk_ids"]),
                  "items": len(payload["chunk_ids"])},
    }

    def _rebuilt(kind: str) -> IndexManifest:
        raw = json.loads((MANIFEST_DIR / MANIFEST_FILENAMES[kind]).read_text("utf-8"))
        raw["output"].update(overrides[kind])
        return parse_index_manifest(raw)

    monkeypatch.setattr(sc, "shipped_index_manifest", _rebuilt)


class TestTheSparseAndChunkManifestsReachTheLoader:
    def test_a_corpus_whose_chunk_set_is_not_the_pinned_one_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The descriptor would pass this file: its bytes ARE what the build wrote.

        Integrity is not identity. Without the chunk manifest a corpus chunked by
        something else loads silently and every measurement taken against it is
        attributed to the wrong chunker.
        """
        _shipped_artifact(tmp_path, monkeypatch, _payload())
        with pytest.raises(IndexIntegrityError, match="the digest of chunk_ids"):
            sc.load_verified_sparse_corpus()

    def test_a_corpus_chunked_by_another_chunker_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _shipped_artifact(
            tmp_path, monkeypatch, _payload(chunker_id="sliding-window@2.0.0")
        )
        with pytest.raises(IndexIntegrityError, match="chunker_id"):
            sc.load_verified_sparse_corpus()

    def test_a_corpus_from_another_revision_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """"Built from a superseded pin" is the failure the module docstring
        names. Warning about it and loading it anyway is not a refusal — the
        measurement is still attributed to the wrong corpus."""
        _shipped_artifact(tmp_path, monkeypatch, _payload(corpus_revision="0" * 40))
        with pytest.raises(IndexIntegrityError, match="superseded pin"):
            sc.load_verified_sparse_corpus()

    def test_the_scope_is_the_artifact_not_whether_a_path_was_passed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The production call site passes the shipped path EXPLICITLY. Gating on
        `path is None` therefore put the whole C6 check on a branch only tests
        reached. Scope belongs to the artifact: the same bytes somewhere else are
        a different artifact these manifests do not describe."""
        location = _shipped_artifact(tmp_path, monkeypatch, _payload())
        elsewhere = tmp_path / "elsewhere" / sc.SPARSE_CORPUS_PATH.name
        elsewhere.parent.mkdir()
        elsewhere.write_bytes(location.read_bytes())
        write_descriptor(elsewhere, source=_pinned_source())

        # another location: a different artifact, not judged against this pin
        assert sc.load_verified_sparse_corpus(elsewhere) is not None
        # the shipped artifact, named explicitly the way production names it
        with pytest.raises(IndexIntegrityError):
            sc.load_verified_sparse_corpus(location)
        # and the same artifact reached through the default
        with pytest.raises(IndexIntegrityError):
            sc.load_verified_sparse_corpus()

    def test_the_helper_refuses_a_foreign_revision(self) -> None:
        with pytest.raises(IndexIntegrityError, match="superseded pin"):
            sc.verify_against_index_manifests(
                _payload(corpus_revision="0" * 40), Path("x.json")
            )


class TestTheRefusalReachesTheRealQueryPath:
    """F1: a mutation is only evidence for a path the mutation and production
    SHARE. These drive `sparse._load_bm25_from_disk` — the single production
    entry point — not the no-argument convenience branch.
    """

    @staticmethod
    def _production_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]
    ) -> None:
        location = _shipped_artifact(tmp_path, monkeypatch, payload)
        # production names the shipped path explicitly; both constants must move
        # together or the test would be describing a path production never takes.
        monkeypatch.setattr(sparse, "_SPARSE_CORPUS_PATH", location)
        monkeypatch.setattr(sparse, "_BM25_JSON_PATH", tmp_path / "absent.json")
        monkeypatch.setattr(sparse, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
        monkeypatch.setattr(sparse, "_bm25_loaded", False)
        monkeypatch.setattr(sparse, "_bm25_index", None)
        monkeypatch.setattr(sparse, "_bm25_corpus", [])
        monkeypatch.setattr(sparse, "_bm25_provenance", {})
        monkeypatch.delenv("MAO_DISABLE_BM25", raising=False)
        sparse._load_bm25_from_disk()

    def test_the_query_path_refuses_a_corpus_the_manifests_do_not_describe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The defect this replaces: the query path loaded a corpus chunked by
        something the manifest does not name and recorded it as verified."""
        self._production_load(
            tmp_path, monkeypatch, _payload(chunker_id="sliding-window@2.0.0")
        )
        assert sparse._bm25_index is None
        assert sparse._bm25_corpus == []
        assert sparse._bm25_provenance.get("verified") is not True

    def test_the_query_path_refuses_a_corpus_from_a_superseded_pin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._production_load(tmp_path, monkeypatch, _payload(corpus_revision="0" * 40))
        assert sparse._bm25_index is None
        assert sparse._bm25_provenance.get("verified") is not True

    def test_the_refusal_degrades_loudly_rather_than_crashing_the_query(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An identity failure is a different exception family from an integrity
        failure, and the loader must handle it as the refusal it is.

        A generic outer handler further down would also stop the query crashing,
        but it reports "BM25 disk load failed" at WARNING — indistinguishable from
        a corrupt file or a missing dependency. 00_RULES: never hide failures. The
        refusal has to name the artifact and say it failed VERIFICATION, at ERROR,
        or the one signal that the shipped index is not the shipped index is lost
        in the noise of everything else that can go wrong on this path.
        """
        with caplog.at_level("WARNING", logger=sparse.logger.name):
            self._production_load(
                tmp_path, monkeypatch, _payload(chunker_id="sliding-window@2.0.0")
            )
        assert sparse._bm25_loaded is True  # reached, did not escape as an exception
        refusals = [
            record for record in caplog.records
            if record.levelname == "ERROR" and "failed verification" in record.getMessage()
        ]
        assert refusals, (
            "the manifest refusal was not reported as a verification failure; "
            f"records seen: {[(r.levelname, r.getMessage()[:60]) for r in caplog.records]}"
        )

    def test_the_artifact_the_manifests_do_describe_still_loads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The control. Without it the refusals above would pass against a query
        path that refuses everything, which is strictly worse."""
        pytest.importorskip("rank_bm25")
        payload = _payload()
        location = _shipped_artifact(tmp_path, monkeypatch, payload)
        _describe(monkeypatch, location, payload)
        self._production_load(tmp_path, monkeypatch, payload)
        assert sparse._bm25_index is not None
        assert sparse._bm25_corpus == payload["corpus"]
        assert sparse._bm25_provenance.get("verified") is True


class TestTheVectorManifestReachesTheEmbedder:
    def test_a_model_that_is_not_the_manifested_one_is_refused(self) -> None:
        """Change EMBED_MODEL without re-embedding and every later write lands
        vectors from a different space into the same collection. Nothing
        downstream can see that: both spaces are lists of plausible floats."""
        from mao.rag.embedder import verify_model_against_index_manifest

        with pytest.raises(IndexIntegrityError, match="model_id"):
            verify_model_against_index_manifest("sentence-transformers/all-MiniLM-L6-v2")

    def test_the_manifested_model_is_accepted(self) -> None:
        from mao.rag.embedder import verify_model_against_index_manifest

        model = shipped_index_manifest("vector").model
        assert model is not None
        verify_model_against_index_manifest(model.model_id)

    def test_the_model_loader_checks_before_it_loads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The check must run BEFORE SentenceTransformer is constructed — after it,
        the weights are already in memory and the refusal has cost what it exists
        to save."""
        from mao.rag import embedder

        order: list[str] = []

        def spy(model_id: str, *, manifest: object = None) -> None:
            order.append(f"verified:{model_id}")

        class _Boom:
            def __init__(self, name: str, revision: str | None = None) -> None:
                order.append(f"loaded:{name}@{revision}")

        monkeypatch.setattr(embedder, "_model", None)
        monkeypatch.setattr(embedder, "verify_model_against_index_manifest", spy)
        monkeypatch.setitem(
            __import__("sys").modules,
            "sentence_transformers",
            type("m", (), {"SentenceTransformer": _Boom}),
        )
        embedder.get_embedding_model()
        monkeypatch.setattr(embedder, "_model", None)

        assert order[0].startswith("verified:")
        assert order[1].startswith("loaded:")


class TestTheGraphManifestReachesTheGraphLoader:
    @staticmethod
    def _graph(edge_type: str) -> Any:
        import networkx as nx

        G = nx.MultiDiGraph()
        G.add_edge("amyloid-beta", "alzheimers", edge_type=edge_type)
        return G

    def test_an_undeclared_edge_type_is_refused(self, tmp_path: Path) -> None:
        """The graph leg expands along these edges, so an undeclared relation
        reaches an answer unreviewed."""
        from mao.rag.graph_builder import verify_graph_index_manifest

        with pytest.raises(IndexManifestError, match=r"edge type\(s\) \['scraped'\]"):
            verify_graph_index_manifest(self._graph("scraped"), tmp_path / "entity_graph.json")

    @pytest.mark.parametrize("declared", ["co-occurrence", "kg"])
    def test_a_declared_edge_type_is_accepted(self, tmp_path: Path, declared: str) -> None:
        from mao.rag.graph_builder import verify_graph_index_manifest

        verify_graph_index_manifest(self._graph(declared), tmp_path / "entity_graph.json")

    def test_a_subset_of_the_declared_edge_types_is_accepted(self, tmp_path: Path) -> None:
        """Not every ingester has run; absence is not a defect."""
        from mao.rag.graph_builder import verify_graph_index_manifest

        declared = shipped_index_manifest("graph").build_parameters["edge_types"]
        assert len(declared) > 1
        verify_graph_index_manifest(self._graph(declared[0]), tmp_path / "entity_graph.json")

    def test_graph_drift_warns_rather_than_refusing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The graph is accreted by four ingesters, so drift is by design.
        Calling accretion corruption would train readers to ignore the message."""
        from mao.rag.graph_builder import verify_graph_index_manifest

        location = tmp_path / shipped_index_manifest("graph").output.name
        location.write_text("{}", encoding="utf-8")
        with caplog.at_level("WARNING"):
            verify_graph_index_manifest(self._graph("kg"), location)
        assert "point-in-time observation" in caplog.text

    def test_load_graph_applies_the_manifest_only_to_the_shipped_graph(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit path is a caller's own file; the default is the artifact."""
        import networkx as nx

        from mao.rag import graph_builder

        data = nx.node_link_data(self._graph("scraped"), edges="edges")
        location = tmp_path / "entity_graph.json"
        location.write_text(json.dumps(data), encoding="utf-8")

        # explicit path: out of scope, loads
        monkeypatch.setattr(graph_builder, "_graph_cache", None)
        assert graph_builder.load_graph(location) is not None

        # same bytes as the shipped graph: refused
        monkeypatch.setattr(graph_builder, "GRAPH_PATH", location)
        monkeypatch.setattr(graph_builder, "_graph_cache", None)
        with pytest.raises(IndexManifestError, match="does not declare"):
            graph_builder.load_graph()
        monkeypatch.setattr(graph_builder, "_graph_cache", None)
