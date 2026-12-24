"""The derived sparse corpus: built once from the pin, verified on every load.

This is the artifact that carries the pin into retrieval. R-18 splits it in two
and both halves are tested here for the same reason they live in one module: they
have to agree on a format, and a disagreement would show up as a silently empty
or mis-attributed index rather than as an error.

Build side: one entry per document, real C2 chunk ids, and a refusal to emit
nothing. Load side: verify or refuse — never repair, never ignore, never fall
back. Nothing here reaches a network and nothing here can.
"""
from __future__ import annotations

import json

import pytest

from mao.artifacts import parse_manifest
from mao.artifacts.derived import (
    DerivedArtifactIntegrityError,
    DerivedArtifactMissing,
    write_descriptor,
)
from mao.corpus.build import CorpusDocument, content_hash
from mao.rag.contracts import chunk_id_for, is_chunk_id, is_legacy_chunk_id
from mao.rag.retrieval.sparse_corpus import (
    SPARSE_CHUNKER_ID,
    SPARSE_CORPUS_SCHEMA,
    SparseCorpusError,
    build_sparse_corpus,
    load_verified_sparse_corpus,
    write_sparse_corpus,
)

REVISION = "5a74767a457d2c07fdb116d0070f3ffe65d84338"


def _document(pmcid: str, text: str) -> CorpusDocument:
    return CorpusDocument(
        pmcid=pmcid,
        title=f"Title of {pmcid}",
        journal="Journal of Fixtures",
        year="2024",
        doi=f"10.0000/{pmcid}",
        pmid="",
        authors=("Ada Lovelace",),
        article_type="research-article",
        license_id="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        copyright_statement="© the authors",
        pmc_url=f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/",
        text=text,
        sha256=content_hash(text),
        word_count=len(text.split()),
        char_count=len(text),
    )


DOCUMENTS = (
    _document("PMC0000001", "amyloid beta plaques accumulate in the hippocampus"),
    _document("PMC0000002", "ischaemic stroke thrombectomy within six hours"),
)


def _manifest():
    return parse_manifest(
        {
            "artifact_id": "mao-corpus-source",
            "repo": "ArunMendu/mao-corpus-source",
            "repo_type": "dataset",
            "revision": REVISION,
            "files": [{"path": "documents.parquet", "sha256": "0" * 64, "bytes": 1}],
        }
    )


def _built(tmp_path, documents=DOCUMENTS):
    payload = build_sparse_corpus(documents, corpus_revision=REVISION)
    path = write_sparse_corpus(payload, tmp_path / "corpus_v1_sparse.json")
    write_descriptor(path, source=_manifest())
    return path


class TestTheBuildSide:
    def test_one_entry_per_document(self) -> None:
        payload = build_sparse_corpus(DOCUMENTS, corpus_revision=REVISION)
        assert len(payload["corpus"]) == len(DOCUMENTS)
        assert payload["corpus"][0] == DOCUMENTS[0].text

    def test_the_payload_is_what_the_bm25_loader_already_reads(self) -> None:
        """`_load_bm25_from_disk` reads exactly these three parallel lists."""
        payload = build_sparse_corpus(DOCUMENTS, corpus_revision=REVISION)
        assert {"corpus", "chunk_ids", "metadata"} <= set(payload)
        assert len(payload["corpus"]) == len(payload["chunk_ids"]) == len(payload["metadata"])

    def test_chunk_ids_are_valid_c2_ids(self) -> None:
        payload = build_sparse_corpus(DOCUMENTS, corpus_revision=REVISION)
        assert all(is_chunk_id(cid) for cid in payload["chunk_ids"])

    def test_chunk_ids_are_not_positional(self) -> None:
        """A positional id is invalid under C2 and is what the legacy index used."""
        payload = build_sparse_corpus(DOCUMENTS, corpus_revision=REVISION)
        assert not any(is_legacy_chunk_id(cid) for cid in payload["chunk_ids"])

    def test_chunk_ids_are_content_derived_and_reproducible(self) -> None:
        """Recomputed independently from the document, not read back from the payload."""
        payload = build_sparse_corpus(DOCUMENTS, corpus_revision=REVISION)
        document = DOCUMENTS[0]
        expected = chunk_id_for(
            document.sha256,
            SPARSE_CHUNKER_ID,
            (0, document.char_count),
            doc_char_count=document.char_count,
        )
        assert payload["chunk_ids"][0] == expected

    def test_the_span_covers_the_whole_document(self) -> None:
        """Document-level is the claim; a short span would silently make it a chunk."""
        document = DOCUMENTS[1]
        payload = build_sparse_corpus([document], corpus_revision=REVISION)
        whole = chunk_id_for(
            document.sha256,
            SPARSE_CHUNKER_ID,
            (0, document.char_count),
            doc_char_count=document.char_count,
        )
        assert payload["chunk_ids"][0] == whole

    def test_the_chunker_is_named_explicitly(self) -> None:
        payload = build_sparse_corpus(DOCUMENTS, corpus_revision=REVISION)
        assert payload["chunker_id"] == "whole-document@1.0.0"
        assert payload["schema"] == SPARSE_CORPUS_SCHEMA

    def test_metadata_joins_a_hit_back_to_its_corpus_row(self) -> None:
        payload = build_sparse_corpus(DOCUMENTS, corpus_revision=REVISION)
        meta = payload["metadata"][0]
        assert meta["doc_id"] == "PMC0000001"
        assert meta["doc_sha256"] == DOCUMENTS[0].sha256
        assert meta["license_id"] == "CC-BY-4.0"
        assert meta["source"]

    def test_the_pinned_revision_travels_with_the_payload(self) -> None:
        payload = build_sparse_corpus(DOCUMENTS, corpus_revision=REVISION)
        assert payload["corpus_revision"] == REVISION

    def test_building_from_zero_documents_is_refused(self) -> None:
        """An index that loads cleanly and contains nothing is the worst outcome."""
        with pytest.raises(ValueError, match="zero documents"):
            build_sparse_corpus([], corpus_revision=REVISION)

    def test_a_document_with_no_text_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no text"):
            build_sparse_corpus([_document("PMC0000003", "")], corpus_revision=REVISION)


class TestTheLoadSide:
    def test_a_freshly_built_corpus_verifies_and_loads(self, tmp_path) -> None:
        path = _built(tmp_path)
        loaded = load_verified_sparse_corpus(path)
        assert loaded is not None
        assert loaded["corpus"] == [doc.text for doc in DOCUMENTS]

    def test_nothing_built_returns_none_rather_than_raising(self, tmp_path) -> None:
        """The fresh-clone state. It must degrade, not fail the query path."""
        assert load_verified_sparse_corpus(tmp_path / "corpus_v1_sparse.json") is None

    def test_a_corpus_without_a_descriptor_is_not_loaded(self, tmp_path) -> None:
        """Bytes with no recorded digest are indistinguishable from any other bytes."""
        payload = build_sparse_corpus(DOCUMENTS, corpus_revision=REVISION)
        path = write_sparse_corpus(payload, tmp_path / "corpus_v1_sparse.json")
        assert load_verified_sparse_corpus(path) is None

    def test_a_tampered_corpus_is_refused(self, tmp_path) -> None:
        path = _built(tmp_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["corpus"][0] = "injected text that was never in the pinned corpus"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(DerivedArtifactIntegrityError):
            load_verified_sparse_corpus(path)

    def test_a_descriptor_without_its_corpus_is_refused(self, tmp_path) -> None:
        path = _built(tmp_path)
        path.unlink()
        with pytest.raises(DerivedArtifactMissing):
            load_verified_sparse_corpus(path)

    def test_a_ragged_payload_is_refused(self, tmp_path) -> None:
        """Parallel lists that drift make every hit carry another document's provenance."""
        payload = build_sparse_corpus(DOCUMENTS, corpus_revision=REVISION)
        payload["chunk_ids"].pop()
        path = write_sparse_corpus(payload, tmp_path / "corpus_v1_sparse.json")
        write_descriptor(path, source=_manifest())
        with pytest.raises(SparseCorpusError, match="ragged"):
            load_verified_sparse_corpus(path)

    def test_an_empty_corpus_file_is_refused(self, tmp_path) -> None:
        path = tmp_path / "corpus_v1_sparse.json"
        path.write_text(json.dumps({"corpus": [], "chunk_ids": [], "metadata": []}), "utf-8")
        write_descriptor(path, source=_manifest())
        with pytest.raises(SparseCorpusError, match="empty"):
            load_verified_sparse_corpus(path)

    def test_the_verified_load_records_the_source_revision(self, tmp_path, caplog) -> None:
        """An operator reading the log must be able to say which pin is in play."""
        path = _built(tmp_path)
        with caplog.at_level("INFO", logger="mao.rag.retrieval.sparse_corpus"):
            load_verified_sparse_corpus(path)
        assert REVISION in caplog.text


class TestThePinReachesRetrieval:
    """B2's actual demand, end to end and without a network.

    Every link is tested on its own above. This one exists because the seam most
    likely to break silently is the join between them: a build step that writes a
    shape the runtime does not accept would leave BM25 permanently degraded, and
    every individual test would still pass. Only the parquet fetch is substituted
    — the manifest, the artifact verification, the parquet read, the row checks,
    the derivation, the descriptor and the BM25 loader are all real.
    """

    #: Five documents, not the two above. BM25Okapi's IDF for a term appearing in
    #: 1 of 2 documents is log((2-1+0.5)/(1+0.5)) = 0, so every score is zero and
    #: `_bm25_search`'s `> 0` filter drops everything — the chain would look broken
    #: when only the fixture was too small to rank.
    CHAIN_DOCUMENTS = (
        _document("PMC0000001", "amyloid beta plaques accumulate in the hippocampus"),
        _document("PMC0000002", "ischaemic stroke thrombectomy within six hours"),
        _document("PMC0000003", "randomised trial of statins in primary prevention"),
        _document("PMC0000004", "gut microbiome composition after antibiotic exposure"),
        _document("PMC0000005", "cardiac MRI findings in hypertrophic cardiomyopathy"),
    )

    def _pinned_parquet(self, tmp_path):
        import dataclasses

        import pyarrow as pa
        import pyarrow.parquet as pq

        from mao.artifacts.manifest import sha256_file

        rows = [dataclasses.asdict(doc) for doc in self.CHAIN_DOCUMENTS]
        for row in rows:
            row["authors"] = list(row["authors"])
        source = tmp_path / "source" / "documents.parquet"
        source.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), source, compression="zstd")

        digest, size = sha256_file(source)
        manifest_path = tmp_path / "corpus.manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "artifact_id": "mao-corpus-source",
                    "repo": "ArunMendu/mao-corpus-source",
                    "repo_type": "dataset",
                    "revision": REVISION,
                    "files": [
                        {
                            "path": "documents.parquet",
                            "sha256": digest,
                            "bytes": size,
                            "rows": len(self.CHAIN_DOCUMENTS),
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        def fetch(*, repo, repo_type, revision, filename, dest) -> None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(source.read_bytes())

        return manifest_path, fetch

    def test_a_pinned_corpus_becomes_a_bm25_index_the_runtime_accepts(
        self, tmp_path, monkeypatch
    ) -> None:
        pytest.importorskip("pyarrow")
        pytest.importorskip("rank_bm25")

        import mao.rag.retrieval.sparse as sparse
        from mao.corpus.source import corpus_manifest, load_corpus_documents

        # --- build side: resolve the pin, verify it, derive, describe ---
        manifest_path, fetch = self._pinned_parquet(tmp_path)
        documents = load_corpus_documents(
            manifest_path=manifest_path, cache_root=tmp_path / "cache", fetch=fetch
        )
        payload = build_sparse_corpus(
            documents, corpus_revision=corpus_manifest(manifest_path).revision
        )
        derived = write_sparse_corpus(payload, tmp_path / "corpus_v1_sparse.json")
        write_descriptor(derived, source=corpus_manifest(manifest_path))

        # --- query side: the real loader, with no legacy corpus to fall back on ---
        monkeypatch.setattr(sparse, "_SPARSE_CORPUS_PATH", derived)
        monkeypatch.setattr(sparse, "_BM25_JSON_PATH", tmp_path / "absent.json")
        monkeypatch.setattr(sparse, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
        monkeypatch.setattr(sparse, "_bm25_loaded", False)
        monkeypatch.setattr(sparse, "_bm25_index", None)
        monkeypatch.setattr(sparse, "_bm25_corpus", [])
        monkeypatch.setattr(sparse, "_bm25_chunk_ids", [])
        monkeypatch.setattr(sparse, "_bm25_metadata", [])
        monkeypatch.delenv("MAO_DISABLE_BM25", raising=False)

        hits = sparse._bm25_search("amyloid plaques hippocampus", n=5)

        assert hits, "the pinned corpus produced no BM25 hits; the chain is broken"
        assert hits[0]["text"] == self.CHAIN_DOCUMENTS[0].text
        assert hits[0]["metadata"]["doc_id"] == "PMC0000001"
        assert is_chunk_id(hits[0]["chunk_id"])

    def test_the_whole_chain_triggers_no_hub_download(self, tmp_path, monkeypatch) -> None:
        """The build step is allowed to fetch; here it does not, because a fetcher
        was injected. Nothing else in the chain may fetch under any circumstances."""
        pytest.importorskip("pyarrow")
        import huggingface_hub

        from mao.corpus.source import corpus_manifest, load_corpus_documents

        calls: list[dict] = []

        def record(*args: object, **kwargs: object) -> str:
            calls.append({"args": args, "kwargs": kwargs})
            return ""

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", record)
        manifest_path, fetch = self._pinned_parquet(tmp_path)
        documents = load_corpus_documents(
            manifest_path=manifest_path, cache_root=tmp_path / "cache", fetch=fetch
        )
        derived = write_sparse_corpus(
            build_sparse_corpus(documents, corpus_revision=REVISION),
            tmp_path / "corpus_v1_sparse.json",
        )
        write_descriptor(derived, source=corpus_manifest(manifest_path))
        load_verified_sparse_corpus(derived)

        assert calls == []
