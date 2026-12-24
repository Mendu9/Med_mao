"""Corpus V1 is read through its pin, or it is not read.

These tests never touch the network. The fetcher is injected exactly as
``tests/artifacts/test_resolve.py`` does it, so what is exercised is the real
manifest, the real verification and the real parquet reader — only the HTTP call
is substituted. The fixture parquet is two documents written in ``tmp_path``; the
real artifact is 8 MB and 584 rows and has no business in a unit test
(``00_RULES.md``: production-size downloads require an explicit integration job).

The theme underneath every assertion is that there is no quiet failure here. A
corpus that cannot be read raises. A corpus whose rows have been rewritten
raises. A corpus with no documents raises. None of them returns ``()``, because
an empty corpus that looks like a working one is how a benchmark measures nothing
and reports it as a result.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

from mao.artifacts import ArtifactIntegrityError
from mao.artifacts.manifest import sha256_file
from mao.corpus.build import CorpusDocument, content_hash
from mao.corpus.source import (
    CORPUS_MANIFEST_PATH,
    DOCUMENTS_FILE,
    CorpusSourceError,
    corpus_manifest,
    load_corpus_documents,
    read_documents,
    resolve_corpus_artifact,
)

REVISION = "5a74767a457d2c07fdb116d0070f3ffe65d84338"

pyarrow = pytest.importorskip("pyarrow", reason="Corpus V1 is a parquet artifact")


def _document(pmcid: str, text: str) -> CorpusDocument:
    return CorpusDocument(
        pmcid=pmcid,
        title=f"Title of {pmcid}",
        journal="Journal of Fixtures",
        year="2024",
        doi=f"10.0000/{pmcid}",
        pmid="",
        authors=("Ada Lovelace", "Alan Turing"),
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


FIXTURE_DOCUMENTS = (
    _document("PMC0000001", "amyloid beta plaques accumulate in the hippocampus"),
    _document("PMC0000002", "ischaemic stroke thrombectomy within six hours"),
)


def _rows(documents=FIXTURE_DOCUMENTS) -> list[dict]:
    rows = [dataclasses.asdict(doc) for doc in documents]
    for row in rows:
        row["authors"] = list(row["authors"])
    return rows


def _write_parquet(path: Path, rows: list[dict]) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")
    return path


@pytest.fixture()
def pinned_corpus(tmp_path):
    """A parquet on disk, a manifest pinning its real digest, and a fetcher.

    Returns ``(manifest_path, fetcher, cache_root)``. The fetcher copies the
    fixture file, so the resolver's verification runs for real against bytes it
    did not produce — which is the property that matters.
    """
    source = _write_parquet(tmp_path / "source" / DOCUMENTS_FILE, _rows())
    digest, size = sha256_file(source)

    manifest_path = tmp_path / "corpus.manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "artifact_id": "mao-corpus-source",
                "repo": "ArunMendu/mao-corpus-source",
                "repo_type": "dataset",
                "revision": REVISION,
                "files": [{"path": DOCUMENTS_FILE, "sha256": digest, "bytes": size, "rows": 2}],
            }
        ),
        encoding="utf-8",
    )
    return manifest_path, _CopyingFetcher(source), tmp_path / "cache"


class _CopyingFetcher:
    """Copies a local fixture and records exactly what was asked for."""

    def __init__(self, source: Path) -> None:
        self.source = source
        self.calls: list[dict[str, str]] = []

    def __call__(self, *, repo, repo_type, revision, filename, dest) -> None:
        self.calls.append(
            {"repo": repo, "repo_type": repo_type, "revision": revision, "filename": filename}
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.source.read_bytes())


class TestTheShippedPin:
    """No network: the manifest in Git is data, and it must describe the corpus."""

    def test_the_default_manifest_path_is_the_one_in_git(self) -> None:
        assert CORPUS_MANIFEST_PATH.is_file()
        assert CORPUS_MANIFEST_PATH.name == "corpus.manifest.json"

    def test_the_shipped_pin_parses_and_names_an_immutable_revision(self) -> None:
        manifest = corpus_manifest()
        assert manifest.repo == "ArunMendu/mao-corpus-source"
        assert len(manifest.revision) == 40

    def test_the_shipped_pin_declares_the_documents_file(self) -> None:
        assert DOCUMENTS_FILE in corpus_manifest().paths


class TestResolutionGoesThroughThePin:
    def test_it_requests_the_pinned_revision_never_a_branch(self, pinned_corpus) -> None:
        manifest_path, fetcher, cache_root = pinned_corpus
        resolve_corpus_artifact(manifest_path=manifest_path, cache_root=cache_root, fetch=fetcher)
        assert fetcher.calls[0]["revision"] == REVISION

    def test_it_requests_the_declared_repo_and_type(self, pinned_corpus) -> None:
        manifest_path, fetcher, cache_root = pinned_corpus
        resolve_corpus_artifact(manifest_path=manifest_path, cache_root=cache_root, fetch=fetcher)
        assert fetcher.calls[0]["repo"] == "ArunMendu/mao-corpus-source"
        assert fetcher.calls[0]["repo_type"] == "dataset"

    def test_a_tampered_artifact_is_refused_before_a_single_row_is_read(
        self, pinned_corpus, tmp_path
    ) -> None:
        manifest_path, _fetcher, cache_root = pinned_corpus
        tampered = _write_parquet(
            tmp_path / "tampered" / DOCUMENTS_FILE,
            _rows((_document("PMC9999999", "an entirely different document"),)),
        )
        with pytest.raises(ArtifactIntegrityError):
            load_corpus_documents(
                manifest_path=manifest_path,
                cache_root=cache_root,
                fetch=_CopyingFetcher(tampered),
            )


class TestDocumentsComeBackWhole:
    def test_it_returns_one_corpus_document_per_row(self, pinned_corpus) -> None:
        manifest_path, fetcher, cache_root = pinned_corpus
        documents = load_corpus_documents(
            manifest_path=manifest_path, cache_root=cache_root, fetch=fetcher
        )
        assert [doc.pmcid for doc in documents] == ["PMC0000001", "PMC0000002"]

    def test_authors_come_back_as_a_tuple_not_a_list(self, pinned_corpus) -> None:
        """`CorpusDocument` is frozen; a list field would make it unhashable in fact."""
        manifest_path, fetcher, cache_root = pinned_corpus
        documents = load_corpus_documents(
            manifest_path=manifest_path, cache_root=cache_root, fetch=fetcher
        )
        assert documents[0].authors == ("Ada Lovelace", "Alan Turing")

    def test_provenance_survives_the_round_trip(self, pinned_corpus) -> None:
        manifest_path, fetcher, cache_root = pinned_corpus
        documents = load_corpus_documents(
            manifest_path=manifest_path, cache_root=cache_root, fetch=fetcher
        )
        assert documents[0].license_id == "CC-BY-4.0"
        assert documents[0].sha256 == content_hash(documents[0].text)


class TestRowsAreCheckedAgainstThemselves:
    """The artifact digest proves the file; this proves the rows inside it.

    Both matter downstream: C2 chunk ids are minted over ``doc_sha256``, and
    ``doc_char_count`` is the only span check `mao.rag.contracts` has.
    """

    def test_a_row_whose_content_hash_disagrees_is_refused(self, tmp_path) -> None:
        rows = _rows()
        rows[0]["sha256"] = "0" * 64
        path = _write_parquet(tmp_path / DOCUMENTS_FILE, rows)
        with pytest.raises(CorpusSourceError, match="content hash"):
            read_documents(path)

    def test_a_row_whose_char_count_disagrees_is_refused(self, tmp_path) -> None:
        rows = _rows()
        rows[0]["char_count"] = rows[0]["char_count"] + 1
        path = _write_parquet(tmp_path / DOCUMENTS_FILE, rows)
        with pytest.raises(CorpusSourceError, match="char_count"):
            read_documents(path)

    def test_verification_can_be_declined_explicitly(self, tmp_path) -> None:
        """Only by naming it — the default never skips the check."""
        rows = _rows()
        rows[0]["char_count"] = rows[0]["char_count"] + 1
        path = _write_parquet(tmp_path / DOCUMENTS_FILE, rows)
        assert len(read_documents(path, verify_rows=False)) == 2

    def test_a_missing_column_is_refused(self, tmp_path) -> None:
        rows = [{key: value for key, value in row.items() if key != "license_id"} for row in _rows()]
        path = _write_parquet(tmp_path / DOCUMENTS_FILE, rows)
        with pytest.raises(CorpusSourceError, match="license_id"):
            read_documents(path)

    def test_an_empty_parquet_is_refused_rather_than_returned(self, tmp_path) -> None:
        """The failure mode this whole module exists to prevent."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pylist(_rows()).slice(0, 0)
        path = tmp_path / DOCUMENTS_FILE
        pq.write_table(table, path)
        with pytest.raises(CorpusSourceError, match="no documents"):
            read_documents(path)

    def test_a_file_that_is_not_parquet_is_refused(self, tmp_path) -> None:
        path = tmp_path / DOCUMENTS_FILE
        path.write_bytes(b"not a parquet file at all")
        with pytest.raises(CorpusSourceError, match="parquet"):
            read_documents(path)


class TestPyarrowIsOptionalAndItsAbsenceIsLoud:
    """`pyarrow` lives in requirements-optional.txt. Missing it must not look like
    an empty corpus — that is the exact shape of a benchmark that measures nothing."""

    @pytest.fixture()
    def no_pyarrow(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "pyarrow", None)
        monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)

    def test_it_raises_rather_than_returning_an_empty_corpus(self, no_pyarrow, tmp_path) -> None:
        with pytest.raises(CorpusSourceError):
            read_documents(tmp_path / DOCUMENTS_FILE)

    def test_the_message_names_pyarrow_and_a_remedy(self, no_pyarrow, tmp_path) -> None:
        with pytest.raises(CorpusSourceError, match="(?s)pyarrow.*requirements-optional") as exc:
            read_documents(tmp_path / DOCUMENTS_FILE)
        assert "empty corpus" in str(exc.value)
