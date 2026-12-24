"""Corpus V1, read through its pin.

This is the module whose absence was audit blocker B2. ``mao.artifacts`` had a
resolver that verified an immutable revision and a SHA-256 per file, and no
production consumer at all — so "reproducible" named nothing, and every
benchmark measured whatever happened to be on disk. Reading Corpus V1 now goes
through ``manifests/corpus.manifest.json`` or it does not happen.

It lives in ``mao/corpus/`` because that package's own ``__init__`` says it owns
the *document-level* corpus, and a ``documents.parquet`` row is exactly one
document. Chunking, embedding and index construction are downstream by that same
docstring, so the sparse corpus derived from these records lives with the
retrieval leg that reads it (:mod:`mao.rag.retrieval.sparse_corpus`), not here.

**Build-time only — R-18.** :func:`resolve_corpus_artifact` can reach the
network, so nothing on a query path may call it. The query path verifies a
*local derived* artifact instead, through :mod:`mao.artifacts.derived`, and has
no import route to this module. That is asserted, not assumed:
``tests/rag/test_query_path_cannot_fetch.py``.

``pyarrow`` is an optional dependency (``requirements-optional.txt``). Without
it the corpus cannot be read, and that is raised rather than degraded to an
empty result: an empty corpus that looks like a working one is precisely how a
benchmark measures nothing and reports it as a result.
"""
from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from mao.artifacts import ArtifactError, ArtifactManifest, ResolvedArtifact, load_manifest, resolve
from mao.artifacts.resolve import Fetcher
from mao.corpus.build import CorpusDocument, content_hash

logger = logging.getLogger(__name__)

#: The pin that decides which bytes are legitimate. In Git; small; reviewable.
CORPUS_MANIFEST_PATH: Path = (
    Path(__file__).resolve().parents[2] / "manifests" / "corpus.manifest.json"
)

#: The one file in the artifact that carries the documents themselves.
DOCUMENTS_FILE = "documents.parquet"

#: Field order of :class:`~mao.corpus.build.CorpusDocument`, which is also the
#: column set ``scripts/build_corpus_v1.py`` writes into the parquet.
_FIELDS: tuple[str, ...] = tuple(field.name for field in dataclasses.fields(CorpusDocument))


class CorpusSourceError(ArtifactError):
    """Corpus V1 could not be read. Never substitute an empty corpus for this."""


def _import_parquet_reader() -> Any:
    """Return ``pyarrow.parquet``, or explain loudly why the corpus is unreadable."""
    try:
        # pyarrow ships no py.typed marker; the ignore keeps this optional
        # dependency from adding a new error to the frozen mypy baseline.
        import pyarrow.parquet as pq  # type: ignore[import-untyped]
    except ImportError as exc:
        raise CorpusSourceError(
            f"{DOCUMENTS_FILE} cannot be read: pyarrow is not installed. It is an "
            "optional dependency (requirements-optional.txt) and reading Corpus V1 "
            "requires it. This is refused rather than degraded to an empty corpus on "
            "purpose — an empty corpus that looks like a working one is how a benchmark "
            "measures nothing and reports it as a result. "
            "Remedy: pip install -r requirements-optional.txt"
        ) from exc
    return pq


def corpus_manifest(manifest_path: str | Path | None = None) -> ArtifactManifest:
    """Load and validate the corpus pin without materializing anything."""
    return load_manifest(CORPUS_MANIFEST_PATH if manifest_path is None else manifest_path)


def _log_the_pin(manifest: ArtifactManifest) -> None:
    """State exactly what is being trusted, before anything is trusted."""
    logger.info(
        "corpus pin: %s from %s@%s (%s)",
        manifest.artifact_id,
        manifest.repo,
        manifest.revision,
        manifest.repo_type,
    )
    for entry in manifest.files:
        logger.info(
            "  pinned %s sha256=%s bytes=%d%s",
            entry.path,
            entry.sha256,
            entry.size_bytes,
            f" rows={entry.rows}" if entry.rows is not None else "",
        )


def resolve_corpus_artifact(
    *,
    manifest_path: str | Path | None = None,
    cache_root: str | Path | None = None,
    fetch: Fetcher | None = None,
) -> ResolvedArtifact:
    """Materialize the pinned corpus and verify every file. **Build-time only.**

    ``fetch`` and ``cache_root`` are injectable so the verification path can be
    exercised without a network, exactly as ``tests/artifacts/test_resolve.py``
    does. A query path must not call this at all — see R-18 and the module
    docstring.
    """
    manifest = corpus_manifest(manifest_path)
    _log_the_pin(manifest)
    return resolve(manifest, cache_root=cache_root, fetch=fetch)


def _document_from_row(row: Mapping[str, Any], index: int) -> CorpusDocument:
    missing = [name for name in _FIELDS if name not in row]
    if missing:
        raise CorpusSourceError(
            f"{DOCUMENTS_FILE} row {index} is missing column(s) {missing}; "
            f"Corpus V1 rows carry {list(_FIELDS)}"
        )

    authors = row["authors"]
    values: dict[str, Any] = {name: row[name] for name in _FIELDS}
    values["authors"] = tuple(authors or ())
    return CorpusDocument(**values)


def _verify_document(document: CorpusDocument, index: int) -> None:
    """Re-derive C1's content hash and length, and refuse a row that disagrees.

    The artifact's own SHA-256 already proves the parquet is the reviewed file.
    This proves the *rows* are internally consistent — that ``sha256`` really is
    the hash of the ``text`` beside it, and that ``char_count`` really is its
    length. Both are load-bearing downstream: C2 chunk ids are minted over
    ``doc_sha256``, and ``doc_char_count`` is the only span check there is.
    """
    actual_hash = content_hash(document.text)
    if actual_hash != document.sha256:
        raise CorpusSourceError(
            f"{DOCUMENTS_FILE} row {index} ({document.pmcid}): recorded sha256 "
            f"{document.sha256} is not the content hash of its text ({actual_hash}). "
            "The row has been rewritten since it was built; refusing to use it."
        )
    if document.char_count != len(document.text):
        raise CorpusSourceError(
            f"{DOCUMENTS_FILE} row {index} ({document.pmcid}): recorded char_count "
            f"{document.char_count} is not the length of its text ({len(document.text)}). "
            "C2 spans are validated against this number; refusing to use it."
        )


def read_documents(
    parquet_path: str | Path, *, verify_rows: bool = True
) -> tuple[CorpusDocument, ...]:
    """Read a verified ``documents.parquet`` into :class:`CorpusDocument` records.

    ``verify_rows`` re-derives each row's content hash and length. It is on by
    default and costs one pass over the text; turn it off only where the caller
    has already done the same check.
    """
    pq = _import_parquet_reader()
    location = Path(parquet_path)
    try:
        table = pq.read_table(location)
    except Exception as exc:  # noqa: BLE001 — pyarrow raises a wide family here
        raise CorpusSourceError(f"{location} could not be read as parquet: {exc}") from exc

    rows: Sequence[Mapping[str, Any]] = table.to_pylist()
    documents: list[CorpusDocument] = []
    for index, row in enumerate(rows):
        document = _document_from_row(row, index)
        if verify_rows:
            _verify_document(document, index)
        documents.append(document)

    if not documents:
        raise CorpusSourceError(
            f"{location} contains no documents. An empty corpus is never a valid "
            "Corpus V1 result; the pinned artifact declares 584 rows."
        )

    logger.info("read %d Corpus V1 documents from %s", len(documents), location)
    return tuple(documents)


def load_corpus_documents(
    *,
    manifest_path: str | Path | None = None,
    cache_root: str | Path | None = None,
    fetch: Fetcher | None = None,
    verify_rows: bool = True,
) -> tuple[CorpusDocument, ...]:
    """Resolve the pinned corpus and return its documents. **Build-time only.**"""
    resolved = resolve_corpus_artifact(
        manifest_path=manifest_path, cache_root=cache_root, fetch=fetch
    )
    return read_documents(resolved.file(DOCUMENTS_FILE), verify_rows=verify_rows)
