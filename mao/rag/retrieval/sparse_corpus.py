"""
mao/rag/retrieval/sparse_corpus.py
----------------------------------
The sparse leg's corpus, derived from the pinned Corpus V1 artifact.

Two halves live here because they have to agree on one on-disk format, and R-18
is the reason they are halves rather than one function:

* :func:`build_sparse_corpus` runs at **build** time. It turns verified
  :class:`~mao.corpus.build.CorpusDocument` records — which
  :mod:`mao.corpus.source` obtained through the pin — into the JSON payload the
  BM25 loader already knows how to read.
* :func:`load_verified_sparse_corpus` runs at **query** time. It verifies the
  derived file's checksum and hands back the payload, or refuses. It cannot
  fetch: nothing it imports can reach a network, and the module that can
  (:mod:`mao.corpus.source`) is not in its import closure.

Granularity is document-level, not chunk-level, and that is deliberate rather
than provisional. Corpus V1 *is* document-level (``mao/corpus/__init__``), and
chunking belongs to the vector write path (Task 4) and the index manifests
(Task 7). Each entry is therefore one whole document under the explicit
``whole-document`` chunker id, with a span covering the document exactly. The
ids are real C2 ids from :mod:`mao.rag.contracts`, minted with the document's
own ``char_count``, so nothing here declines the span check.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from mao.artifacts.derived import DerivedArtifactError, has_descriptor, read_verified_bytes
from mao.artifacts.index_manifest import (
    IndexIntegrityError,
    IndexManifest,
    shipped_index_manifest,
    verify_declared_identity,
    verify_derivation_output,
    verify_file_output,
)
from mao.core.config import cfg
from mao.rag.contracts import ChunkerId, chunk_id_for

if TYPE_CHECKING:  # build-time only; the query path never imports mao.corpus
    from mao.corpus.build import CorpusDocument

logger = logging.getLogger(__name__)

#: Where the build step leaves the derived sparse corpus, beside its
#: ``.sha256.json`` descriptor. Deliberately NOT ``bm25_corpus.json``: that path
#: is written by the ingestion path, which Task 4 owns, and one file with two
#: writers is how a verified artifact stops being verifiable.
SPARSE_CORPUS_PATH: Path = cfg.data_dir / "corpus_v1_sparse.json"

#: One entry per document, spanning the whole document. Named, versioned and
#: pinned into every chunk id so a later chunk-level artifact cannot be confused
#: with this one.
SPARSE_CHUNKER_ID: ChunkerId = ChunkerId.of("whole-document", "1.0.0")

#: Recorded in the payload so a reader can tell what wrote it. Task 7's C6
#: sparse manifest supersedes this.
SPARSE_CORPUS_SCHEMA = "mao.rag.retrieval.sparse_corpus/0.1.0"


class SparseCorpusError(DerivedArtifactError):
    """The derived sparse corpus is unusable.

    Deliberately in the artifact-error family rather than a bare ``ValueError``:
    the loader that catches this is on the query path and must catch exactly the
    "this derived artifact cannot be trusted" case, not every value problem that
    happens to pass through.
    """

def _entry_metadata(document: "CorpusDocument") -> dict[str, Any]:
    """``source`` is what ``_bm25_search`` surfaces; the rest join a hit back to
    the pinned corpus row it came from."""
    return {
        "doc_id": document.pmcid,
        "source": document.pmc_url or document.pmcid,
        "title": document.title,
        "journal": document.journal,
        "year": document.year,
        "license_id": document.license_id,
        "doc_sha256": document.sha256,
        "chunker_id": SPARSE_CHUNKER_ID.encode(),
    }


def build_sparse_corpus(
    documents: Sequence["CorpusDocument"], *, corpus_revision: str
) -> dict[str, Any]:
    """Derive the sparse-corpus payload from verified Corpus V1 documents.

    **Build-time only.** ``corpus_revision`` is the pinned revision the documents
    came from; it is recorded in the payload so a corpus on disk can be traced to
    a pin without opening the descriptor beside it.
    """
    if not documents:
        raise ValueError(
            "refusing to build a sparse corpus from zero documents — an empty index "
            "that loads cleanly is indistinguishable from a working one at query time"
        )

    corpus: list[str] = []
    chunk_ids: list[str] = []
    metadata: list[dict[str, Any]] = []

    for document in documents:
        if not document.text:
            raise ValueError(
                f"{document.pmcid} has no text; Corpus V1 admits no empty document"
            )
        corpus.append(document.text)
        chunk_ids.append(
            chunk_id_for(
                document.sha256,
                SPARSE_CHUNKER_ID,
                (0, document.char_count),
                doc_char_count=document.char_count,
            )
        )
        metadata.append(_entry_metadata(document))

    logger.info(
        "derived sparse corpus: %d documents at %s from revision %s",
        len(corpus),
        SPARSE_CHUNKER_ID.encode(),
        corpus_revision,
    )
    return {
        "schema": SPARSE_CORPUS_SCHEMA,
        "chunker_id": SPARSE_CHUNKER_ID.encode(),
        "corpus_revision": corpus_revision,
        "corpus": corpus,
        "chunk_ids": chunk_ids,
        "metadata": metadata,
    }


def write_sparse_corpus(payload: dict[str, Any], path: str | Path | None = None) -> Path:
    """Write the derived payload to disk. **Build-time only.**

    The caller records the descriptor afterwards, through
    :func:`mao.artifacts.derived.write_descriptor`, because only the caller knows
    which pinned manifest the payload came from.
    """
    location = Path(SPARSE_CORPUS_PATH if path is None else path)
    location.parent.mkdir(parents=True, exist_ok=True)
    location.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    logger.info("wrote derived sparse corpus: %s (%d bytes)", location, location.stat().st_size)
    return location


def _validate_payload(payload: Any, location: Path) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SparseCorpusError(f"{location}: sparse corpus must be a JSON object")
    corpus = payload.get("corpus")
    chunk_ids = payload.get("chunk_ids")
    if not isinstance(corpus, list) or not isinstance(chunk_ids, list):
        raise SparseCorpusError(f"{location}: sparse corpus needs list 'corpus' and 'chunk_ids'")
    metadata = payload.get("metadata", [{} for _ in corpus])
    if not isinstance(metadata, list):
        raise SparseCorpusError(f"{location}: sparse corpus 'metadata' must be a list")
    if len(corpus) != len(chunk_ids) or len(metadata) != len(corpus):
        raise SparseCorpusError(
            f"{location}: sparse corpus is ragged — {len(corpus)} texts, "
            f"{len(chunk_ids)} ids, {len(metadata)} metadata entries. A BM25 hit would "
            "carry another document's provenance."
        )
    if not corpus:
        raise SparseCorpusError(
            f"{location}: sparse corpus is empty; refusing to load it as an index"
        )
    return payload


def is_shipped_sparse_corpus(location: Path) -> bool:
    """Is ``location`` the artifact ``manifests/sparse.manifest.json`` describes?

    Identity of the artifact, not identity of the call: a caller that names the
    shipped path is loading the shipped artifact and must be judged against the
    shipped manifests, whether it passed the path or let the default supply it.
    Only a corpus at some OTHER location is a different artifact these manifests
    do not describe.
    """
    try:
        return location.resolve() == Path(SPARSE_CORPUS_PATH).resolve()
    except OSError:  # an unresolvable path is certainly not the shipped one
        return False


def verify_against_index_manifests(
    payload: dict[str, Any],
    location: Path,
    *,
    sparse: IndexManifest | None = None,
    chunk: IndexManifest | None = None,
) -> None:
    """Refuse a sparse corpus that is not the one ``manifests/`` describes (C6).

    The ``.sha256.json`` descriptor beside the file already proves the bytes are
    the bytes the *build* recorded. That is integrity, not identity: it says
    nothing about which corpus revision or which chunker produced them, so a
    corpus built from a superseded pin verifies perfectly and silently. The
    manifests close that gap — this is what makes ``sparse.manifest.json`` and
    ``chunk.manifest.json`` contracts rather than documentation.

    Scope is decided by the CALLER, which applies these manifests only to the
    artifact they describe. Once here, a payload declaring some other
    ``corpus_revision`` is a mismatch, not a different artifact: "built from a
    superseded pin" is the exact failure this module's docstring names, and a
    mismatch that is merely logged is not a refusal. It is raised, consistently
    with the graph and vector consumers.
    """
    sparse_manifest = shipped_index_manifest("sparse") if sparse is None else sparse
    chunk_manifest = shipped_index_manifest("chunk") if chunk is None else chunk

    revision = payload.get("corpus_revision")
    if revision != sparse_manifest.source.revision:
        raise IndexIntegrityError(
            f"{location.name} declares corpus_revision {revision!r}, which is not the "
            f"revision {sparse_manifest.manifest_id} pins "
            f"({sparse_manifest.source.revision}). A corpus built from a superseded pin "
            "would make every measurement taken against it attributable to the wrong "
            "corpus, so it is refused rather than loaded."
        )

    observed = {
        "chunker_id": payload.get("chunker_id"),
        "corpus_revision": revision,
    }
    verify_declared_identity(sparse_manifest, observed)
    verify_declared_identity(chunk_manifest, observed)
    verify_derivation_output(chunk_manifest, payload.get("chunk_ids") or [])
    verify_file_output(sparse_manifest, location)

    logger.info(
        "%s verified against %s and %s: %s @ %s",
        location.name,
        sparse_manifest.manifest_id,
        chunk_manifest.manifest_id,
        sparse_manifest.chunker_id,
        sparse_manifest.source.revision,
    )


def load_verified_sparse_corpus(path: str | Path | None = None) -> dict[str, Any] | None:
    """Return the derived sparse corpus if it verifies, ``None`` if none was built.

    **Query-path safe.** Nothing here fetches. ``None`` means no build step has
    run, which is the fresh-clone state and degrades to dense-only retrieval.
    Anything else — a checksum mismatch, a half-written file, a ragged payload —
    raises :class:`~mao.artifacts.derived.DerivedArtifactError` (or a
    :class:`SparseCorpusError` subclass of it), because a corpus that is not the
    corpus the build recorded would make every measurement taken against it
    unattributable.

    When the location IS the shipped artifact, the C6 sparse and chunk manifests
    are applied too, and a corpus they do not describe raises
    :class:`~mao.artifacts.index_manifest.IndexManifestError`. Callers on the
    query path must catch both families to degrade rather than crash.
    """
    location = Path(SPARSE_CORPUS_PATH if path is None else path)
    if not has_descriptor(location):
        return None

    # F4: read ONCE and verify the bytes we are holding, rather than checksumming
    # the path and then opening it again. The old order left a window in which the
    # file could be replaced between the check and the use, so the bytes verified
    # were not provably the bytes parsed. Holding the whole artifact in memory
    # costs nothing here — BM25 materializes the entire corpus regardless.
    data, verified = read_verified_bytes(location)
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SparseCorpusError(f"{location}: sparse corpus is not readable JSON: {exc}") from exc

    validated = _validate_payload(payload, location)
    if is_shipped_sparse_corpus(location):
        # C6: integrity is not identity. The descriptor proved these are the bytes
        # the build wrote; this proves the build was the one the manifests
        # describe. Scoped to the SHIPPED artifact, because that is the one the
        # shipped manifests describe — a corpus somewhere else is a different
        # artifact, and judging it against this pin would be judging it against
        # the wrong one.
        #
        # The scope is decided by WHICH ARTIFACT this is, never by whether the
        # caller happened to pass an argument. The production caller
        # (`mao/rag/retrieval/sparse.py`) passes the shipped path explicitly, so
        # an `if path is None` gate put the whole C6 check on a branch only tests
        # reached — a manifest verified on no production path is documentation,
        # not a contract.
        verify_against_index_manifests(validated, location)
    logger.info(
        "verified derived sparse corpus: %d documents, sha256 %s, from %s@%s",
        len(validated["corpus"]),
        verified.sha256,
        verified.source_repo,
        verified.source_revision,
    )
    return validated


__all__ = [
    "SPARSE_CHUNKER_ID",
    "SPARSE_CORPUS_PATH",
    "SPARSE_CORPUS_SCHEMA",
    "SparseCorpusError",
    "build_sparse_corpus",
    "is_shipped_sparse_corpus",
    "verify_against_index_manifests",
    "load_verified_sparse_corpus",
    "write_sparse_corpus",
]
