"""Materialize the pinned Corpus V1 artifact and derive the sparse corpus from it.

This is the explicit build/integration entry point R-18 requires. It is the ONLY
place in the system that is allowed to fetch the corpus, and it is invoked by a
human or a job — never by a query::

    python -m scripts.materialize_corpus --dry-run     # print the pin, fetch nothing
    python -m scripts.materialize_corpus               # resolve, verify, derive
    python -m scripts.materialize_corpus --verify      # re-check what is on disk

What it leaves behind is a *derived* artifact — ``mao/data/corpus_v1_sparse.json``
plus a ``.sha256.json`` descriptor recording the digest and the pinned revision
it came from. The retrieval path re-hashes that descriptor on every load and
refuses a mismatch; it never comes here. A corpus and an index derived from it
are separate artifacts (00_RULES.md), and this script is the boundary between
them.

Nothing it writes belongs in Git: it is generated, it is large, and the bytes
that are reviewable live in ``manifests/corpus.manifest.json`` instead.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from mao.artifacts import ArtifactManifest
from mao.artifacts.derived import (
    DerivedArtifactError,
    descriptor_path,
    verify_derived_artifact,
    write_descriptor,
)
from mao.corpus.source import (
    DOCUMENTS_FILE,
    CorpusSourceError,
    corpus_manifest,
    read_documents,
    resolve_corpus_artifact,
)
from mao.rag.retrieval.sparse_corpus import (
    SPARSE_CORPUS_PATH,
    build_sparse_corpus,
    write_sparse_corpus,
)

logger = logging.getLogger("materialize_corpus")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0] or None)
    parser.add_argument(
        "--manifest",
        default=None,
        help="corpus manifest to pin against (default: manifests/corpus.manifest.json)",
    )
    parser.add_argument(
        "--cache-root",
        default=None,
        help="where to materialize the artifact (default: MAO_ARTIFACT_CACHE / HF_HOME / ~)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help=f"where to write the derived sparse corpus (default: {SPARSE_CORPUS_PATH})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the pin and exit without fetching or writing anything",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="re-verify the derived artifact already on disk and exit",
    )
    return parser.parse_args(argv)


def _report_the_pin(manifest: ArtifactManifest) -> None:
    """State exactly what is about to be trusted, before anything is fetched."""
    logger.info("artifact_id : %s", manifest.artifact_id)
    logger.info("repo        : %s (%s)", manifest.repo, manifest.repo_type)
    logger.info("revision    : %s", manifest.revision)
    for entry in manifest.files:
        logger.info(
            "file        : %s sha256=%s bytes=%d%s",
            entry.path,
            entry.sha256,
            entry.size_bytes,
            f" rows={entry.rows}" if entry.rows is not None else "",
        )


def _verify_only(out: Path) -> int:
    if not descriptor_path(out).is_file():
        logger.error("nothing built at %s — run this script without --verify first", out)
        return 1
    try:
        verified = verify_derived_artifact(out)
    except DerivedArtifactError as exc:
        # A non-zero exit, not a traceback: this is what a CI job reads.
        logger.error("%s", exc)
        return 1
    logger.info(
        "verified %s: sha256 %s (%d bytes), derived from %s@%s at %s",
        out,
        verified.sha256,
        verified.size_bytes,
        verified.source_repo,
        verified.source_revision,
        verified.built_utc,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    out = Path(args.out) if args.out else SPARSE_CORPUS_PATH

    manifest = corpus_manifest(args.manifest)
    _report_the_pin(manifest)

    if args.verify:
        return _verify_only(out)
    if args.dry_run:
        logger.info("--dry-run: nothing fetched, nothing written")
        return 0

    try:
        resolved = resolve_corpus_artifact(manifest_path=args.manifest, cache_root=args.cache_root)
        documents = read_documents(resolved.file(DOCUMENTS_FILE))
    except CorpusSourceError as exc:
        logger.error("%s", exc)
        return 1

    payload = build_sparse_corpus(documents, corpus_revision=manifest.revision)
    written = write_sparse_corpus(payload, out)
    derived = write_descriptor(written, source=manifest)

    logger.info(
        "derived %d documents into %s (sha256 %s, %d bytes) from %s@%s",
        len(documents),
        written,
        derived.sha256,
        derived.size_bytes,
        manifest.repo,
        manifest.revision,
    )
    logger.info("descriptor: %s", descriptor_path(written))
    logger.info("the query path will now verify this artifact; it will never fetch it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
