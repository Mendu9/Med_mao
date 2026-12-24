"""Build Corpus V1 — document-level, provenance-verified (P2-0 / A1+A2).

Inputs
    build/corpus_v1/provenance.json      authoritative NCBI metadata (A3)
    mao/data/source_registry.json        the R7 source registry: per document its
                                         id, source URL, sha256 and licence
    $MAO_PMC_TEXT_ROOT/<category>/*.txt  full-text sources, NOT in Git (R7)

R7 changed the second input. The text used to be read straight out of the Git
tree at ``mao/rag/data/pmc/``; it is no longer tracked, because 33 MB of source
corpus is not what Git is for (00_RULES "Repository Data and Artifact Rules",
``corpus_scaling_contract`` from V2). What replaced it is
:mod:`mao.corpus.registry`: the builder reads the text from a configured root and
**verifies every document's sha256 against the registry before using it**, so
removing Git's guarantee that these are the reviewed bytes did not remove the
guarantee itself.

Set ``MAO_PMC_TEXT_ROOT`` (or pass ``--text-root``) to a directory laid out as
``<category>/<PMCID>.txt``. There is no default: guessing a path would let an
absent corpus look like an empty one.

Outputs
    build/corpus_v1/documents.parquet    canonical document artifact
    build/corpus_v1/exclusions.json      every rejected document, with reason
    build/corpus_v1/corpus_manifest.json artifact manifest + checksums

The 42 legacy PDFs are excluded by construction: they are not PMC sources and
have no recoverable redistribution rights (P2-0 audit, decision A2).
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mao.corpus.build import build_corpus  # noqa: E402
from mao.corpus.provenance import DocumentProvenance  # noqa: E402
from mao.corpus.registry import (  # noqa: E402
    DEFAULT_TEXT_ROOT_ENV,
    SOURCE_REGISTRY_PATH,
    load_source_registry,
    resolve_source_texts,
    text_root,
)

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build" / "corpus_v1"

CORPUS_VERSION = "1.0.0"
#: Bumped by R7: the builder's input contract changed from "read the Git tree" to
#: "read a configured root and verify every document against the registry". A
#: corpus built by 1.0.0 and one built by 1.1.0 came from differently-guaranteed
#: inputs, and the manifest records which.
BUILDER_VERSION = "1.1.0"

logger = logging.getLogger("build_corpus_v1")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0] or None)
    parser.add_argument(
        "--text-root",
        default=None,
        help=f"root holding <category>/<PMCID>.txt (default: ${DEFAULT_TEXT_ROOT_ENV})",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    payload = json.loads((BUILD / "provenance.json").read_text(encoding="utf-8"))
    provenance = {
        pmcid: DocumentProvenance(
            pmcid=record["pmcid"],
            pmid=record["pmid"],
            doi=record["doi"],
            title=record["title"],
            journal=record["journal"],
            year=record["year"],
            authors=tuple(record["authors"]),
            license_url=record["license_url"],
            license_type=record["license_type"],
            license_content_type=record["license_content_type"],
            license_id=record["license_id"],
            copyright_statement=record["copyright_statement"],
            article_type=record["article_type"],
            is_retracted=record["is_retracted"],
        )
        for pmcid, record in payload["documents"].items()
    }
    logger.info("loaded provenance for %d documents", len(provenance))

    root = text_root(args.text_root)
    if root is None or not root.is_dir():
        logger.error(
            "no source text root. The PMC full text is no longer tracked in Git (R7); set "
            "%s or pass --text-root, laid out as <category>/<PMCID>.txt. Refusing to guess: "
            "a corpus built from an absent root would be empty and would not say so.",
            DEFAULT_TEXT_ROOT_ENV,
        )
        return 2

    registry = load_source_registry()
    # Every document is checked against its recorded digest here. A mismatch
    # raises rather than being skipped: text that is not the registered text is
    # not a smaller corpus, it is a different one.
    texts = resolve_source_texts(registry, root)
    logger.info(
        "verified %d/%d source documents against %s",
        len(texts), len(registry), SOURCE_REGISTRY_PATH.name,
    )

    def text_for(pmcid: str) -> str | None:
        return texts.get(pmcid)

    result = build_corpus(provenance, text_for=text_for)
    logger.info("admitted %d, excluded %d", result.admitted, len(result.excluded))

    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [dataclasses.asdict(doc) for doc in result.documents]
    for row in rows:
        row["authors"] = list(row["authors"])
    table = pa.Table.from_pylist(rows)

    BUILD.mkdir(parents=True, exist_ok=True)
    parquet_path = BUILD / "documents.parquet"
    pq.write_table(table, parquet_path, compression="zstd")

    (BUILD / "exclusions.json").write_text(
        json.dumps([dataclasses.asdict(e) for e in result.excluded], indent=2),
        encoding="utf-8",
    )

    by_license = collections.Counter(d.license_id for d in result.documents)
    by_reason = collections.Counter(e.reason for e in result.excluded)
    manifest = {
        "artifact_id": "mao-corpus-source",
        "corpus_version": CORPUS_VERSION,
        "builder_version": BUILDER_VERSION,
        "granularity": "document",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "provider": "NCBI PMC (efetch)",
            "id_list": "mao/data/pmc_manifest.json",
            "source_registry": "mao/data/source_registry.json",
            "registry_documents": len(registry),
            "text_root": str(root),
            "text_verified_against_registry": True,
        },
        "counts": {
            "candidates": len(provenance),
            "admitted": result.admitted,
            "excluded": len(result.excluded),
            "excluded_by_reason": dict(by_reason),
            "legacy_pdfs_excluded": 42,
        },
        "license_summary": dict(by_license),
        "totals": {
            "words": sum(d.word_count for d in result.documents),
            "chars": sum(d.char_count for d in result.documents),
        },
        "files": [
            {
                "path": "documents.parquet",
                "sha256": _sha256_file(parquet_path),
                "bytes": parquet_path.stat().st_size,
                "rows": result.admitted,
            }
        ],
        "policy": {
            "redistribution": "fail-closed; only positively identified permissive licenses admitted",
            "no_derivatives": "excluded — a chunked corpus is a derivative work",
            "retracted": "excluded — not admissible as clinical evidence",
        },
    }
    (BUILD / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    logger.info("wrote %s (%.1f MB)", parquet_path, parquet_path.stat().st_size / 1e6)
    logger.info("exclusions by reason: %s", dict(by_reason))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
