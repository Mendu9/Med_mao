"""Regenerate the C6 index manifests from the artifacts actually on disk.

``manifests/corpus.manifest.json`` pins somebody else's bytes. These four pin
what we build from it — the chunk set, the sparse corpus, the vector index and
the entity graph — and the audit's C6 finding is that none of them existed.

**Build-time only.** This reads local artifacts and writes small JSON files into
Git. It fetches nothing; ``python -m scripts.materialize_corpus`` is what
produces the sparse corpus this reads, and ingestion is what produces the graph
and the vector collection.

    python -m scripts.write_index_manifests            # rewrite all four
    python -m scripts.write_index_manifests --check    # verify, change nothing

``--check`` is the mode CI wants: it regenerates in memory and reports any
manifest that no longer describes what is on disk, without touching the tree.

Two of the four cannot be reproduced from the pinned corpus and say so in the
file itself, because a manifest that overclaims is worse than no manifest:

* the **vector** index is a mutable server collection;
* the **entity graph** is accreted — four ingesters ``load_graph()`` then
  ``save_graph()``, so its bytes depend on the order runs happened in.

For those the checksum is a point-in-time observation and the manifest's
``not_reproducible_because`` says why. What still bites for them is the declared
identity (dimension, distance, edge types, chunker, corpus revision), which does
not drift with accretion.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mao.artifacts.index_manifest import (
    CONTENT_DIGEST,
    INDEX_MANIFEST_SCHEMA,
    POINT_IN_TIME,
    digest_of_items,
    parse_index_manifest,
)
from mao.artifacts.manifest import load_manifest, sha256_file
from mao.corpus.source import CORPUS_MANIFEST_PATH, DOCUMENTS_FILE
from mao.rag.graph_builder import GRAPH_PATH
from mao.rag.retrieval.sparse_corpus import SPARSE_CORPUS_PATH

logger = logging.getLogger("write_index_manifests")

REPO = Path(__file__).resolve().parents[1]
MANIFEST_DIR = REPO / "manifests"
#: NeuML/pubmedbert-base-embeddings at the revision the served vectors came from (R-49).
PINNED_EMBEDDING_REVISION = "b79526d6ef3645e0df4530322e266f24c829f5ef"

#: filename under ``manifests/`` for each index kind.
MANIFEST_FILES: dict[str, str] = {
    "chunk": "chunk.manifest.json",
    "sparse": "sparse.manifest.json",
    "vector": "index.manifest.json",
    "graph": "graph.manifest.json",
}


def _source_block() -> dict[str, Any]:
    """The corpus pin, read from the manifest that already pins it."""
    corpus = load_manifest(CORPUS_MANIFEST_PATH)
    documents = next(f for f in corpus.files if f.path == DOCUMENTS_FILE)
    return {
        "artifact_id": corpus.artifact_id,
        "repo": corpus.repo,
        "revision": corpus.revision,
        "file": documents.path,
        "sha256": documents.sha256,
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sparse_payload() -> dict[str, Any]:
    if not SPARSE_CORPUS_PATH.is_file():
        raise SystemExit(
            f"{SPARSE_CORPUS_PATH} has not been built. Run "
            "`python -m scripts.materialize_corpus` first; these manifests describe "
            "artifacts and cannot be written from nothing."
        )
    return json.loads(SPARSE_CORPUS_PATH.read_text(encoding="utf-8"))


def build_manifests(observed_utc: str | None = None) -> dict[str, dict[str, Any]]:
    """The four manifests, derived from the artifacts on disk."""
    stamp = observed_utc or _now()
    source = _source_block()
    payload = _sparse_payload()
    chunker_id = str(payload["chunker_id"])
    sparse_sha, sparse_bytes = sha256_file(SPARSE_CORPUS_PATH)

    chunk = {
        "manifest_id": "mao-chunk-v1",
        "schema": INDEX_MANIFEST_SCHEMA,
        "index_kind": "chunk",
        "chunker_id": chunker_id,
        "source": source,
        "build_parameters": {
            # Corpus V1 is document-granular and the sparse leg chunks it whole,
            # so one chunk is one document and the span is the document.
            "granularity": "whole-document",
            "span_source": "doc_char_count",
        },
        "output": {
            "kind": "derivation",
            "name": "chunk_ids",
            "integrity": CONTENT_DIGEST,
            "sha256": digest_of_items(payload["chunk_ids"]),
            "items": len(payload["chunk_ids"]),
            "observed_utc": stamp,
        },
        "notes": (
            "The chunk set has no file of its own: chunk ids are minted into the sparse "
            "corpus. Describing the artifact that exists is better than inventing a second "
            "file to have something to point at, so this pins the canonical digest of the "
            "sorted chunk ids, which the loader re-derives on every load."
        ),
    }

    sparse = {
        "manifest_id": "mao-sparse-v1",
        "schema": INDEX_MANIFEST_SCHEMA,
        "index_kind": "sparse",
        "chunker_id": chunker_id,
        "source": source,
        "build_parameters": {
            # rank_bm25.BM25Okapi defaults, and the tokenizer the sparse leg
            # actually applies (mao/rag/retrieval/sparse.py: text.lower().split()).
            "k1": 1.5,
            "b": 0.75,
            "tokenizer_id": "lowercase-whitespace@1.0.0",
            "implementation": "rank_bm25.BM25Okapi",
        },
        "output": {
            "kind": "file",
            "name": SPARSE_CORPUS_PATH.name,
            "integrity": CONTENT_DIGEST,
            "sha256": sparse_sha,
            "bytes": sparse_bytes,
            "items": len(payload["corpus"]),
            "observed_utc": stamp,
        },
        "notes": (
            "The BM25 index itself is rebuilt in process on every start (audit C6), so the "
            "artifact that can be pinned is the derived corpus it is built from. Given the "
            "corpus and these parameters the index is a pure function of them."
        ),
    }

    vector = {
        "manifest_id": "mao-vector-v1",
        "schema": INDEX_MANIFEST_SCHEMA,
        "index_kind": "vector",
        "chunker_id": chunker_id,
        "source": source,
        "model": {
            "model_id": "NeuML/pubmedbert-base-embeddings",
            # R-49 (Wave 5 W50): the exact revision the served vectors were produced
            # with — verified by re-embedding a seeded sample of the served
            # collection (cosine >= 0.99999999999, 200/200) — and the one
            # mao.rag.embedder.get_embedding_model now loads. Not part of the output
            # digest below, so pinning it does not move combined_manifest_checksum.
            "revision": PINNED_EMBEDDING_REVISION,
            "dimension": 768,
            "normalization": "cosine-normalised",
        },
        "build_parameters": {
            "distance": "cosine",
            "collection_schema": "chunk_id:str, text:str, doc_id:str, source:str",
        },
        "output": {
            "kind": "collection",
            "name": "<resolved by mao.rag.vector_store.collection_name>",
            "integrity": POINT_IN_TIME,
            "sha256": digest_of_items(
                ["mao-vector-v1", chunker_id, source["revision"], "cosine", "768"]
            ),
            "observed_utc": stamp,
            "not_reproducible_because": (
                "the vector index is a live Qdrant/Chroma collection — mutable server state, "
                "not a file. Its contents are whatever the server currently holds, so no "
                "checksum over it is a guarantee. The collection NAME is deliberately not "
                "pinned either: mao.rag.vector_store.collection_name() owns that mapping and "
                "audit 7.1 adds a per-worktree suffix to it. What this manifest still refuses "
                "is a collection whose dimension or distance disagrees with the model above."
            ),
        },
        "notes": (
            "The sha256 is a digest of the declared identity, recorded so two manifests "
            "describing different vector spaces are distinguishable. It is explicitly NOT a "
            "digest of the collection's contents, which cannot be taken."
        ),
    }

    graph_sha, graph_bytes = sha256_file(GRAPH_PATH) if GRAPH_PATH.is_file() else ("0" * 64, 0)
    graph = {
        "manifest_id": "mao-graph-v1",
        "schema": INDEX_MANIFEST_SCHEMA,
        "index_kind": "graph",
        "chunker_id": chunker_id,
        "source": source,
        "build_parameters": {
            "edge_types": ["co-occurrence", "kg"],
            # mao/rag/graph_builder.py:469 clamps expansion to 3 hops.
            "max_hops": 3,
            "serialization": "networkx.node_link_data(edges='edges')",
        },
        "output": {
            "kind": "file",
            "name": GRAPH_PATH.name,
            "integrity": POINT_IN_TIME,
            "sha256": graph_sha,
            "bytes": graph_bytes,
            "observed_utc": stamp,
            "not_reproducible_because": (
                "the entity graph is accreted, not derived: ingest_alzheimers, ingest_pubmed, "
                "ingest_wikipedia and ingest_knowledge_bases each load_graph() and then "
                "save_graph(), so the bytes depend on which ingesters ran and in what order. "
                "It is also not a function of the pinned corpus alone — kg_loader merges "
                "PrimeKG and AlzKB. Until an explicit build step derives it deterministically "
                "this checksum records one observation. What is still refused is a graph whose "
                "edge types or serialization disagree with the declaration above."
            ),
        },
        "notes": (
            "Making this reproducible means giving the graph a single build entry point, the "
            "way scripts/materialize_corpus.py gave the sparse corpus one. That is a change to "
            "the ingestion architecture and is recorded rather than taken here."
        ),
    }

    return {"chunk": chunk, "sparse": sparse, "vector": vector, "graph": graph}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0] or None)
    parser.add_argument(
        "--check",
        action="store_true",
        help="report manifests that no longer describe what is on disk; write nothing",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    built = build_manifests()
    drifted: list[str] = []
    for kind, payload in built.items():
        parse_index_manifest(payload)  # never write something that will not parse
        target = MANIFEST_DIR / MANIFEST_FILES[kind]
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"

        if args.check:
            current = target.read_text(encoding="utf-8") if target.is_file() else ""
            # observed_utc moves on every run by design; compare everything else.
            if _without_stamp(text) != _without_stamp(current):
                drifted.append(target.name)
                logger.error("%s no longer describes what is on disk", target.name)
            else:
                logger.info("%s is current", target.name)
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        logger.info("wrote %s", target)

    if drifted:
        logger.error("drifted: %s — re-run without --check to update", ", ".join(drifted))
        return 1
    return 0


def _without_stamp(text: str) -> str:
    """The manifest with its ``observed_utc`` lines removed, for comparison."""
    return "\n".join(line for line in text.splitlines() if '"observed_utc"' not in line)


if __name__ == "__main__":  # pragma: no cover - entry point
    sys.exit(main())
