"""
mao/data/mirror_to_qdrant.py
-----------------------------
A ONE-WAY MIGRATION for pre-existing ChromaDB data. **Not** a synchronisation
step, and **not** on the steady-state path.

Read this before wiring it into anything (standing ruling R-5)
--------------------------------------------------------------
Audit blocker B4 was "the write path and the read path are different
databases": all ingestion wrote ChromaDB while ``cfg.vector_backend`` defaulted
to Qdrant, and this module was the bridge between them — with zero importers and
zero tests. The fix chosen was **not** to automate this bridge. Ingestion now
writes the CONFIGURED backend directly, through
:func:`mao.rag.vector_store.write_chunks`.

This module is retained for exactly one job: moving a Chroma collection that was
populated *before* that change into Qdrant, once, on an operator's explicit
command. Nothing imports it and nothing should. Calling it on a schedule, or
from an ingestion run, re-creates B4 — two databases and a step that has to keep
them equal — which is the defect, not the fix.

It shares :func:`mao.rag.vector_store.point_id_for`,
:func:`mao.rag.vector_store.ensure_qdrant_collection` and the ``PAYLOAD_*`` key
contract with the steady-state writer, so a migrated chunk and a freshly
ingested chunk land on the *same* point with the *same* payload keys instead of
duplicating each other.

No re-embedding — reads the raw float vectors already stored in ChromaDB and
uploads them directly to Qdrant.

Usage:
    python -m mao.data.mirror_to_qdrant
    python -m mao.data.mirror_to_qdrant --batch-size 200   # slower but safer
    python -m mao.data.mirror_to_qdrant --dry-run          # count only, no upload

Requirements:
    pip install qdrant-client
"""
from __future__ import annotations

import argparse
import logging
import time
from typing import Any

from mao.rag.vector_store import (
    CHROMADB,
    PAYLOAD_CHUNK_ID,
    PAYLOAD_DOC_ID,
    PAYLOAD_SOURCE,
    PAYLOAD_TEXT,
    QDRANT,
    collection_name,
    ensure_qdrant_collection,
    point_id_for,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_DEFAULT_BATCH = 500


def _get_chroma_collection():
    import chromadb
    from chromadb.config import Settings
    from mao.core.config import cfg

    name = collection_name(CHROMADB)
    client = chromadb.HttpClient(
        host=cfg.chroma_host,
        port=cfg.chroma_port,
        settings=Settings(anonymized_telemetry=False),
    )
    col = client.get_collection(name)
    logger.info("ChromaDB '%s': %d documents", name, col.count())
    return col


def _get_qdrant_client():
    from qdrant_client import QdrantClient
    from mao.core.config import cfg

    if not cfg.qdrant_url:
        raise ValueError("QDRANT_CLUSTER_ENDPOINT not set in .env")
    if not cfg.qdrant_api_key:
        raise ValueError("QDRANT_API_KEY not set in .env")

    client = QdrantClient(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key)
    logger.info("Qdrant connected: %s", cfg.qdrant_url)
    return client


def _chroma_id_to_qdrant_id(chroma_id: str) -> int:
    """Hash a ChromaDB string ID into a 63-bit positive integer for Qdrant.

    Delegates to :func:`mao.rag.vector_store.point_id_for`, which is what the
    steady-state writer uses. If these two ever derived different point ids, a
    migrated corpus and a freshly ingested one would double every chunk — the
    same class of undetected divergence as B4, one level down.
    """
    return point_id_for(chroma_id)


def _safe_list(val: Any) -> list:
    """Convert ChromaDB result to a plain Python list.
    ChromaDB may return numpy arrays (2-D for embeddings, 1-D for docs/metas).
    Using 'not val' or 'val or []' on a numpy array raises ValueError.
    """
    if val is None:
        return []
    if hasattr(val, "tolist"):
        return val.tolist()
    return list(val)


def _build_points(
    ids: list[str],
    embeddings: Any,
    documents: Any,
    metadatas: Any,
) -> list[Any]:
    from qdrant_client.models import PointStruct

    emb_list = _safe_list(embeddings)
    doc_list = _safe_list(documents)
    meta_list = _safe_list(metadatas)

    points = []
    for i, chroma_id in enumerate(ids):
        vec = emb_list[i] if i < len(emb_list) else None
        if vec is None or len(vec) == 0:
            continue
        vec_floats: list[float] = vec.tolist() if hasattr(vec, "tolist") else list(vec)
        meta = meta_list[i] if i < len(meta_list) else None
        meta = meta if isinstance(meta, dict) else {}
        payload: dict[str, Any] = {
            PAYLOAD_CHUNK_ID: chroma_id,
            PAYLOAD_TEXT: doc_list[i] if i < len(doc_list) else "",
            **{k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))},
        }
        # The same three keys the steady-state writer guarantees, so a migrated
        # point and an ingested point are read back identically. The stored
        # metadata wins where it has them; `chunk_id` is forced back to the
        # Chroma id because that id IS the chunk id for pre-existing data.
        payload[PAYLOAD_CHUNK_ID] = chroma_id
        source = payload.get(PAYLOAD_SOURCE) or chroma_id
        payload[PAYLOAD_SOURCE] = source
        payload[PAYLOAD_DOC_ID] = payload.get(PAYLOAD_DOC_ID) or source
        points.append(PointStruct(
            id=_chroma_id_to_qdrant_id(chroma_id),
            vector=vec_floats,
            payload=payload,
        ))
    return points


def mirror(batch_size: int = _DEFAULT_BATCH, dry_run: bool = False) -> int:
    """Migrate all ChromaDB vectors into Qdrant once. Returns points upserted.

    One-way and explicitly invoked. See the module docstring: this does not run
    as part of ingestion and must not be scheduled.
    """
    target = collection_name(QDRANT)
    col = _get_chroma_collection()
    total_docs = col.count()

    if dry_run:
        logger.info("DRY RUN — %d documents would be mirrored", total_docs)
        return 0

    qdrant = _get_qdrant_client()

    # Determine vector dimension from a sample
    sample = col.get(limit=1, include=["embeddings"])
    embs = _safe_list(sample.get("embeddings") if sample else None)
    if len(embs) == 0 or embs[0] is None or len(embs[0]) == 0:
        raise RuntimeError("ChromaDB returned no embeddings — collection may not have been ingested with embeddings stored.")
    dim = len(embs[0])
    logger.info("Vector dimension: %d", dim)

    ensure_qdrant_collection(qdrant, target, dim)

    total_upserted = 0
    offset = 0

    while True:
        batch = col.get(
            limit=batch_size,
            offset=offset,
            include=["embeddings", "documents", "metadatas"],
        )
        ids: list[str] = batch.get("ids") or []
        if not ids:
            break

        points = _build_points(
            ids,
            batch.get("embeddings"),
            batch.get("documents"),
            batch.get("metadatas"),
        )

        if points:
            qdrant.upsert(collection_name=target, points=points)
            total_upserted += len(points)

        logger.info(
            "Progress: %d / %d  (%.1f%%)",
            offset + len(ids),
            total_docs,
            100.0 * (offset + len(ids)) / max(total_docs, 1),
        )

        offset += len(ids)
        if len(ids) < batch_size:
            break

        time.sleep(0.05)

    logger.info(
        "Migration complete: %d points in Qdrant '%s'. This was a one-way copy of "
        "pre-existing Chroma data; steady-state writes go to the configured backend.",
        total_upserted,
        target,
    )
    return total_upserted


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "ONE-WAY migration of pre-existing ChromaDB vectors into Qdrant Cloud. "
            "Not a sync step: steady-state ingestion writes the configured backend "
            "directly via mao.rag.vector_store."
        )
    )
    parser.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH,
                        help=f"Vectors per batch (default: {_DEFAULT_BATCH})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Count only — no upload")
    parser.add_argument("--yes", "-y", action="store_true",
                        help="Skip confirmation prompt")
    args = parser.parse_args()

    from mao.core.config import cfg
    print("\nONE-WAY MIGRATION of pre-existing Chroma data. This is not a sync step.")
    print(f"Source : ChromaDB {cfg.chroma_host}:{cfg.chroma_port} / {collection_name(CHROMADB)}")
    print(f"Target : Qdrant   {cfg.qdrant_url} / {collection_name(QDRANT)}")
    print(f"Batch  : {args.batch_size} | Dry run: {args.dry_run}\n")

    if not args.dry_run and not args.yes:
        confirm = input("Type 'yes' to start: ").strip().lower()
        if confirm != "yes":
            print("Aborted.")
            return

    n = mirror(batch_size=args.batch_size, dry_run=args.dry_run)
    if not args.dry_run:
        print(f"\nDone. {n} points uploaded to Qdrant.")


if __name__ == "__main__":
    main()
