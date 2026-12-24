"""The one constructor of an in-process Qdrant (local mode): no server, no network.

A leaf, so the query path's replica leg can use it without importing ``mao.rag.vector_topology``
(which reaches the artifact resolver, R-18). Pinned in the B4 census of
``tests/rag/test_one_vector_write_path.py``: it can address nothing but a private in-memory store or
a local directory, so it cannot become a second write path to the configured backend.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def local_qdrant_client(path: Path | str | None = None, *, any_thread: bool = False) -> Any:
    """``":memory:"``, or the local-mode store at *path*.

    ``any_thread`` lets a thread other than the opening one use and close the client. The caller must
    then serialise every use itself, as ``mao.rag.retrieval.replica`` does with its one lock.
    """
    from qdrant_client import QdrantClient

    if path is None:
        return QdrantClient(":memory:")
    return QdrantClient(path=str(path), force_disable_check_same_thread=any_thread)
