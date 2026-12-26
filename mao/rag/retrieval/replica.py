"""Tier 2 of D-03 HA: the in-image copy of the promoted package, as a Qdrant local-mode store.

* **The image copy** (``MAO_RETRIEVAL_REPLICA_IMAGE_PATH``) is root-owned and read-only and Qdrant
  never opens it. :func:`stage_replica` copies it at startup to a private working copy,
  ``MAO_RETRIEVAL_REPLICA_PATH/<pid>``, and verifies that copy before it can serve.
* **Re-verification.** When the last pass is older than ``MAO_REPLICA_RECHECK_TTL_S`` (at most 300 s)
  the copy is closed, its files compared with the image's, reopened and fully verified again.
* **The latch.** Any failure of staging or verification refuses tier 2 until the process restarts.
  A lock-wait timeout or one failed query refuses that request only.
* **One lock.** Local mode is neither thread-safe nor shareable, so one lock covers reopening and
  querying. Queries are serial: 584 points in memory, in a degraded mode.

It only reads: no client write verb appears here. Log lines name a reason token or an exception type.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import secrets
import shutil
import stat
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mao.rag.contracts import UNCALIBRATED
from mao.rag.hybrid_index import DENSE_VECTOR, PAYLOAD_ROW, SPARSE_VECTOR, query_vector
from mao.rag.local_qdrant import local_qdrant_client
from mao.rag.retrieval import hybrid, replica_identity
from mao.rag.retrieval.replica_identity import SERVED_PAYLOAD_FIELDS, ReplicaRefused, read_identity, verify_replica
from mao.rag.retrieval.scales import RETRIEVER_ID_KEY, SCORE_SCALE_KEY
from mao.rag.retrieval_package import RetrievalPackage

logger = logging.getLogger(__name__)

IMAGE_PATH_ENV = "MAO_RETRIEVAL_REPLICA_IMAGE_PATH"
WORK_PATH_ENV = "MAO_RETRIEVAL_REPLICA_PATH"
RECHECK_TTL_ENV = "MAO_REPLICA_RECHECK_TTL_S"
WAIT_ENV = "MAO_REPLICA_WAIT_S"
#: Both the default and the cap: the owner accepted a 300 s window, no more.
MAX_RECHECK_TTL_S = 300.0
#: At least twice one re-verification: 3.9 s measured on the 584-point store (2026-12-10).
DEFAULT_WAIT_S = 10.0
MAX_WAIT_S = 30.0

STORE_DIR = "store"
#: Local mode's own lock file. Every other file of the working copy must be the image's.
_LOCK_FILE = f"{STORE_DIR}/.lock"


@dataclass(frozen=True)
class _Handle:
    client: Any
    package_digest: str
    verified_at: float


_lock = threading.Lock()
_handle: _Handle | None = None
_latched = False
_clock = time.monotonic


# --------------------------------------------------------------------------- configuration


def _bounded(name: str, default: float, cap: float) -> float:
    """A positive, finite number of seconds from the environment, at most *cap*; otherwise *default*."""
    try:
        value = float(os.environ.get(name) or default)
    except ValueError:
        return default
    return min(value, cap) if math.isfinite(value) and value > 0 else default


def recheck_ttl() -> float:
    return _bounded(RECHECK_TTL_ENV, MAX_RECHECK_TTL_S, MAX_RECHECK_TTL_S)


def wait_s() -> float:
    return _bounded(WAIT_ENV, DEFAULT_WAIT_S, MAX_WAIT_S)


def _paths() -> tuple[Path, Path] | None:
    """(image copy, this process's working copy), or None when tier 2 is not configured."""
    image, work = (os.environ.get(IMAGE_PATH_ENV) or "").strip(), (os.environ.get(WORK_PATH_ENV) or "").strip()
    return (Path(image), Path(work) / str(os.getpid())) if image and work else None


def _configured() -> tuple[Path, Path]:
    """The paths, if tier 2 may even be tried. Checked before anything is authorised, embedded or opened."""
    paths = _paths()
    if paths is None:
        raise ReplicaRefused("unconfigured")
    if replica_identity.EXPECTED_CONTENT_DIGEST is None:
        raise ReplicaRefused("check 0: no digest is pinned")
    if _latched:
        raise ReplicaRefused("latched")
    return paths


# --------------------------------------------------------------------------- staging


def _writable(path: Path) -> bool:
    """Whether this process could change *path*: it may write it, or owns it and so may chmod it.

    Meaningful on POSIX only. Windows reports every directory writable, so tests override this and the
    real answer is proven in the built image (gate 4).
    """
    if os.access(path, os.W_OK):
        return True
    geteuid = getattr(os, "geteuid", None)
    return geteuid is not None and path.stat().st_uid == geteuid()


def _require_read_only(image: Path) -> None:
    for path in (image.parent, image, *image.rglob("*")):
        if _writable(path):
            raise ReplicaRefused("image copy is writable")


def _remove(path: Path) -> None:
    def force(func: Any, name: str, _info: Any) -> None:
        os.chmod(name, stat.S_IRWXU)
        func(name)

    if path.exists():
        shutil.rmtree(path, onerror=force)


def _install(image: Path, work: Path) -> None:
    """Copy *image* to *work* through a staging name, so a partial copy is never at the final path."""
    _require_read_only(image)
    work.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(work.parent, stat.S_IRWXU)  # fails, so latches, if another user made this directory first
    staging = work.with_name(f"{work.name}.staging-{secrets.token_hex(4)}")
    try:
        shutil.copytree(image, staging, ignore=shutil.ignore_patterns(".lock"))
        for path in (staging, *staging.rglob("*")):
            os.chmod(path, stat.S_IRWXU if path.is_dir() else stat.S_IRUSR | stat.S_IWUSR)
        _remove(work)
        os.replace(staging, work)
    finally:
        _remove(staging)


def stage_replica() -> None:
    """Copy the image's replica into this process's working copy and verify it. Never raises.

    Called once by the API's warm-up, after the embedder, before any request is accepted. A failure
    leaves tier 2 refused for the life of the process. With tier 2 unconfigured it does nothing.
    """
    try:
        image, work = _configured()
    except ReplicaRefused as exc:
        logger.info("Retrieval replica not staged: %s", exc)
        return
    with _lock:
        try:
            from mao.rag.retrieval.pipeline import promoted_package

            package = promoted_package()
            _close_handle()  # the API may be started twice in one process; the old copy is open
            _install(image, work)
        except Exception as exc:  # noqa: BLE001 - the replica must never stop the API starting
            _latch(exc)
            return
        try:
            _reopen_and_verify(package, image, work)
        except ReplicaRefused:
            return  # already latched and logged
    logger.info("Retrieval replica staged and verified.")


# --------------------------------------------------------------------------- opening and verifying (under _lock)


def _latch(exc: BaseException) -> None:
    global _latched
    _latched = True
    reason = str(exc) if isinstance(exc, ReplicaRefused) else type(exc).__name__
    logger.error("Retrieval replica refused until restart: %s", reason)


def _close_handle() -> None:
    global _handle
    handle, _handle = _handle, None
    if handle is not None:
        handle.client.close()


def _file_digests(root: Path) -> dict[str, str]:
    return {name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()
            for name in [path.relative_to(root).as_posix()] if name != _LOCK_FILE}


def _check_files(image: Path, work: Path, package: RetrievalPackage) -> None:
    """Check 1, before Qdrant opens anything: the working copy is complete and is the image's, byte for byte.

    Opening a local store unpickles it, so a changed file must be caught before the open. An EXTRA
    file refuses too: SQLite would replay a planted journal.
    """
    if not (work / STORE_DIR / "collection" / package.collection / "storage.sqlite").is_file():
        raise ReplicaRefused("check 1: incomplete")
    if _file_digests(work) != _file_digests(image):
        raise ReplicaRefused("check 1: files differ from the image copy")


def _reopen_and_verify(package: RetrievalPackage, image: Path, work: Path) -> None:
    """Close the handle, then open and fully verify the working copy. Any failure latches."""
    global _handle
    if _latched:  # another request latched it while this one waited for the lock
        raise ReplicaRefused("latched")
    try:
        _close_handle()
        _check_files(image, work, package)
        client = local_qdrant_client(work / STORE_DIR, any_thread=True)
        try:
            verify_replica(client, package, read_identity(work))
        except BaseException:
            client.close()
            raise
    except Exception as exc:  # noqa: BLE001 - whatever it was, it is not a verified replica
        _latch(exc)
        raise ReplicaRefused("verification failed") from None
    _handle = _Handle(client, package.digest, _clock())


def _stale(package: RetrievalPackage) -> bool:
    return (_handle is None or _handle.package_digest != package.digest
            or _clock() - _handle.verified_at >= recheck_ttl())


# --------------------------------------------------------------------------- the query


def replica_search(query: str, package: RetrievalPackage, depth: int) -> list[dict[str, Any]]:
    """The package's fused candidate list for *query* from the verified local copy, or :class:`ReplicaRefused`.

    ``EgressRefused`` propagates. Refuses an unconfigured, unpinned or latched tier 2 before anything
    else, so such a process behaves exactly as if tier 2 did not exist.
    """
    from mao.trust.egress.sinks import authorise_vector_query

    image, work = _configured()
    authorise_vector_query([query])
    dense, sparse = _query_vectors(query, package)
    return _chunks(_read(package, image, work, lambda client: _query(client, package, dense, sparse, depth)), package)


def replica_articles(doc_ids: Sequence[str], package: RetrievalPackage) -> list[dict[str, Any]]:
    """The whole stored text of the named articles from the verified local copy, or :class:`ReplicaRefused`."""
    from mao.rag.retrieval.articles import read_articles
    from mao.trust.egress.sinks import authorise_vector_query

    image, work = _configured()
    authorise_vector_query(doc_ids)
    return _read(package, image, work, lambda client: read_articles(client, package.collection, doc_ids))


def _read(package: RetrievalPackage, image: Path, work: Path, step: Callable[[Any], Any]) -> Any:
    """``step`` on the verified copy, under the one lock."""
    if not _lock.acquire(timeout=wait_s()):
        raise ReplicaRefused("busy")
    try:
        if _latched or _stale(package):
            _reopen_and_verify(package, image, work)
        assert _handle is not None  # _reopen_and_verify set it or raised
        try:
            return step(_handle.client)
        except Exception as exc:  # noqa: BLE001 - this request only; the type, never the message
            raise ReplicaRefused(f"query failed: {type(exc).__name__}") from None
    finally:
        _lock.release()


def _query_vectors(query: str, package: RetrievalPackage) -> tuple[list[float], Any]:
    vocab = hybrid._package_vocabulary(package)
    return ([float(x) for x in hybrid.embed_query(query)],
            query_vector(query, vocab, str(package.sparse_parameters["tokenizer_id"])))


def _query(client: Any, package: RetrievalPackage, dense: Sequence[float], sparse: Any, depth: int) -> Sequence[Any]:
    """The package's own query (``hybrid.native_hybrid_search``), against the local store."""
    from qdrant_client import models

    search = models.SearchParams(exact=True)  # check 5 refuses a package whose dense search is not exact
    prefetch = [models.Prefetch(query=list(dense), using=DENSE_VECTOR, limit=depth, params=search)]
    if sparse.indices:
        prefetch.append(models.Prefetch(query=models.SparseVector(indices=list(sparse.indices),
                                                                  values=list(sparse.values)),
                                        using=SPARSE_VECTOR, limit=depth))
    fusion = getattr(models.Fusion, hybrid.NATIVE_FUSIONS[package.fusion.method])
    return client.query_points(collection_name=package.collection, prefetch=prefetch,
                               query=models.FusionQuery(fusion=fusion), limit=2 * depth, with_payload=True).points


def _chunks(hits: Sequence[Any], package: RetrievalPackage) -> list[dict[str, Any]]:
    """Chunk dicts shaped and ordered as the cloud leg's, carrying only the payload keys the digest binds."""
    ordered = sorted(hits, key=lambda h: (-float(h.score), int(h.payload[PAYLOAD_ROW])))
    return [{**{name: hit.payload[name] for name in SERVED_PAYLOAD_FIELDS},
             "score": float(hit.score),
             "retrieval_method": "hybrid",
             SCORE_SCALE_KEY: UNCALIBRATED,
             RETRIEVER_ID_KEY: f"fusion.{package.fusion.method}"} for hit in ordered]


__all__ = ["ReplicaRefused", "recheck_ttl", "replica_articles", "replica_search", "stage_replica", "wait_s"]
