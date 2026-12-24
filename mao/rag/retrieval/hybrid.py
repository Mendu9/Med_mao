"""The native hybrid leg (P2-12, Wave 7): one Qdrant query, fused server-side.

The promoted package's candidate generation. A dense prefetch (the query embedded by the
incumbent encoder, ``using="dense"``) and a native-sparse prefetch (the query's in-vocabulary
token counts, ``using="bm25"``, IDF applied by the server) are each read to the package depth
and fused inside Qdrant by the package's method (``native_dbsf``). This is the arm W6 measured
in Qdrant local mode and W7 proved on the cluster (``scripts.promote_retrieval_package
equivalence``); ties are broken by the artifact row, as the measurement did.

The vocabulary the query is projected onto is derived from the C6-verified sparse corpus and
must hash to the package's recorded vocabulary digest, so a corpus the collection was not
built from can never be used to build a query against it. The query leaves the process to the
vector store, so it is authorised at the same egress seam as the dense leg (A-4).
"""
from __future__ import annotations

import logging
import math
import os
import random
import threading
import time
from collections.abc import Mapping
from typing import Any

from mao.rag.contracts import UNCALIBRATED
from mao.rag.embedder import embed_query
from mao.rag.hybrid_index import (
    DENSE_VECTOR,
    PAYLOAD_ROW,
    SPARSE_VECTOR,
    HybridIdentity,
    query_vector,
    vocabulary,
    vocabulary_sha256,
)
from mao.rag.retrieval.scales import RETRIEVER_ID_KEY, SCORE_SCALE_KEY
from mao.rag.retrieval_package import RetrievalPackage, RetrievalPackageError
from mao.core.workspace import qualify_collection
from mao.rag.vector_store import PAYLOAD_CHUNK_ID, PAYLOAD_DOC_ID, PAYLOAD_SOURCE, PAYLOAD_TEXT, build_qdrant_client

logger = logging.getLogger(__name__)

NATIVE_FUSIONS: Mapping[str, str] = {"native_dbsf": "DBSF", "native_rrf": "RRF"}

_lock = threading.Lock()
_vocabulary: Mapping[str, int] | None = None
_vocabulary_for: str | None = None
_serving_checked_for: str | None = None
_serving_checked_at: float = 0.0
_client: Any | None = None

#: W7-R10: how long a successful serving check is trusted before the alias is resolved again.
SERVING_RECHECK_TTL_ENV = "MAO_SERVING_RECHECK_TTL_S"
DEFAULT_SERVING_RECHECK_TTL_S = 300.0
_clock = time.monotonic


class PackageServingError(RetrievalPackageError):
    """The deployment does not serve the collection or vocabulary the package was built on."""


class PackageUnavailable(RetrievalPackageError):
    """The package could not be queried: D-03 v1 (SR-01) answers this with a refusal, never with [].

    An outage and "no document matched" must not look the same to the caller. The caller decides
    what an answer may claim, and it cannot decide that from an empty list: an empty list is what
    sent an unreachable cluster on to live PubMed and web search and an answer that looked cited.
    ``classification`` is :func:`classify_failure`'s class of the underlying fault; the message
    names exception TYPES only (the fault itself is the chained ``__cause__``).
    """

    def __init__(self, message: str, *, classification: str = "unknown") -> None:
        super().__init__(message)
        self.classification = classification


#: D-03: bounded retry of the single hybrid query. Transient transport failures only.
RETRIEVAL_ATTEMPTS_ENV = "MAO_RETRIEVAL_ATTEMPTS"
RETRIEVAL_DEADLINE_ENV = "MAO_RETRIEVAL_DEADLINE_S"
DEFAULT_RETRIEVAL_ATTEMPTS = 3
DEFAULT_RETRIEVAL_DEADLINE_S = 8.0
_BACKOFF_BASE_S = 0.25

#: Transport failures that a retry can plausibly fix. Classified by type, never by message text.
#: `httpx` raises its own `ConnectError`/`ReadTimeout` (not the builtins) and the Qdrant client
#: wraps them in `ResponseHandlingException`, so the builtins alone would have classified a
#: suspended cluster -- the exact outage D-03 exists for -- as `unknown` and never retried it.
_TRANSIENT = (TimeoutError, ConnectionError, OSError)

#: Statuses worth a retry: the server is there but could not serve this request now.
_TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})


def _transient_by_type(exc: BaseException) -> bool:
    """Whether this exception, or the cause it wraps, is a transport failure."""
    if isinstance(exc, _TRANSIENT):
        return True
    try:
        from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
    except Exception:  # noqa: BLE001 - no client installed: the builtins are all there is
        return False
    if isinstance(exc, ResponseHandlingException):
        return True
    if isinstance(exc, UnexpectedResponse):
        return int(getattr(exc, "status_code", 0) or 0) in _TRANSIENT_STATUSES
    return False


_sleep = time.sleep
_random = random.random

#: Bounds, not just a floor. A retry budget is a control over how long a caller waits, so both
#: ends matter: `MAO_RETRIEVAL_ATTEMPTS=100000` or `MAO_RETRIEVAL_DEADLINE_S=inf` passed a
#: "positive value" check and let a single request hang indefinitely -- the exact failure the
#: deadline was introduced to prevent.
MAX_RETRIEVAL_ATTEMPTS = 10
MAX_RETRIEVAL_DEADLINE_S = 30.0


def retrieval_attempts() -> int:
    """Attempts at the one measured query (``MAO_RETRIEVAL_ATTEMPTS``), clamped to 1..10."""
    raw = (os.environ.get(RETRIEVAL_ATTEMPTS_ENV) or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_RETRIEVAL_ATTEMPTS
    except ValueError:
        return DEFAULT_RETRIEVAL_ATTEMPTS
    if value < 1:
        return DEFAULT_RETRIEVAL_ATTEMPTS
    return min(value, MAX_RETRIEVAL_ATTEMPTS)


def retrieval_deadline() -> float:
    """Total seconds the retry loop may spend (``MAO_RETRIEVAL_DEADLINE_S``), clamped to (0, 30].

    Note what this bounds and what it does not: it is checked from the first failure on, before
    each further attempt, and stops the loop from starting another one. It cannot interrupt a
    single `query_points` call, which runs under the Qdrant client's own transport timeout. So the
    worst case is: the first (measured, untimed) attempt, plus this budget, plus the one attempt
    already in flight when the budget runs out, each call up to the client timeout (plus one
    initial alias check). Measured with qdrant-client's default 5.0 s timeout: about 15 s at the
    defaults (5 s first attempt + 5 s serving re-check + 0.25 s backoff + 5 s in-flight retry), and
    about 45 s at the 10-attempt / 30 s caps. Bounding the transport would mean changing the
    measured query call, which `tests/integration/test_groupd_provenance.py::TestRetrievalInvariant`
    pins -- a residual, not something to smuggle in here.
    """
    raw = (os.environ.get(RETRIEVAL_DEADLINE_ENV) or "").strip()
    try:
        value = float(raw) if raw else DEFAULT_RETRIEVAL_DEADLINE_S
    except ValueError:
        return DEFAULT_RETRIEVAL_DEADLINE_S
    if not math.isfinite(value) or value <= 0:
        return DEFAULT_RETRIEVAL_DEADLINE_S
    return min(value, MAX_RETRIEVAL_DEADLINE_S)


def classify_failure(exc: BaseException) -> str:
    """``transient`` | ``serving`` | ``authorisation`` | ``unknown``, by exception type.

    A transient failure is worth retrying; a serving failure is an identity mismatch, which
    retrying cannot fix; an authorisation refusal is not an availability event at all and
    propagates untouched. In v1 every class but ``authorisation`` ends in the same refusal.
    """
    from mao.trust.egress.gateway import EgressRefused

    if isinstance(exc, EgressRefused):
        return "authorisation"
    if isinstance(exc, PackageUnavailable):
        return exc.classification
    if isinstance(exc, PackageServingError):
        return "serving"
    if _transient_by_type(exc) or (exc.__cause__ is not None and _transient_by_type(exc.__cause__)):
        return "transient"
    return "unknown"


def _package_vocabulary(package: RetrievalPackage) -> Mapping[str, int]:
    """The verified vocabulary for *package*, derived once from the C6-verified sparse corpus."""
    global _vocabulary, _vocabulary_for
    with _lock:
        if _vocabulary is not None and _vocabulary_for == package.digest:
            return _vocabulary
    from mao.rag.retrieval.sparse import verified_corpus_texts

    sparse = package.sparse_parameters
    texts = verified_corpus_texts()
    if texts is None:
        raise PackageServingError("no verified sparse corpus is built; the hybrid query has no vocabulary")
    vocab = vocabulary(texts, str(sparse["tokenizer_id"]))
    digest = vocabulary_sha256(vocab)
    if digest != sparse["vocabulary_sha256"]:
        raise PackageServingError(
            f"the verified sparse corpus yields vocabulary {digest[:12]}, the package was built on "
            f"{str(sparse['vocabulary_sha256'])[:12]}"
        )
    identity = HybridIdentity.from_dict(sparse["hybrid_identity"])
    if identity.vocabulary_sha256 != digest or identity.dense_identity != package.dense_identity:
        raise PackageServingError("the package's hybrid identity does not match its own sparse and dense components")
    with _lock:
        _vocabulary, _vocabulary_for = vocab, package.digest
    return vocab


def _read_client() -> Any:
    """The hybrid leg's own client, from the one sanctioned constructor. It only ever reads.

    Deliberately NOT the dense leg's singleton: that one counts the configured (legacy)
    collection and creates payload indexes on it at start-up; the promoted path must not
    touch ``mao_knowledge`` at all.
    """
    global _client
    with _lock:
        if _client is None:
            _client = build_qdrant_client()
        return _client


def served_target(package: RetrievalPackage) -> str:
    """What this process queries: the package's alias, qualified per workspace (audit 7.1)."""
    return qualify_collection(package.alias)


def serving_recheck_ttl() -> float:
    """Seconds a serving check is trusted (``MAO_SERVING_RECHECK_TTL_S``, default 300; invalid -> default)."""
    raw = (os.environ.get(SERVING_RECHECK_TTL_ENV) or "").strip()
    try:
        value = float(raw) if raw else DEFAULT_SERVING_RECHECK_TTL_S
    except ValueError:
        return DEFAULT_SERVING_RECHECK_TTL_S
    return value if value >= 0 and value == value else DEFAULT_SERVING_RECHECK_TTL_S


def invalidate_serving_check() -> None:
    """Forget the cached serving check, so the next query resolves the alias again."""
    global _serving_checked_for
    _serving_checked_for = None


def check_serving(client: Any, package: RetrievalPackage, *, force: bool = False) -> str:
    """The alias this process queries must resolve to the package's collection.

    Read-only (one alias listing). The serving target comes from the package manifest, not from
    ``QDRANT_COLLECTION``: that setting is also the ingestion WRITE target, and an alias there
    would let an ingest write into the verified replay.

    W7-R10: a successful check is cached per (package digest, target) for
    :func:`serving_recheck_ttl` seconds, not for the life of the process. After that - or at once
    with ``force=True``, which :func:`native_hybrid_search` uses after a failed query - the alias is
    resolved again, and a target that no longer matches the package raises
    :class:`PackageServingError` instead of silently querying whatever the alias now names. Each
    resolution records an RE-1 ``verification.completed`` into the request's run, if one is bound.
    """
    global _serving_checked_for, _serving_checked_at
    target = served_target(package)
    key = f"{package.digest}|{target}"
    now = _clock()
    if not force and _serving_checked_for == key and now - _serving_checked_at < serving_recheck_ttl():
        return target
    resolved = next((str(a.collection_name) for a in client.get_aliases().aliases if a.alias_name == target), None)
    passed = resolved == package.collection
    _record("verification.completed", {"verifier_id": "retrieval.serving_alias", "level": "alias_check",
                                       "passed": passed})
    if not passed:
        _serving_checked_for = None
        raise PackageServingError(
            f"alias {target!r} resolves to {resolved!r}; package {package.label} is served from "
            f"{package.collection!r}"
        )
    _serving_checked_for, _serving_checked_at = key, now
    return target


def _record(event_type: str, attrs: Mapping[str, Any]) -> None:
    """An RE-1 event into the request's bound recorder, if any. Never raises, never alters retrieval."""
    try:
        from mao.observability.recorder import record_event

        record_event(event_type, attrs, stage_id="retrieve.serving")
    except Exception:  # noqa: BLE001  # pragma: no cover - record_event does not raise
        pass


def native_hybrid_search(query: str, package: RetrievalPackage, depth: int) -> list[dict[str, Any]]:
    """The package's fused candidate list for *query*: chunk dicts, best first, one declared scale."""
    from qdrant_client import models

    from mao.trust.egress.sinks import authorise_vector_query

    authorise_vector_query([query])  # A-4: at the dispatch, before anything can swallow a refusal
    method = package.fusion.method
    if method not in NATIVE_FUSIONS:
        raise RetrievalPackageError(f"{package.label}: {method!r} is not a native fusion")
    vocab = _package_vocabulary(package)
    client = _read_client()
    target = check_serving(client, package)
    sparse = query_vector(query, vocab, str(package.sparse_parameters["tokenizer_id"]))
    search = (models.SearchParams(exact=True) if package.dense_search.mode == "exact"
              else models.SearchParams(hnsw_ef=package.dense_search.hnsw_ef))
    prefetch = [models.Prefetch(query=[float(x) for x in embed_query(query)], using=DENSE_VECTOR, limit=depth,
                                params=search)]
    if sparse.indices:
        prefetch.append(models.Prefetch(query=models.SparseVector(indices=list(sparse.indices),
                                                                  values=list(sparse.values)),
                                        using=SPARSE_VECTOR, limit=depth))
    try:
        hits = client.query_points(
            collection_name=target, prefetch=prefetch,
            query=models.FusionQuery(fusion=getattr(models.Fusion, NATIVE_FUSIONS[method])),
            limit=2 * depth, with_payload=True,
        ).points
    except Exception as exc:  # noqa: BLE001 - D-03 v1: a bounded retry, then PackageUnavailable - never []
        hits = _query_with_retry(client, package, target, prefetch, depth, method, exc)
    ordered = sorted(hits, key=lambda h: (-float(h.score), int((h.payload or {}).get(PAYLOAD_ROW, 0))))
    retriever = f"fusion.{method}"
    chunks: list[dict[str, Any]] = []
    for hit in ordered:
        payload = dict(hit.payload or {})
        chunk = {k: v for k, v in payload.items() if k != PAYLOAD_TEXT}
        chunk.update({
            PAYLOAD_TEXT: payload.get(PAYLOAD_TEXT, ""),
            PAYLOAD_SOURCE: payload.get(PAYLOAD_SOURCE, ""),
            PAYLOAD_CHUNK_ID: payload.get(PAYLOAD_CHUNK_ID) or str(hit.id),
            PAYLOAD_DOC_ID: payload.get(PAYLOAD_DOC_ID) or payload.get(PAYLOAD_SOURCE, ""),
            "score": float(hit.score),
            "retrieval_method": "hybrid",
            # R-15: one fused list from one retriever, on no calibrated scale; set after the payload.
            SCORE_SCALE_KEY: UNCALIBRATED,
            RETRIEVER_ID_KEY: retriever,
        })
        chunks.append(chunk)
    return chunks


def _recheck_after_failure(client: Any, package: RetrievalPackage) -> None:
    """W7-R10: a failed query may mean the alias moved under a running process (a dense-only target
    rejects the sparse prefetch). Re-resolve once: a moved alias raises PackageServingError; a
    re-check that cannot run leaves the cache invalidated, so the next query resolves again."""
    invalidate_serving_check()
    try:
        check_serving(client, package, force=True)
    except PackageServingError:
        raise
    except Exception as recheck_exc:  # noqa: BLE001
        logger.error("serving re-check after the failure could not run: %s", type(recheck_exc).__name__)
        invalidate_serving_check()


def _query_with_retry(client: Any, package: RetrievalPackage, target: str, prefetch: list, depth: int,
                      method: str, first: Exception) -> Any:
    """The bounded retry of the ONE measured query, after its first attempt failed with *first*.

    Ported by content from the D-03 reference (`fb7ea91`): backoff ``min(base * 2**(n-1),
    remaining) * random()``, ``remaining <= 0 -> break``, one forced serving re-check per CALL,
    only ``transient`` retried, the exception TYPE logged and never its message (a client error can
    echo the request, whose sparse indices invert to the query's words). The first attempt stays in
    `native_hybrid_search`, whose success path W10 pins, so the call below is a verbatim copy;
    `tests/rag/test_d03_v1_package_seam.py` holds every `query_points` call here to the baseline's.

    Returns the hits of an attempt that succeeded; otherwise raises - an authorisation refusal and a
    moved alias unchanged, an exhausted budget as :class:`PackageUnavailable`. Never ``[]``.
    """
    from qdrant_client import models

    attempts, deadline = retrieval_attempts(), retrieval_deadline()
    started, last, attempt = _clock(), first, 1
    while True:
        kind = classify_failure(last)
        if kind == "authorisation":
            raise last
        logger.error("native hybrid search failed (%s, attempt %d/%d): %s", kind, attempt, attempts,
                     type(last).__name__)
        if attempt == 1:
            _recheck_after_failure(client, package)
        remaining = deadline - (_clock() - started)
        if kind != "transient" or attempt >= attempts or remaining <= 0:
            break
        # full jitter on an exponential backoff, clamped to what is LEFT of the caller's budget
        _sleep(min(_BACKOFF_BASE_S * 2 ** (attempt - 1), remaining) * _random())
        attempt += 1
        try:
            return client.query_points(
                collection_name=target, prefetch=prefetch,
                query=models.FusionQuery(fusion=getattr(models.Fusion, NATIVE_FUSIONS[method])),
                limit=2 * depth, with_payload=True,
            ).points
        except Exception as exc:  # noqa: BLE001 - classified at the top of the loop, never swallowed
            last = exc
    raise PackageUnavailable(
        f"{package.label} could not be queried after {attempt} of {attempts} attempt(s) "
        f"({classify_failure(last)}: {type(last).__name__})",
        classification=classify_failure(last),
    ) from last

__all__ = ["NATIVE_FUSIONS", "PackageServingError", "PackageUnavailable", "check_serving", "classify_failure",
           "native_hybrid_search", "retrieval_attempts", "retrieval_deadline", "served_target"]
