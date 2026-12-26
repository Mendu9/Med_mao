"""The retrieval seam (D-03 HA, OB-1): the one place that decides which tier serves a request.

``serve_candidates`` runs the cloud leg (``hybrid.native_hybrid_search``, with its own bounded retry);
on any failure of it, the in-image replica (``replica.replica_search``); and if neither can serve,
raises :class:`~mao.rag.retrieval.hybrid.PackageUnavailable` with the CLOUD leg's class, which the
agents answer with ``evidence_refusal.refusal_state``. There is no "unavailable" tier: an outage is
an exception, never an empty list.

* An egress/authorisation refusal (``EgressRefused``) from either leg propagates unchanged. It is not
  an availability event: no failover, no event.
* A package that will not load or verify is an outage with no failover: there is no package to check
  a replica against (:func:`package_failures`).
* The tier travels on the returned list (:class:`ServedChunks`). :func:`note_tier` turns it into the
  request's ``evidence_tier`` and one RE-1 ``fallback``, after ``retrieve()`` has returned and so
  outside the measured window. The label itself is metadata, set in ``mao.api.finalize``.
"""
from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterable, Iterator, MutableMapping, Sequence
from typing import Any, NoReturn

from mao.rag.retrieval import articles, replica
from mao.rag.retrieval.hybrid import PackageUnavailable, _record, classify_failure, native_hybrid_search
from mao.rag.retrieval_package import RetrievalPackage

logger = logging.getLogger(__name__)

TIER_CLOUD = "cloud"
TIER_REPLICA = "replica"


class ServedChunks(list):  # type: ignore[type-arg]  # list[RankedChunk]; a plain list to every reader
    """What ``retrieve()`` returns: the ranked chunks, and the tier that served them.

    ``reason`` is the cloud leg's failure class when ``tier`` is ``replica``, else ``""``.
    """

    def __init__(self, items: Iterable[Any] = (), *, tier: str, reason: str = "") -> None:
        if tier not in (TIER_CLOUD, TIER_REPLICA):
            raise ValueError(f"unknown evidence tier {tier!r}")
        super().__init__(items)
        self.tier = tier
        self.reason = reason


class RetrievalFault(RuntimeError):
    """A fault after serving (query expansion, ranking). Names an exception TYPE; carries no text."""


def _raise_unavailable(cause: Exception) -> NoReturn:
    """Record v1's one ``fallback {to: refusal}`` and raise *cause* as ``PackageUnavailable``."""
    kind = classify_failure(cause)
    _record("fallback", {"from": "retrieval.hybrid", "to": "refusal", "reason_token": kind})
    if isinstance(cause, PackageUnavailable):
        raise cause
    raise PackageUnavailable(f"retrieval package unavailable ({kind}: {type(cause).__name__})",
                             classification=kind) from cause


@contextlib.contextmanager
def package_failures() -> Iterator[None]:
    """Whatever loading or verifying the package raises leaves as ``PackageUnavailable``, typed once.

    D-03 v1 (SR-01), moved here from ``hybrid``. ``EgressRefused`` propagates unchanged.
    """
    from mao.trust.egress.gateway import EgressRefused

    try:
        yield
    except EgressRefused:
        raise
    except Exception as exc:  # noqa: BLE001 - nothing a package step raises is let through untyped
        # The type, never the message: an exception can echo what it was given.
        logger.error("retrieval package unavailable (%s): %s", classify_failure(exc), type(exc).__name__)
        _raise_unavailable(exc)


def serve_candidates(query: str, package: RetrievalPackage, depth: int) -> tuple[list[dict[str, Any]], str, str]:
    """``(candidates, tier, reason)`` from the first tier that can serve, else ``PackageUnavailable``.

    P11: whichever tier serves, the withheld articles (``mao.rag.withheld``) are dropped here, before ranking and
    caching; a withheld list that cannot be read refuses retrieval.
    """
    from mao.rag import withheld

    with package_failures():
        withheld.entries()
    candidates, tier, reason = _first_tier(lambda: native_hybrid_search(query, package, depth),
                                           lambda: replica.replica_search(query, package, depth))
    with package_failures():
        return withheld.drop(candidates), tier, reason


def serve_articles(doc_ids: Sequence[str], package: RetrievalPackage) -> tuple[list[dict[str, Any]], str, str]:
    """``(passages, tier, reason)`` of the named articles, in no order, from the first tier that can serve. As above otherwise."""
    from mao.rag import withheld

    with package_failures():
        withheld.entries()
    found, tier, reason = _first_tier(lambda: articles.cloud_articles(doc_ids, package),
                                      lambda: replica.replica_articles(doc_ids, package))
    with package_failures():
        return withheld.drop(found), tier, reason


def _first_tier(cloud_leg: Callable[[], list[dict[str, Any]]],
                replica_leg: Callable[[], list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], str, str]:
    from mao.trust.egress.gateway import EgressRefused

    try:
        return cloud_leg(), TIER_CLOUD, ""
    except EgressRefused:
        raise
    except Exception as exc:  # noqa: BLE001 - every cloud failure is typed here, never passed on as []
        cloud = exc
    kind = classify_failure(cloud)
    logger.error("retrieval.cloud failed (%s): %s", kind, type(cloud).__name__)
    try:
        return replica_leg(), TIER_REPLICA, kind
    except EgressRefused:
        raise
    except replica.ReplicaRefused as exc:
        logger.error("retrieval.replica refused: %s", exc)  # a ReplicaRefused message is a closed reason token
    except Exception as exc:  # noqa: BLE001 - a replica that cannot serve is a refusal, never a fallback
        logger.error("retrieval.replica failed: %s", type(exc).__name__)
    _raise_unavailable(cloud)


@contextlib.contextmanager
def ranking_faults() -> Iterator[None]:
    """Query expansion and ranking: a fault leaves as :class:`RetrievalFault`, quoting nothing.

    ``run_graph`` logs an unhandled exception's message and traceback, and a ranking exception can
    quote a sub-query. The typed outcomes pass through unchanged.
    """
    from mao.trust.egress.gateway import EgressRefused

    try:
        yield
    except (EgressRefused, PackageUnavailable, RetrievalFault):
        raise
    except Exception as exc:  # noqa: BLE001
        raise RetrievalFault(f"retrieval ranking failed: {type(exc).__name__}") from None


def weakest_of(lists: Iterable[Any]) -> tuple[str, str]:
    """``(tier, reason)`` of an answer built from several lists: ``replica`` if any of them was."""
    for chunks in lists:
        if getattr(chunks, "tier", TIER_CLOUD) == TIER_REPLICA:
            return TIER_REPLICA, chunks.reason
    return TIER_CLOUD, ""


def note_tier(state: MutableMapping[str, Any], chunks: Any) -> None:
    """Record on *state* that its evidence came from the replica. A no-op for the cloud tier.

    Called once per answer, on the request's thread, after ``retrieve()`` has returned: the RE-1
    event is therefore outside the measured retrieval window.
    """
    if getattr(chunks, "tier", TIER_CLOUD) != TIER_REPLICA:
        return
    state["evidence_tier"] = TIER_REPLICA
    _record("fallback", {"from": "retrieval.hybrid", "to": TIER_REPLICA, "reason_token": chunks.reason})


__all__ = ["RetrievalFault", "ServedChunks", "TIER_CLOUD", "TIER_REPLICA", "note_tier", "package_failures",
           "ranking_faults", "serve_articles", "serve_candidates", "weakest_of"]
