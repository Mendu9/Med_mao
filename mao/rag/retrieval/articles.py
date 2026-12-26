"""The cloud leg of a lookup by document id: the whole stored text of named articles, for the seam in ``serving``.

``hybrid.native_hybrid_search`` stays the one ranked query, unchanged. This one ranks nothing: it reads the points of the articles through
the keyword index on ``doc_id``. The ids are authorised at the same egress seam, because they tell what was asked about.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mao.rag.retrieval import hybrid
from mao.rag.retrieval_package import RetrievalPackage
from mao.rag.vector_store import PAYLOAD_DOC_ID

#: The most articles of one lookup, and the most points it may bring.
MAX_ARTICLES = 10
MAX_POINTS = 100


def read_articles(client: Any, name: str, doc_ids: Sequence[str]) -> list[dict[str, Any]]:
    """The payloads of the articles. More points than one page is a fault, never a part of an article."""
    from qdrant_client import models

    if not 0 < len(doc_ids) <= MAX_ARTICLES:
        raise ValueError("a lookup names one to ten articles")
    wanted = models.Filter(must=[models.FieldCondition(key=PAYLOAD_DOC_ID, match=models.MatchAny(any=[str(d) for d in doc_ids]))])
    points, more = client.scroll(collection_name=name, scroll_filter=wanted, limit=MAX_POINTS, with_payload=True, with_vectors=False)
    if more is not None:
        raise ValueError("the articles have more points than one page")
    return [{**dict(point.payload or {}), "score": 0.0} for point in points]


def cloud_articles(doc_ids: Sequence[str], package: RetrievalPackage) -> list[dict[str, Any]]:
    """The articles from the cluster. A transport failure is tried once more; every other failure is raised as it is."""
    from mao.trust.egress.sinks import authorise_vector_query

    authorise_vector_query(doc_ids)
    client = hybrid._read_client()
    target = hybrid.check_serving(client, package)
    try:
        return read_articles(client, target, doc_ids)
    except Exception as first:  # noqa: BLE001 - classified, and never answered with []
        if hybrid.classify_failure(first) != "transient":
            raise
    hybrid.check_serving(client, package, force=True)
    return read_articles(client, target, doc_ids)


__all__ = ["MAX_ARTICLES", "cloud_articles", "read_articles"]
