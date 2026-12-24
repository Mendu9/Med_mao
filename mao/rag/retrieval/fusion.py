"""
mao/rag/retrieval/fusion.py
---------------------------
Combining, ranking and dedupe: everything that decides the ORDER of results
once each retrieval leg has produced its own list.

Moved verbatim out of `mao/rag/retriever.py` (W3.5), plus one sanctioned
extraction: the "appeared in both vector and BM25" x1.15 boost was written
inline inside `retrieve()`. It is a ranking rule, so it belongs here rather
than in the orchestrator; see `_apply_both_legs_boost`.
"""

from __future__ import annotations

import logging
import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from mao.domains import scopes_retrieval
from mao.rag.contracts import RANK_BASE, RRF, UNCALIBRATED, RetrievalResult, require_comparable_scores

logger = logging.getLogger(__name__)


def _reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion.

    RRF score for a document d across lists: sum(1 / (k + rank(d, list)))
    Higher score = more consistently highly ranked across lists.
    k=60 is the standard value from Cormack et al. (2009) and used by
    production systems including Elasticsearch's hybrid search.

    Args:
        ranked_lists: Each inner list is a ranked result list (index 0 = best).
                      Chunks are identified by their 'chunk_id' key; falls back
                      to first 50 chars of 'text' when chunk_id is absent.
        k:            RRF smoothing constant. Higher k reduces the influence of
                      top-rank positions. Default 60 is widely validated.

    Returns:
        Single merged list sorted by RRF score descending, preserving the
        chunk dict from whichever list last contributed that chunk_id.
    """
    scores: dict[str, float] = {}
    chunk_map: dict[str, dict[str, Any]] = {}

    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list):
            cid = chunk.get("chunk_id") or chunk.get("text", "")[:50]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
            chunk_map[cid] = chunk

    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return [chunk_map[cid] for cid in sorted_ids]


def _mmr_dedup(chunks: list[Any], threshold: float = 0.85) -> list[Any]:
    """Remove near-duplicate chunks using token-overlap similarity.

    Applies a Maximum Marginal Relevance-style deduplication pass over an
    already-ranked list.  Iterates in score order (highest first) and drops
    any chunk whose Jaccard token overlap with an already-kept chunk exceeds
    ``threshold``.

    Only the first 300 characters of each chunk's text are compared, so
    two chunks that share a long common prefix but diverge significantly are
    kept.  This matches the most common form of duplication seen when the
    same Wikipedia paragraph appears in both the vector and BM25 result sets.

    Args:
        chunks:    Ranked list of chunk dicts or RankedChunk objects (index 0 = best score).
                   Each element must have either a 'text' attribute or 'text'/'content' key.
        threshold: Jaccard similarity threshold above which a chunk is
                   considered a near-duplicate.  Default 0.85 removes only
                   very close paraphrases while preserving topical diversity.

    Returns:
        Deduplicated list preserving order (highest-scoring chunk from each
        duplicate cluster is always kept).
    """
    if len(chunks) <= 1:
        return chunks

    seen_texts: list[str] = []
    kept: list[Any] = []

    for chunk in chunks:
        if hasattr(chunk, "text"):
            text = chunk.text[:300]
        else:
            text = chunk.get("text", chunk.get("content", ""))[:300]
        words = set(text.lower().split())
        is_dup = any(
            len(words & set(s.lower().split())) / max(len(words | set(s.lower().split())), 1) > threshold
            for s in seen_texts
        )
        if not is_dup:
            kept.append(chunk)
            seen_texts.append(text)

    dropped = len(chunks) - len(kept)
    if dropped:
        logger.debug("MMR dedup: removed %d near-duplicate chunk(s), %d kept", dropped, len(kept))
    return kept


def _apply_domain_boost(
    chunks: list[dict[str, Any]],
    domain: str,
    factor: float = 1.2,
) -> list[dict[str, Any]]:
    """Multiply the score of chunks whose stored ``domain`` matches the query
    ``domain``. Recall-preserving: no chunk is ever removed.

    A hard equality filter is unsafe here: boosting keeps every chunk
    retrievable while ranking same-domain content higher, so a chunk whose tag
    is missing or older than the vocabulary is demoted rather than dropped.

    R5 — the guard used to read ``domain == "general"``. That literal was the
    only statement anywhere that ``general`` is inert, and it was an accident of
    one comparison rather than a decision: the query vocabulary and the corpus
    tags were four different enumerations, so ``alzheimer`` was equally inert
    and nothing said so at all. The guard now asks
    :func:`mao.domains.scopes_retrieval`, which is the declaration's own
    property. ``UNSCOPED`` — "the classifier could not tell" — scopes nothing by
    declaration; every declared domain, ``general_health`` included, boosts.

    Matching stays EXACT EQUALITY on purpose. Unifying the vocabularies by
    normalising, stemming or aliasing here would leave two vocabularies in place
    and hide the difference inside a comparison, which is the fix R5's pin
    existed to forbid.
    """
    if not scopes_retrieval(domain):
        return chunks
    for chunk in chunks:
        if chunk.get("domain") == domain:
            chunk["score"] = chunk.get("score", 0.5) * factor
    return chunks


def _merge_deduplicate(
    vector_chunks: list[dict[str, Any]],
    graph_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Merge two chunk lists, deduplicating by chunk_id (fallback: text prefix).
    """
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []

    for chunk in vector_chunks + graph_chunks:
        key = chunk.get("chunk_id") or chunk.get("text", "")[:100]
        if key and key not in seen:
            seen.add(key)
            merged.append(chunk)

    return merged


def _apply_both_legs_boost(
    merged: list[dict[str, Any]],
    vector_chunks: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Boost chunks that both the dense and the sparse leg returned.

    Extracted verbatim from the body of `retrieve()` so that a ranking change
    does not require editing the orchestrator. Key derivation (`chunk_id`
    falling back to `text[:50]`), the 0.5 default, the 1.15 factor and the
    mutate-`merged`-in-place semantics are unchanged; `merged` is returned for
    call-site symmetry with `_apply_domain_boost` and is the same list object.
    """
    _vector_ids = {c.get("chunk_id") or c.get("text", "")[:50] for c in vector_chunks}
    _bm25_ids = {c.get("chunk_id") or c.get("text", "")[:50] for c in bm25_results}
    _both = _vector_ids & _bm25_ids
    for chunk in merged:
        cid = chunk.get("chunk_id") or chunk.get("text", "")[:50]
        if cid in _both:
            chunk["score"] = chunk.get("score", 0.5) * 1.15  # 15% boost
    logger.debug("Score-boosted %d chunks that appeared in both vector and BM25 results", len(_both))
    return merged


# ---------------------------------------------------------------------------
# P2-8 candidate fusion over C3 results (Wave 6, C1)
# ---------------------------------------------------------------------------
#
# The functions above are the incumbent's, and the production pipeline still
# calls them. The ones below are the CANDIDATE fusion methods the Wave-6
# benchmark measures. They take and return C3 `RetrievalResult`s, so every input
# carries its scale and every output declares one, and they are pure: no store,
# no model, no global state. Nothing on the request path calls them; a fusion
# candidate reaches production only through P2-12.
#
# R-15. RRF reads ranks only, so it never compares scores across legs - but it
# still requires each input list to be ONE ranking on one scale, or its ranks
# mean nothing. Score-normalised fusion goes further and arithmetically combines
# scores, so the same check is its precondition: each list is normalised within
# itself (never across legs), and the fused score is declared `uncalibrated`
# under one retriever id - comparable with itself and with nothing else.

#: Normalisations for :func:`normalized_fusion`.
MINMAX = "minmax"
ZSCORE = "zscore"
NORMALIZATIONS: frozenset[str] = frozenset({MINMAX, ZSCORE})


#: A candidate's identity in fusion. A C2 chunk id is shared by byte-identical
#: documents (the collection's point key joins the doc id for the same reason), so
#: the chunk id alone would merge two documents into one candidate.
_Key = tuple[str, str]


def _key(result: RetrievalResult) -> _Key:
    return (result.chunk_id, result.doc_id)


class FusionError(ValueError):
    """A fusion input or parameter the method cannot honestly fuse."""


def _require_leg(results: Sequence[RetrievalResult], name: str) -> None:
    """One leg's list: C3 items, ranks 1..n in order, one comparable scale (R-15)."""
    for position, result in enumerate(results):
        if not isinstance(result, RetrievalResult):
            raise FusionError(f"{name}[{position}] is a {type(result).__name__}, not a C3 RetrievalResult")
        if result.rank != position + RANK_BASE:
            raise FusionError(f"{name}[{position}] has rank {result.rank}; a leg's list is ranked 1..n in order")
    require_comparable_scores(results)


def _fused(
    scores: Mapping[_Key, float],
    first_seen: Mapping[_Key, int],
    *,
    score_scale: str,
    retriever_id: str,
) -> tuple[RetrievalResult, ...]:
    """Sort by fused score, ties by first appearance (list order, then rank) - never by hash."""
    order = sorted(scores, key=lambda key: (-scores[key], first_seen[key]))
    return tuple(
        RetrievalResult(
            chunk_id=key[0],
            doc_id=key[1],
            score=scores[key],
            score_scale=score_scale,
            retriever_id=retriever_id,
            rank=rank,
        )
        for rank, key in enumerate(order, start=RANK_BASE)
    )


def weighted_rrf(
    legs: Sequence[tuple[Sequence[RetrievalResult], float]],
    *,
    k: int,
    retriever_id: str = "fusion.rrf",
) -> tuple[RetrievalResult, ...]:
    """Weighted Reciprocal Rank Fusion: ``score(c) = sum_i w_i / (k + rank_i(c))``.

    With every weight 1.0 this is the incumbent :func:`_reciprocal_rank_fusion`
    (same k, same 1-based ranks, same first-appearance tie order), which the
    benchmark checks rather than assumes. Weights must be non-negative and not
    all zero; only their ratio changes the ranking.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise FusionError(f"k must be a non-negative int, got {k!r}")
    if not legs or any(w < 0 or not math.isfinite(w) for _, w in legs) or not any(w > 0 for _, w in legs):
        raise FusionError("weights must be finite, non-negative and not all zero")
    scores: dict[_Key, float] = {}
    first_seen: dict[_Key, int] = {}
    for index, (results, weight) in enumerate(legs):
        _require_leg(results, f"leg {index}")
        for result in results:
            key = _key(result)
            scores[key] = scores.get(key, 0.0) + weight / (k + result.rank)
            first_seen.setdefault(key, len(first_seen))
    return _fused(scores, first_seen, score_scale=RRF, retriever_id=retriever_id)


def _normalise(results: Sequence[RetrievalResult], method: str) -> dict[_Key, float]:
    values = [r.score for r in results]
    if not values:
        return {}
    if method == MINMAX:
        low, high = min(values), max(values)
        span = high - low
        return {_key(r): (1.0 if span == 0 else (r.score - low) / span) for r in results}
    # ZSCORE: distribution-based (Qdrant's DBSF): map [mean - 3sd, mean + 3sd] onto [0, 1], clipped.
    mean = statistics.fmean(values)
    sd = statistics.pstdev(values)
    if sd == 0:
        return {_key(r): 0.5 for r in results}
    low, high = mean - 3 * sd, mean + 3 * sd
    return {_key(r): min(1.0, max(0.0, (r.score - low) / (high - low))) for r in results}


def normalized_fusion(
    legs: Sequence[tuple[Sequence[RetrievalResult], float]],
    *,
    method: str,
    retriever_id: str | None = None,
) -> tuple[RetrievalResult, ...]:
    """Score-normalised fusion (CombSUM): ``score(c) = sum_i w_i * norm_i(score_i(c))``.

    Each leg is normalised WITHIN ITSELF over the list it returned (a candidate a
    leg did not return contributes 0), so no score is ever compared with another
    leg's. ``minmax`` maps the list onto [0, 1]; ``zscore`` is distribution-based
    (mean +/- 3 sd onto [0, 1], clipped - Qdrant's DBSF). The output is
    ``uncalibrated`` under one retriever id: a normalised sum describes this list
    only, and C3 has no scale for it.
    """
    if method not in NORMALIZATIONS:
        raise FusionError(f"unknown normalisation {method!r}; declared: {sorted(NORMALIZATIONS)}")
    if not legs or any(w < 0 or not math.isfinite(w) for _, w in legs) or not any(w > 0 for _, w in legs):
        raise FusionError("weights must be finite, non-negative and not all zero")
    scores: dict[_Key, float] = {}
    first_seen: dict[_Key, int] = {}
    for index, (results, weight) in enumerate(legs):
        _require_leg(results, f"leg {index}")
        for key, value in _normalise(results, method).items():
            scores[key] = scores.get(key, 0.0) + weight * value
        for result in results:
            first_seen.setdefault(_key(result), len(first_seen))
    return _fused(scores, first_seen, score_scale=UNCALIBRATED,
                  retriever_id=retriever_id or f"fusion.{method}")
