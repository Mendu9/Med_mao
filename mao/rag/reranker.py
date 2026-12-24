"""Re-ranks retrieved chunks by clinical relevance before the LLM call."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

# FlagEmbedding import is deferred to _get_reranker() — importing it at module
# level triggers TF+PyTorch init which causes a 3-minute hang on Windows.
FlagReranker = None  # type: ignore[assignment,misc]
_FLAG_AVAILABLE: bool | None = None  # None = not yet checked

from mao.core.config import cfg
from mao.rag.contracts import ContractError, RetrievalResult, require_comparable_scores
from mao.rag.retrieval.scales import RETRIEVER_ID_KEY, SCORE_SCALE_KEY

logger = logging.getLogger(__name__)

_MAX_BATCH = 64  # prevent OOM on large inputs


# Who produced a chunk's score. Thresholds are calibrated against the
# cross-encoder's output and are meaningless against anything else.
CROSS_ENCODER = "cross_encoder"   # bge-reranker, normalize=True -> 0..1
UNCALIBRATED = "uncalibrated"     # upstream retrieval score, scale unknown


@dataclass
class RankedChunk:
    """A document chunk with its relevance score, and who produced it.

    `scorer` exists because `score` alone is ambiguous. The cross-encoder emits
    a normalised 0-1 probability; the passthrough branch below emits whatever
    the retrieval leg produced, and the BM25 leg produces unbounded Okapi scores
    routinely in the 20-30 range. One list could carry both, compared against a
    threshold of 0.10.

    It defaults to UNCALIBRATED so that anything constructing a RankedChunk
    without saying otherwise — including a cache entry written before this field
    existed — cannot accidentally claim calibration it does not have.
    """
    text: str
    score: float
    metadata: dict
    scorer: str = UNCALIBRATED


# Lazy-load: the model is ~2GB, loaded on first call to _get_reranker()
_reranker: "object | None" = None


_reranker_failed: bool = False


def _get_reranker():  # type: ignore[return]
    global _reranker, _reranker_failed, FlagReranker, _FLAG_AVAILABLE
    import os
    if os.getenv("MAO_DISABLE_RERANKER", "0") == "1":
        return None
    if _reranker_failed:
        return None
    # Lazy import — avoids TF+PyTorch init at module load time
    if _FLAG_AVAILABLE is None:
        try:
            from FlagEmbedding import FlagReranker as _FR
            FlagReranker = _FR
            _FLAG_AVAILABLE = True
        except ImportError:
            _FLAG_AVAILABLE = False
    if not _FLAG_AVAILABLE:
        return None
    if _reranker is None:
        from mao.rag import reranker_registry

        try:
            # W5-R49b: load the pinned revision's snapshot, never the name alone -
            # by name, the scoring model is whatever the hub's main is today.
            spec = reranker_registry.spec_for_model(cfg.reranker_model)
            if spec.loader != reranker_registry.LOADER_FLAG_RERANKER:
                # A registered benchmark challenger is not servable through FlagReranker.
                raise reranker_registry.RerankerRegistryError(
                    f"{spec.model_id} is registered with loader {spec.loader!r}; production serves "
                    f"{reranker_registry.LOADER_FLAG_RERANKER!r} rerankers only"
                )
        except reranker_registry.RerankerRegistryError as exc:
            logger.warning("Reranker refused (%s) — using the deterministic fallback", exc)
            _reranker_failed = True
            return None
        try:
            logger.info("Loading reranker model: %s @ %s", spec.model_id, spec.pin.revision)
            snapshot = reranker_registry.pinned_snapshot(spec.model_id, spec.pin.revision)
            _reranker = FlagReranker(str(snapshot), use_fp16=True)
            logger.info("Reranker loaded.")
        except Exception as exc:
            logger.warning("Reranker unavailable (%s) — using score passthrough", exc)
            _reranker_failed = True
            return None
    return _reranker


_UNDECLARED_RETRIEVER = "undeclared"


def _scores_are_one_scale(chunks: list[dict]) -> bool:
    """R-15: may the fallback order *chunks* by their upstream scores?

    Only if :func:`mao.rag.contracts.require_comparable_scores` accepts their C3
    view: one declared scale (``uncalibrated`` additionally one retriever), every
    score a finite number inside that scale's range. A candidate that declares
    nothing is taken as ``uncalibrated`` from one undeclared source, so a list
    from a single undeclared source still sorts (legacy tolerance) while a mix of
    declared and undeclared does not. The view carries placeholder ids on purpose:
    comparability is a property of the scale and the range, not of which chunk.
    A cosine pushed past 1.0 by the in-place boosts fails its range, which is the
    truth - it is no longer a cosine.
    """
    try:
        views = [
            RetrievalResult(
                chunk_id=f"candidate-{position}",
                doc_id="candidate",
                score=chunk["score"],
                score_scale=chunk.get(SCORE_SCALE_KEY, UNCALIBRATED),
                retriever_id=chunk.get(RETRIEVER_ID_KEY, _UNDECLARED_RETRIEVER),
                rank=position + 1,
            )
            for position, chunk in enumerate(chunks)
        ]
        require_comparable_scores(views)
    except (KeyError, ContractError):
        return False
    return True


def _passthrough(chunks: list[dict], k: int) -> list[RankedChunk]:
    """The deterministic no-reranker fallback: the candidates, unscored, best first.

    The score is NOT rescaled. It is marked UNCALIBRATED instead, because there is
    no sound rescaling: min-max over the result set would map the best chunk to
    1.0 however bad it actually is — repairing the appearance and not the defect.

    R-15: the list is sorted by score only when the scores are provably on one
    scale. Otherwise it keeps the order it arrived in, which on the production
    path is the fusion order. It used to sort unconditionally, and the fused list
    mixes raw BM25 (20-30), cosine (<= 1) and the graph leg's placeholder 0.5, so
    the "fallback ranking" was BM25 order with everything else appended.
    """
    ordered = (
        sorted(chunks, key=lambda c: c["score"], reverse=True)
        if _scores_are_one_scale(chunks)
        else list(chunks)
    )
    return [
        RankedChunk(
            text=c.get("text", ""),
            score=c.get("score", 0.0),
            metadata=c,
            scorer=UNCALIBRATED,
        )
        for c in ordered[:k]
    ]


def rerank(
    query: str,
    chunks: list[dict],
    top_k: int | None = None,
) -> list[RankedChunk]:
    """
    Rerank *chunks* against *query* using the cross-encoder.

    Args:
        query:  The user query string.
        chunks: List of dicts, each with at least a "text" key.
                Additional keys (metadata, source, etc.) are preserved.
        top_k:  How many top results to return. Defaults to cfg.reranker_top_k.

    Returns:
        List of RankedChunk sorted by score descending, length = top_k.

    This is a synchronous call (FlagReranker is not async-native).
    Run in a thread executor if called from async context:
        loop.run_in_executor(None, rerank, query, chunks)
    """
    if not chunks:
        return []

    k = top_k if top_k is not None else cfg.reranker_top_k
    reranker = _get_reranker()

    if reranker is None:
        return _passthrough(chunks, k)

    texts = [c.get("text", "") for c in chunks]

    # FlagReranker expects list of [query, passage] pairs
    pairs = [[query, t] for t in texts]

    try:
        _t0 = time.monotonic()
        all_scores: list[float] = []
        for i in range(0, len(pairs), _MAX_BATCH):
            batch = pairs[i : i + _MAX_BATCH]
            raw = reranker.compute_score(batch, normalize=True)
            # Some FlagReranker versions return a scalar float for single-pair batches
            if isinstance(raw, (int, float)):
                raw = [float(raw)]
            all_scores.extend(raw)
        scores: list[float] = all_scores
        elapsed_ms = (time.monotonic() - _t0) * 1000
        logger.debug("Reranker scored %d pairs in %.0fms", len(pairs), elapsed_ms)
        # Release CPU tensor allocations after each inference pass
        import gc as _gc
        _gc.collect()
    except Exception as exc:  # noqa: BLE001
        logger.error("Reranker inference failed: %s", exc)
        return _passthrough(chunks, k)

    ranked = sorted(
        zip(scores, chunks, strict=False),
        key=lambda x: x[0],
        reverse=True,
    )

    return [
        RankedChunk(
            text=chunk.get("text", ""),
            score=float(score),
            metadata=chunk,
            scorer=CROSS_ENCODER,
        )
        for score, chunk in ranked[:k]
    ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sample_chunks = [
        {"text": "GraphRAG combines vector search with knowledge graphs.", "source": "doc1"},
        {"text": "Python is a general-purpose programming language.", "source": "doc2"},
        {"text": "Knowledge graphs store entities and their relationships.", "source": "doc3"},
    ]
    results = rerank("What is GraphRAG?", sample_chunks, top_k=2)
    for r in results:
        print(f"Score={r.score:.4f} | {r.text[:80]}")
