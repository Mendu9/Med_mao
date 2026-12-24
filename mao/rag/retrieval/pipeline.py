"""
mao/rag/retrieval/pipeline.py
-----------------------------
Retrieval orchestration.

`retrieve()` - the request path - executes the PROMOTED retrieval package (P2-12, Wave 7;
`manifests/retrieval_package.manifest.json`): query expansion, one native hybrid query
(dense + native-sparse prefetch fused inside Qdrant, `retrieval.hybrid`), the package's
reranker or the deterministic no-reranker fallback, MMR, top-K. Every component is named by
an immutable identity in the package, which is digest- and C6-verified before first use.

`retrieve_incumbent()` keeps the pre-W7 incumbent below, off the request path: it is what
measurement harnesses re-measure and what a full rollback (reverting the promotion) serves.

The incumbent's 9-step pipeline (Sprint 3 upgrade):
  1. Query expansion    → ontology synonyms via build_synonym_map()
  2. Vector search      → top-N candidates from ChromaDB (dense)
  3. BM25 sparse search → keyword retrieval via rank-bm25 (if available)
  4. RRF merge          → Reciprocal Rank Fusion of dense + sparse lists
  5. Entity extraction  → NER on merged top-N results
  6. Graph traversal    → expand via typed NetworkX edges
  7. Entity search      → metadata filter (preferred) or vector fallback
  8. Final merge+dedup  → combine all sources
  9. Reranker           → bge-reranker-v2-m3, return top-K

Why hybrid vector+graph over pure vector:
  - Vector search misses multi-hop reasoning ("who advised X's advisor?")
  - BM25 catches rare gene/drug names that embeddings dilute
  - Graph traversal surfaces entity neighbours that share no lexical overlap
  - Reranker then filters noise, giving precision on top of graph recall

This module holds step sequencing and cache-key construction and nothing else.
Every retrieval decision lives in the leg that owns it — `dense`, `sparse`,
`fusion` or `graph` — so that a change to one leg does not touch the
orchestrator.

Integration points:
  - agents/graphrag_agent.py  calls retrieve() as its primary operation
  - data/ingest_wikipedia.py  populates the ChromaDB collection this queries
  - rag/graph_builder.py      provides expand_via_graph(), load_graph()
  - rag/ontology_loader.py    provides build_synonym_map()
  - rag/reranker.py           provides rerank()
  - rag/embedder.py           provides embed_query()
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Sequence

from mao.core.config import cfg, CACHE_TTL
from mao.core.query_cache import INCUMBENT_PIPELINE, QueryCache
from mao.domains import UNSCOPED
from mao.rag.embedder import embed_query
from mao.rag.graph_builder import extract_entities, expand_via_graph, load_graph
from mao.rag.reranker import RankedChunk, _passthrough, rerank
from mao.rag.retrieval.dense import _vector_search
from mao.rag.retrieval.fusion import (
    _apply_both_legs_boost,
    _apply_domain_boost,
    _merge_deduplicate,
    _mmr_dedup,
    _reciprocal_rank_fusion,
)
from mao.rag.retrieval.graph import _entity_search, _expand_query
from mao.rag.retrieval.hybrid import NATIVE_FUSIONS
from mao.rag.retrieval.serving import (
    TIER_CLOUD,
    ServedChunks,
    package_failures,
    ranking_faults,
    serve_candidates,
)
from mao.rag.retrieval.sparse import _bm25_search
from mao.rag.retrieval_package import (
    PROMOTED_PACKAGE_PATH,
    RetrievalPackage,
    RetrievalPackageError,
    load_package,
    verify_against_shipped_manifests,
)

_cache = QueryCache(ttl=CACHE_TTL)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stage observation — how §5.3's per-stage numbers are taken off THIS path
# ---------------------------------------------------------------------------
#
# Audit §5.3 requires Recall@k at the FUSION stage reported separately from the
# RERANK stage, plus p50/p95 latency per stage. `retrieve()` returns only the
# final top-K, so neither is visible from outside — and the alternative, a
# benchmark harness that re-implements the stage sequence, would measure a
# pipeline that resembles this one rather than this one. A re-implementation
# that drifts is exactly how a baseline comes to describe nothing.
#
# So the measurement is taken from the production path itself, through an
# observer that is `None` in production and installed only by a benchmark
# runner. When it is `None` this costs one `is None` test per stage and changes
# no behaviour whatsoever; nothing else in the pipeline reads it, and it cannot
# alter a ranking because it is handed the list after that stage has finished
# with it.
#
# Deliberately NOT wrapped in `except`: an observer that fails must fail the run
# loudly. A measurement harness that silently drops a stage produces a number
# with a hole in it, and a number with an unrecorded hole is worse than no
# number — 00_RULES, "Never hide failures".

StageObserver = Callable[[str, Sequence[Any], float], None]

_stage_observer: StageObserver | None = None


def set_stage_observer(observer: StageObserver | None) -> StageObserver | None:
    """Install (or clear) the per-stage observer. Returns the previous one.

    The caller is responsible for restoring the previous observer; the benchmark
    runner does so in a ``finally``. Process-global on purpose: `retrieve()` is
    synchronous and the baseline measurement is serial by rule S1, so a
    per-context binding would add machinery for a concurrency this measurement
    is forbidden to have.
    """
    global _stage_observer
    previous = _stage_observer
    _stage_observer = observer
    return previous


def _observe(stage: str, chunks: Sequence[Any], started: float) -> None:
    if _stage_observer is None:
        return
    _stage_observer(stage, chunks, time.perf_counter() - started)


# ---------------------------------------------------------------------------
# The promoted retrieval package (P2-12, Wave 7) - the request path
# ---------------------------------------------------------------------------

_package: RetrievalPackage | None = None


def promoted_package() -> RetrievalPackage:
    """The promoted package, loaded once and digest-verified; a package that does not verify raises."""
    global _package
    if _package is None:
        package = load_package(PROMOTED_PACKAGE_PATH)
        verify_against_shipped_manifests(package)
        unsupported = []
        if package.fusion.method not in NATIVE_FUSIONS:
            unsupported.append(f"fusion {package.fusion.method!r} (the request path executes native fusion)")
        if package.graph is not None:
            unsupported.append("a graph step (RULE-GRAPH: GraphRAG is not on the promoted path)")
        if package.reranker is not None and package.reranker["model_id"] != cfg.reranker_model:
            unsupported.append(f"reranker {package.reranker['model_id']!r} while cfg loads {cfg.reranker_model!r}")
        if unsupported:
            raise RetrievalPackageError(f"{package.label} cannot be executed here: " + "; ".join(unsupported))
        logger.info("retrieval package %s (%s) loaded", package.label, package.digest[:12])
        _package = package
    return _package


def retrieve(
    query: str,
    top_n: int | None = None,
    top_k: int | None = None,
    domain: str = UNSCOPED,
) -> ServedChunks:
    """Retrieve evidence with the PROMOTED package (``manifests/retrieval_package.manifest.json``).

    query expansion -> one native hybrid query (dense + native-sparse prefetch, fused inside
    Qdrant) -> the package's reranker, or the deterministic no-reranker fallback -> MMR -> top-K.

    ``top_n`` defaults to the package's fusion depth (each leg is read that deep - the depth the
    package was measured at); ``top_k`` to ``cfg.reranker_top_k``. ``domain`` is carried in the
    cache key; it no longer re-weights scores: the legacy soft domain boost was never part of a
    measured package and C2 replays carry no ``domain`` payload (recorded residual).

    D-03 HA: the seam (:mod:`mao.rag.retrieval.serving`) decides the tier, and the returned list
    carries it. ANY package failure no tier can cover raises ``PackageUnavailable``, so ``[]`` only
    ever means the package was queried and matched nothing. ``EgressRefused`` propagates unchanged.
    Only a tier-cloud list is cached: nothing a replica served may outlive its verification.
    """
    _started = time.perf_counter()
    with package_failures():
        package = promoted_package()
    n = top_n or package.fusion.depth
    k = top_k or cfg.reranker_top_k

    # P11: a public Space keeps no question, not even a hash of it with its passages (its privacy notice).
    from mao.safety.public_notice import on_public_space

    cache = not on_public_space()
    sem_key = _cache.make_semantic_key(query, domain=domain, top_k=k, top_n=n)
    sem_cached = _cache.get(sem_key) if cache else None
    if sem_cached is not None:
        logger.debug("Semantic cache hit for query domain=%s", domain)
        return ServedChunks(sem_cached, tier=TIER_CLOUD)

    with ranking_faults():
        expanded_query = _expand_query(query)
    fused, tier, reason = serve_candidates(expanded_query, package, n)
    logger.debug("package %s: %d fused candidates", package.label, len(fused))
    _observe("fusion", fused, _started)

    with ranking_faults():
        ranked = _passthrough(fused, k) if package.reranker is None else rerank(query, fused, top_k=k)
        ranked_deduped = _mmr_dedup(ranked, threshold=0.90)
    _observe("rerank", ranked_deduped, _started)
    # G7-4: [] is never cached (since D-03 v1 a failure raises, so [] is a served zero-hit answer).
    if cache and ranked_deduped and tier == TIER_CLOUD:
        try:
            _cache.set(sem_key, ranked_deduped)
        except Exception:
            pass
    return ServedChunks(ranked_deduped, tier=tier, reason=reason)


# ---------------------------------------------------------------------------
# The incumbent (pre-W7) pipeline - off the request path
# ---------------------------------------------------------------------------
#
# The executable definition of the legacy incumbent configuration (RRF k60 1:1, graph
# expansion, bge-reranker-v2-m3) that the promoted package replaced. No request caller
# reaches it: it is what measurement harnesses re-measure (scripts/run_fusion_ablation,
# scripts/remeasure_incumbent) and what a full rollback (reverting the promotion) serves.


def retrieve_incumbent(
    query: str,
    top_n: int | None = None,
    top_k: int | None = None,
    domain: str = UNSCOPED,
) -> list[RankedChunk]:
    """
    Execute the full 9-step GraphRAG retrieval pipeline (Sprint 3).

    Steps: query expansion → dense vector → BM25 sparse → RRF merge →
           entity extraction → graph traversal → entity search →
           final merge+dedup → reranker.

    Args:
        query:   User query string.
        top_n:   Vector search candidate count (default: cfg.reranker_top_n, env RERANKER_TOP_N=100).
        top_k:   Final results after reranking (default: cfg.reranker_top_k, env RERANKER_TOP_K=10).
        domain:  A declared domain from `mao.domains` — it scopes RANKING, not
                 the index, by boosting same-domain chunks. Defaults to
                 `UNSCOPED`: a caller that did not classify the query gets no
                 domain boost rather than one domain's. The old default was
                 "alzheimer", which no Corpus V1 chunk carries, so this is the
                 same behaviour on the shipped corpus — now by declaration
                 instead of by accident (R5).

    Returns:
        List of RankedChunk objects sorted by reranker score, length <= top_k.
    """
    _started = time.perf_counter()
    import os as _os
    _reranker_off = _os.getenv("MAO_DISABLE_RERANKER", "0") == "1"
    # When the reranker is disabled, fetch more candidates so raw cosine
    # similarity has a bigger pool to pick the best chunks from.
    default_n = 40 if _reranker_off else cfg.reranker_top_n
    n = top_n or default_n
    k = top_k or cfg.reranker_top_k

    # Check semantic cache first (normalized text key — no embedding needed).
    # Both keys carry domain, top_n, top_k, the index version and the reranker
    # fingerprint; QueryCache derives them with hashlib, never the builtin
    # hash(), which is PYTHONHASHSEED-salted and fragmented the cache across
    # gunicorn workers (P1-19, P2-6).
    sem_key = _cache.make_semantic_key(query, domain=domain, top_k=k, top_n=n, pipeline=INCUMBENT_PIPELINE)
    sem_cached = _cache.get(sem_key)
    if sem_cached is not None:
        logger.debug("Semantic cache hit for query domain=%s", domain)
        return sem_cached

    # Also check vector-based cache (falls back when embedding available)
    try:
        query_embedding = embed_query(query)
        cache_key = _cache.make_key(query_embedding, domain=domain, top_n=n, top_k=k, pipeline=INCUMBENT_PIPELINE)
        cached = _cache.get(cache_key)
        if cached is not None:
            logger.debug("Vector cache hit for query domain=%s", domain)
            return cached
    except Exception:
        query_embedding = None
        cache_key = None

    # ------------------------------------------------------------------
    # Step 1: Query expansion — ontology synonyms
    # ------------------------------------------------------------------
    expanded_query = _expand_query(query)
    logger.debug("Step 1 expanded query: %d chars", len(expanded_query))

    # ------------------------------------------------------------------
    # Step 2: Dense vector search → top-N from ChromaDB
    # ------------------------------------------------------------------
    vector_chunks = _vector_search(expanded_query, n)
    logger.debug("Step 2 vector search: %d results", len(vector_chunks))

    # ------------------------------------------------------------------
    # Step 3: BM25 sparse search (degrades to [] if index not built)
    # ------------------------------------------------------------------
    bm25_results = _bm25_search(expanded_query, n=n)
    logger.debug("Step 3 BM25 search: %d results", len(bm25_results))

    # ------------------------------------------------------------------
    # Step 4: RRF merge — combine dense + sparse ranked lists
    # ------------------------------------------------------------------
    if bm25_results:
        merged_after_rrf = _reciprocal_rank_fusion([vector_chunks, bm25_results], k=60)
    else:
        merged_after_rrf = vector_chunks
    logger.debug("Step 4 RRF merge: %d chunks", len(merged_after_rrf))

    # ------------------------------------------------------------------
    # Step 5: Entity extraction on RRF-merged texts
    # NER load can crash (segfault on bad model state) — skip gracefully.
    # ------------------------------------------------------------------
    seed_entities: list[str] = []
    try:
        all_text = " ".join(c.get("text", "") for c in merged_after_rrf[:10])  # cap text length
        seed_entities = [ent for ent, _ in extract_entities(all_text)]
        logger.debug("Step 5 extracted entities: %s", seed_entities[:10])
    except Exception as exc:
        logger.debug("Step 5 entity extraction skipped (%s)", exc)

    # ------------------------------------------------------------------
    # Step 6: Graph traversal → find related entity names
    # ------------------------------------------------------------------
    graph = load_graph()
    expanded_entities: list[str] = []
    if graph.number_of_nodes() > 0 and seed_entities:
        expanded_entities = expand_via_graph(graph, seed_entities, hops=2, max_nodes=30)
    logger.debug("Step 6 expanded %d entity neighbours", len(expanded_entities))

    # ------------------------------------------------------------------
    # Step 7: Fetch ChromaDB chunks mentioning expanded entities
    #         (metadata filter preferred; vector fallback if no entities field)
    # ------------------------------------------------------------------
    graph_chunks: list[dict[str, Any]] = []
    if expanded_entities:
        graph_chunks = _entity_search(expanded_entities, limit=n)
    logger.debug("Step 7 graph-derived chunks: %d", len(graph_chunks))

    # ------------------------------------------------------------------
    # Step 8: Final merge + deduplicate all sources
    # ------------------------------------------------------------------
    merged = _merge_deduplicate(merged_after_rrf, graph_chunks)
    logger.debug("Step 8 merged+deduped: %d chunks", len(merged))

    merged = _apply_both_legs_boost(merged, vector_chunks, bm25_results)

    # Soft domain boost: rank same-domain chunks higher without excluding any.
    # A hard filter is unsafe — a chunk whose tag is missing or older than the
    # vocabulary would be dropped rather than demoted, and recall matters more
    # here than precision. Which labels may scope at all is declared in
    # `mao.domains`, not decided here (R5).
    merged = _apply_domain_boost(merged, domain=domain, factor=1.2)

    # The FUSION stage's output: the candidate list the reranker is about to be
    # given. Observed here rather than after step 4, because everything between
    # is still candidate generation — a document absent from this list is one the
    # reranker cannot recover, which is precisely what §5.3's fusion-stage Recall
    # is asking about.
    _observe("fusion", merged, _started)

    # Step 9: Reranker → top-K
    ranked = rerank(query, merged, top_k=k)

    # Step 9b: MMR deduplication
    ranked_deduped = _mmr_dedup(ranked, threshold=0.90)
    logger.info(
        "GraphRAG pipeline complete: %d → %d → %d final chunks (top_k=%d, after MMR dedup)",
        len(merged),
        len(ranked),
        len(ranked_deduped),
        k,
    )

    # The RERANK stage's output: what the caller receives. Observed before the
    # caches are written so that the observation describes the query that ran.
    _observe("rerank", ranked_deduped, _started)

    # Store in both caches (semantic key is always available; vector key when embedding succeeded)
    try:
        _cache.set(sem_key, ranked_deduped)
    except Exception:
        pass
    if cache_key is not None:
        try:
            _cache.set(cache_key, ranked_deduped)
        except Exception:
            pass

    return ranked_deduped


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    results = retrieve("What is the capital of France?")
    for r in results:
        print(f"[{r.score:.4f}] {r.text[:120]}")

