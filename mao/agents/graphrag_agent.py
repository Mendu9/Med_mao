"""Retrieves biomedical knowledge and generates grounded answers with source citations."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from mao.agents.evidence_refusal import refusal_state
from mao.agents.quoted_answer import NOT_ANSWERED, compose
from mao.core.context_pool import submit_in_context
from mao.core.state import MAOState
from mao.core.web_search import web_search as _web_search
from mao.domains import UNSCOPED
from mao.memory.mem0_handler import build_system_prompt
from mao.prompts import get_prompt
from mao.providers import gateway
from mao.trust.classes import TrustClass
from mao.trust.egress.policy import EgressPurpose
from mao.providers.registry import ModelRole
from mao.rag.retrieval.hybrid import PackageUnavailable
from mao.rag.retrieval.serving import ServedChunks, note_tier, weakest_of
from mao.rag.evidence_bundle import EXTERNAL, build_bundle, papers_read, render_bundle
from mao.rag.retriever import retrieve

try:
    from mao.data.ingest_pubmed import live_pubmed_search as _live_pubmed_search
except Exception:
    _live_pubmed_search = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Minimum score to treat RAG results as sufficient (no web fallback needed).
# Cosine similarity range is 0.0-1.0; 0.10 is a pragmatic floor that fires
# web search only when the collection truly has no relevant content.
# (bge-reranker scores are 0-1 after normalize=True, but when the reranker is
# disabled the raw cosine similarity is used instead — keep threshold low.)
RAG_CONFIDENCE_THRESHOLD: float = 0.10

# Answer budget. The bound model's analysis channel is paid for on top of this
# by the gateway — see mao/providers/registry.py.
_SYNTHESIS_MAX_TOKENS = 1_200

# Deliberately without the cause: this string becomes the response body. The cause belongs in the log.
_WRITER_FAILED = "I could not generate an answer for this question. Please try again, or rephrase the question."


def _served_identity() -> dict[str, Any]:
    """The package digest and list size the request path serves; unknown -> nothing binds (insufficient)."""
    try:
        from mao.core.config import cfg
        from mao.rag.retrieval.pipeline import promoted_package

        return {"package_digest": promoted_package().digest, "served_k": int(cfg.reranker_top_k)}
    except Exception:  # noqa: BLE001 - an unverifiable package can never be judged sufficient
        return {"package_digest": None, "served_k": -1}


def rag_is_sufficient(ranked_chunks: list, query: str | None = None) -> bool:
    """Whether retrieval covered the question well enough to skip the fallback.

    The threshold is calibrated against the cross-encoder's normalised 0-1
    output. It is applied ONLY to a score the cross-encoder produced.

    A passthrough score — when the reranker is disabled, absent, or failed to
    load — is on an unknown scale. The BM25 leg emits unbounded Okapi scores
    routinely in the 20-30 range, so `27.17 >= 0.10` was true for every such
    query and the PubMed and web fallback could not fire on any of them. It read
    as "the corpus covers this beautifully" when it meant "we cannot tell".

    Unknown confidence resolves toward MORE evidence, not less: an uncalibrated
    score is insufficient, so the fallback runs. The cost of being wrong that way
    is one extra literature search; the other way it is an answer grounded in
    whatever BM25 happened to rank first.

    G7-2 (W7-S1): an uncalibrated list served by the promoted package for ONE query
    (``query`` given) would be judged by a promoted sufficiency policy
    (mao.agents.sufficiency), bound to the package and list size it was calibrated
    on. None is promoted (owner decision S1-E1), so every such list - and any list
    merged from several sub-queries (``query`` None) - stays insufficient.
    """
    from mao.agents.sufficiency import sufficient_for_package
    from mao.rag.reranker import CROSS_ENCODER

    if not ranked_chunks:
        return False
    best = ranked_chunks[0]
    if getattr(best, "scorer", None) != CROSS_ENCODER:
        if query is not None and sufficient_for_package(query, ranked_chunks, **_served_identity()):
            return True
        logger.info(
            "Retrieval confidence is uncalibrated (scorer=%s) — treating as "
            "insufficient so the literature fallback runs",
            getattr(best, "scorer", "unknown"),
        )
        return False
    return best.score >= RAG_CONFIDENCE_THRESHOLD

_CONTEXT_TEMPLATE = """\
--- Retrieved Knowledge ---
{chunks}
--------------------------
"""

def _retrieve_evidence(user_query: str, sub_queries: list[str], domain: str) -> list:
    """The ranked evidence for the question, or for each decomposed sub-query in parallel.

    D-03 v1 (SR-01): a package failure is never an empty list. A single query lets
    `PackageUnavailable` propagate; on the parallel path a package failure in ANY sub-query is
    re-raised once the pool has finished, so the answer is refused rather than built from whichever
    sub-queries happened to be served. Anything else (an egress refusal, a ranking fault) propagates at
    once (D-03 HA s.2.7). The merged list carries the weakest tier any sub-query was served from.
    """
    if len(sub_queries) <= 1:
        return retrieve(user_query, domain=domain)
    served: list[list] = []
    unavailable: PackageUnavailable | None = None
    # P3-CTX-F1: each sub-query runs inside a copy of this request's context, so its
    # egress sinks assert this request's identifiers (and honour its deadline).
    with ThreadPoolExecutor(max_workers=min(3, len(sub_queries))) as pool:
        futures = [submit_in_context(pool, retrieve, sq, top_k=5, domain=domain) for sq in sub_queries]
        try:
            for future in as_completed(futures):
                try:
                    served.append(future.result())
                except PackageUnavailable as exc:
                    unavailable = unavailable or exc
        except BaseException:
            for pending in futures:
                pending.cancel()  # the answer is already decided; start no further sub-query
            raise
    if unavailable is not None:
        raise unavailable
    # Deduplicate by chunk_id and re-sort by score descending
    seen: set[str] = set()
    unique_chunks = []
    for c in sorted((c for chunks in served for c in chunks), key=lambda x: x.score, reverse=True):
        cid = (c.metadata or {}).get("chunk_id", id(c))
        if cid not in seen:
            seen.add(cid)
            unique_chunks.append(c)
    logger.info("Parallel retrieval: %d sub-queries → %d unique chunks", len(sub_queries), len(unique_chunks))
    tier, reason = weakest_of(served)
    return ServedChunks(unique_chunks, tier=tier, reason=reason)


def graphrag_node(state: MAOState) -> MAOState:
    """
    LangGraph node: GraphRAG retrieval + optional web-search fallback + LLM synthesis.

    Memory is not this node's concern. The graph recalls it once before dispatch
    and persists the verified answer once after supervision; this node only
    reads `state["memory_context"]` to inject into the system prompt.
    """
    user_query: str = state["user_query"]
    memory_context: str = state.get("memory_context", "")


    # Step 2: GraphRAG retrieval pipeline
    # If the decomposer produced multiple sub-queries, retrieve in parallel.
    # `domain` comes from the classifier node and must reach retrieve(), or
    # every query is served from the default index.
    domain: str = state.get("domain") or UNSCOPED
    sub_queries: list[str] = state.get("sub_queries", [])
    try:
        ranked_chunks = _retrieve_evidence(user_query, sub_queries, domain)
    except PackageUnavailable as exc:
        # D-03 v1 (SR-01): the evidence package could not be queried. Refuse here - before any
        # literature search, before any provider call. Not an empty list: an empty list is what
        # used to send an outage on to PubMed and the web and back as an answer that looked cited.
        return refusal_state(state, agent="graphrag", mode="graphrag", classification=exc.classification)
    note_tier(state, ranked_chunks)

    # Step 3: Assess confidence — web search supplements when RAG score is low,
    # but we ALWAYS synthesize a response from whatever RAG chunks exist.
    top_score = ranked_chunks[0].score if ranked_chunks else 0.0
    rag_sufficient = rag_is_sufficient(ranked_chunks, query=None if len(sub_queries) > 1 else user_query)
    # Web fallback fires when: no chunks OR top score below floor
    trigger_web = not rag_sufficient
    logger.info(
        "GraphRAG confidence: top_score=%.3f sufficient=%s chunks=%d web_fallback=%s",
        top_score, rag_sufficient, len(ranked_chunks), trigger_web,
    )

    # Step 4: Fallbacks when RAG score is insufficient. Not on the public demo (owner, 2026-12-13): it answers from
    # the library only, so a visitor's question never leaves the app.
    from mao.safety.public_notice import on_public_space

    web_results: list[dict[str, str]] = []
    pubmed_snippets: list[dict[str, str]] = []
    if trigger_web and not on_public_space():
        # 4a: Live PubMed search — higher quality than web for clinical queries
        if _live_pubmed_search is not None:
            try:
                pubmed_snippets = _live_pubmed_search(user_query, max_results=5)
                if pubmed_snippets:
                    logger.info("PubMed live fallback: %d abstracts", len(pubmed_snippets))
            except Exception as exc:  # noqa: BLE001
                logger.debug("PubMed live fallback skipped: %s", type(exc).__name__)

        # 4b: DuckDuckGo/web search as additional supplementary source
        try:
            web_results = _web_search(user_query, num_results=5)
            logger.info("Web search returned %d results for fallback", len(web_results))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Web search fallback failed: %s", type(exc).__name__)

    # Step 5: One evidence bundle. Retrieval returns whole papers; the passages that answer the question
    # are picked here once, and everything after this node (NLI, judge, supervisor, council) reads them.
    bundle = build_bundle(user_query, ranked_chunks, pubmed=pubmed_snippets, web=web_results)
    context_block = _CONTEXT_TEMPLATE.format(chunks=render_bundle(bundle) or "No relevant documents found.")

    # Step 6: LLM generation with citations
    system_prompt = build_system_prompt(
        get_prompt("graphrag.synthesis").template, memory_context
    )
    user_prompt = f"{context_block}\n\nUser question: {user_query}"

    # The history goes to the provider verbatim: the turns on this key are minted by the
    # protected input boundary (ADV15-8) and are not transformed a second time here.
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    messages.extend(state.get("chat_history", [])[-4:])
    messages.append({"role": "user", "content": user_prompt})

    # Which capability this synthesis actually is.
    #
    # When the curated index was insufficient and the answer is being built from
    # live PubMed abstracts and web results, this is synthesis over primary
    # literature, not over the vetted corpus — which is exactly what
    # RESEARCH_SYNTHESIS names. The role previously had no call site at all, so
    # the gateway advertised a capability nothing could request.
    #
    # Both roles resolve to the same model today, so this changes no behaviour
    # now. What it changes is that literature synthesis becomes independently
    # rebindable and independently traceable, which is the point of addressing
    # capabilities rather than models.
    synthesis_role = (
        ModelRole.RESEARCH_SYNTHESIS
        if (pubmed_snippets or web_results)
        else ModelRole.GENERAL_SYNTHESIS
    )

    # Never deferred to the streaming endpoint (P0-1): what the writer returns is not an answer until
    # its quotes have been checked, so there is nothing to stream.
    state["_stream_messages"] = []
    state["_stream_model"]    = ""
    state["_stream_role"]     = ""
    raw = _call_llm_from_messages(messages, role=synthesis_role)
    response = raw if raw == _WRITER_FAILED else compose(raw, bundle) or NOT_ANSWERED

    # Memory is persisted once by the graph's `remember` node, after the
    # supervision chain — so what gets remembered is the verified answer, not
    # this draft.
    state["response"]   = response
    state["agent_used"] = "graphrag"
    # The bundle itself: exactly what the writer was sent, external snippets included.
    state["retrieved_docs"] = bundle
    state["web_results"] = [
        {"title": r.get("title", ""), "url": r.get("href", ""), "body": r.get("body", "")}
        for r in web_results
    ]
    # Only what the answer was written from is listed as its source.
    read, read_urls = papers_read(bundle), {e.url for e in bundle if e.trust_tier == EXTERNAL}
    state["metadata"] = {
        "chunks_retrieved":     len(ranked_chunks),
        "top_rag_score":        round(top_score, 4),
        "rag_sufficient":       rag_sufficient,
        "web_search_triggered": bool(web_results),
        "web_results_count":    len(web_results),
        "top_scores":           [round(c.score, 4) for c in ranked_chunks],
        # Which scorer produced those numbers. Without it a stored `top_score`
        # cannot be interpreted later, because its scale depends on whether the
        # cross-encoder was available on that request.
        "score_scorer":         (
            getattr(ranked_chunks[0], "scorer", "") if ranked_chunks else ""
        ),
        "sources": [
            {
                "chunk_id": (c.metadata or {}).get("chunk_id", "n/a"),
                "source":   (c.metadata or {}).get("source", "unknown"),
                "doc_id":   (c.metadata or {}).get("title", (c.metadata or {}).get("source", "unknown")),
                "score":    round(c.score, 4),
            }
            for c in ranked_chunks
            if str((c.metadata or {}).get("chunk_id") or "") in read
        ],
        "web_sources": [
            {"title": r.get("title", ""), "url": r.get("href", "")}
            for r in web_results
            if r.get("href", "") in read_urls
        ],
    }
    return state


def _call_llm_from_messages(
    messages: list[dict[str, Any]],
    role: ModelRole = ModelRole.GENERAL_SYNTHESIS,
) -> str:
    try:
        done = gateway.complete(
            role=role,
            messages=messages,
            temperature=0.1,
            purpose=EgressPurpose.GENERAL_SYNTHESIS,
            trust_class=TrustClass.SAFE_DERIVED_TEXT,
            max_tokens=_SYNTHESIS_MAX_TOKENS,
        )
        if getattr(done, "truncated", False):
            # Half a reply is not "the passages do not answer".
            logger.error("The writer's reply was cut short")
            return _WRITER_FAILED
        return done.text.strip()
    except Exception as exc:  # noqa: BLE001
        logger.error("GraphRAG LLM call failed: %s", type(exc).__name__)
        return _WRITER_FAILED


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    from mao.core.state import make_initial_state
    state = make_initial_state("What drugs are used to treat Alzheimer's disease?", "user-test")
    state = graphrag_node(state)
    print(state["response"])
    print("\nMetadata:", state["metadata"])
