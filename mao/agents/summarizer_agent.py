"""Summarizer agent: condenses inline text or KB-retrieved content using map-reduce for long inputs."""

from __future__ import annotations

import logging


from mao.agents.evidence_refusal import refusal_state
from mao.core.state import MAOState
from mao.domains import UNSCOPED
from mao.memory.mem0_handler import build_system_prompt
from mao.prompts import get_prompt
from mao.providers import gateway
from mao.trust.classes import TrustClass
from mao.trust.egress.policy import EgressPurpose
from mao.providers.registry import ModelRole
from mao.rag.retrieval.hybrid import PackageUnavailable
from mao.rag.retrieval.serving import note_tier
from mao.rag.evidence_bundle import build_bundle, render_bundle
from mao.rag.retriever import retrieve

logger = logging.getLogger(__name__)

# ~3000 chars ≈ ~750 tokens — safe limit per chunk for mistral context window
_CHUNK_SIZE   = 3000
_CHUNK_OVERLAP = 200

# The map and reduce staging prompts live in the registry too
# ("summarizer.map", "summarizer.reduce"). They are internal scaffolding rather
# than the production summarisation contract, but they still reach a model, and
# prompt text that reaches a model is prompt text the registry should version.


def summarizer_node(state: MAOState) -> MAOState:
    """
    LangGraph node: summarize inline text or retrieved knowledge-base content.
    """
    user_query: str = state["user_query"]
    memory_context: str = state.get("memory_context", "")

    # --- Detect inline text vs. KB-retrieval mode ---
    inline_text = _extract_inline_text(user_query)

    if inline_text:
        source_text = inline_text
        mode = "inline"
    else:
        # Fall back to GraphRAG retrieval, scoped to the classifier's domain.
        try:
            chunks = retrieve(user_query, top_k=5, domain=state.get("domain") or UNSCOPED)
        except PackageUnavailable as exc:  # D-03 v1 (SR-01): a refusal, not "nothing to summarise"
            return refusal_state(state, agent="summarizer", mode="kb_retrieval", classification=exc.classification)
        note_tier(state, chunks)
        # Whole papers come back. The request's one evidence bundle is picked from them, and the
        # checkers read the same passages this summary is written from.
        bundle = build_bundle(user_query, chunks)
        source_text = render_bundle(bundle)
        state["retrieved_docs"] = bundle
        mode = "kb_retrieval"

    if not source_text:
        response = "I couldn't find any text to summarize. Please provide text directly or ask a more specific question."
        state.update({"response": response, "agent_used": "summarizer", "metadata": {"mode": mode}})
        return state

    # --- Map-reduce for long texts ---
    system_prompt = build_system_prompt(
        get_prompt("summarizer.synthesis").template, memory_context
    )

    if mode == "kb_retrieval":
        # Already bounded, and cut nowhere: the checkers read all of it.
        response = _call_llm(system_prompt, f"Summarize the following text:\n\n{source_text}\n\n"
                                            f"Original request: {user_query}")
    elif len(source_text) > _CHUNK_SIZE * 2:
        response = _map_reduce_summarize(source_text, system_prompt)
    else:
        response = _single_pass_summarize(source_text, user_query, system_prompt)


    state["response"]   = response
    state["agent_used"] = "summarizer"
    state["metadata"]   = {
        "mode": mode,
        "source_length": len(source_text),
    }
    return state


def _extract_inline_text(query: str) -> str:
    """
    Heuristic: if the query is long (>300 chars after removing instruction words),
    treat the body as inline text to summarize.

    A production system would use a dedicated extraction prompt.
    """
    # Common summarise preambles to strip
    prefixes = [
        "summarize this:", "summarise this:", "summarize:", "summarise:",
        "give me a tldr of:", "tl;dr:", "tldr:", "condense:", "what are the key points of:",
        "summarize the following:", "summarise the following:",
    ]
    q_lower = query.lower().strip()
    for p in prefixes:
        if q_lower.startswith(p):
            candidate = query[len(p):].strip()
            if len(candidate) > 100:
                return candidate

    # If the whole query is >400 chars and has no question mark near the start,
    # assume the user pasted a document
    if len(query) > 400 and "?" not in query[:80]:
        return query

    return ""


def _single_pass_summarize(text: str, query: str, system_prompt: str) -> str:
    user_prompt = f"Summarize the following text:\n\n{text[:4000]}\n\nOriginal request: {query}"
    return _call_llm(system_prompt, user_prompt)


def _map_reduce_summarize(text: str, system_prompt: str) -> str:
    """
    Split text into chunks → summarize each (map) → combine (reduce).
    Used when the source text exceeds a safe single-pass context length.
    """
    chunks = _split_text(text, _CHUNK_SIZE, _CHUNK_OVERLAP)
    logger.debug("Map-reduce: %d chunks", len(chunks))

    # Map phase
    partial_summaries: list[str] = []
    for i, chunk in enumerate(chunks):
        partial = _call_llm(
            get_prompt("summarizer.map").template,
            f"Section {i + 1}:\n{chunk}",
        )
        partial_summaries.append(f"Section {i + 1} summary:\n{partial}")

    # Reduce phase
    combined = "\n\n".join(partial_summaries)
    return _call_llm(get_prompt("summarizer.reduce").template, combined)


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Simple character-based sliding window splitter."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start >= len(text):
            break
    return chunks


def _call_llm(system_prompt: str, user_prompt: str) -> str:
    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return gateway.complete(
            role=ModelRole.GENERAL_SYNTHESIS,
            messages=messages,
            temperature=0.2,
            purpose=EgressPurpose.GENERAL_SYNTHESIS,
            trust_class=TrustClass.SAFE_DERIVED_TEXT,
            max_tokens=768,
        ).text.strip()
    except Exception as exc:  # noqa: BLE001
        logger.error("Summarizer LLM call failed: %s", exc)
        return f"Summarization failed: {exc}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    from mao.core.state import make_initial_state
    state = make_initial_state(
        "Summarize this: The transformer architecture, introduced in 'Attention is All You Need' "
        "(Vaswani et al., 2017), revolutionized NLP. It relies entirely on self-attention mechanisms "
        "to draw global dependencies between input and output, dispensing with recurrence and "
        "convolutions entirely. The model consists of an encoder and decoder, each composed of "
        "stacked identical layers containing multi-head self-attention and feed-forward sub-layers.",
        "user-test",
    )
    state = summarizer_node(state)
    print(state["response"])
