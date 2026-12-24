"""D-03 v1 tier 3 (SR-01): the structured refusal when the evidence package cannot be queried.

Owner decision: v1 serves evidence from the cloud package only (tier 1, with a bounded retry). On
ANY package failure - `mao.rag.retrieval.hybrid.PackageUnavailable`, which the retrieval seam
raises for every failure it can see - the graphrag, clinical and summarizer routes answer with this
refusal and nothing else: no PubMed, no web search, no synthesis, no provider call of any kind.
Before v1 each route caught the failure as an empty list, judged an empty list "insufficient" and
went on to live PubMed and web search, producing an answer that looked cited.

The refusal is written by code, never by a model, and it is a refusal end to end:

* ``output_blocked`` / ``output_blocked_by`` - so `apply_output_guardrails` leaves it as it is
  (no clinical disclaimer, no rewrite), `remember_node` does not write it to memory, and
  `mao.api.chat_support._may_cache_response` does not cache it;
* ``metadata["refusal"]`` - what the caller and the UI read to show it as a refusal, not an error
  and not an empty answer; the streamed metadata frame carries it too (`mao.api.sse.meta_payload`);
* empty evidence, web results and ``_stream_messages`` - so the streaming route has no deferred
  provider call to make, and nothing downstream can mistake the refusal for a grounded answer;
* :func:`is_evidence_refusal` - what the supervision chain in `mao.graph` checks to pass the
  refusal through without verifying, reconciling, reviewing or "completing" it (each of those is
  a provider call, and none has anything to judge).

An egress/authorisation refusal (`EgressRefused`) is NOT this: it is not caught here and keeps its
own path (the request's refusal record, then the structured 422).
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

#: The closed refusal token: ``metadata["refusal"]`` and ``output_blocked_by``.
EVIDENCE_REFUSAL = "evidence_service_unavailable"

#: What the user reads. Said plainly: what happened, that nothing was generated, what to do.
REFUSAL_MESSAGE = (
    "The evidence service is unavailable, so this question cannot be answered from the "
    "curated evidence right now. No answer was generated and no other source was consulted. "
    "Please try again later."
)


def refusal_state(state: dict[str, Any], *, agent: str, mode: str, classification: str) -> dict[str, Any]:
    """Write the refusal onto *state* and return it. Called instead of everything after retrieval."""
    logger.warning("agent=%s mode=%s refusing: evidence package unavailable (%s)", agent, mode, classification)
    state["response"] = REFUSAL_MESSAGE
    state["agent_used"] = agent
    state["metadata"] = {
        "refusal": EVIDENCE_REFUSAL,
        "mode": mode,
        "failure_class": classification,
        "chunks_retrieved": 0,
        "sources": [],
        "web_sources": [],
        "uncertainty_flag": False,
    }
    state["retrieved_docs"] = []
    state["web_results"] = []
    state["_stream_messages"] = []
    state["_stream_model"] = ""
    state["_stream_role"] = ""
    state["report_card"] = None
    state["output_blocked"] = True
    state["output_blocked_by"] = EVIDENCE_REFUSAL
    return state


def is_evidence_refusal(state: dict[str, Any] | None) -> bool:
    """Whether *state* carries this refusal (both markers, so neither alone can be spoofed into a skip)."""
    if not state:
        return False
    metadata = state.get("metadata") or {}
    return (state.get("output_blocked") is True and state.get("output_blocked_by") == EVIDENCE_REFUSAL
            and isinstance(metadata, dict) and metadata.get("refusal") == EVIDENCE_REFUSAL)


__all__ = ["EVIDENCE_REFUSAL", "REFUSAL_MESSAGE", "is_evidence_refusal", "refusal_state"]
