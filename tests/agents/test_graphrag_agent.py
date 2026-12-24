"""GraphRAG agent tests.

Covers P0-1 (streaming must not bypass verification) and domain-aware
retrieval propagation.
"""
from __future__ import annotations

from unittest.mock import patch

from tests.agents.gateway_stub import _completion

import pytest

from mao.agents import graphrag_agent as ga
from mao.domains import ALZHEIMERS, UNSCOPED
from mao.prompts import get_prompt


#: What the writer is scripted to return, and what its checked form looks like.
WRITTEN = '{"items": [{"label": "[RAG 1]", "quote": "Amyloid beta accumulates in the brain."}]}'
ANSWER = 'What sources in this library say about your question:' + chr(10) * 2 + '> "Amyloid beta accumulates in the brain."' + chr(10) * 2 + '[RAG 1] S. Licence: not recorded.'


class _Chunk:
    def __init__(self, text: str = "Amyloid beta accumulates in the brain.", score: float = 0.9) -> None:
        self.text = text
        self.score = score
        self.metadata = {"chunk_id": text[:6], "source": "s.pdf", "title": "S"}


def _state(**over) -> dict:
    base = {
        "user_query": "what is amyloid?",
        "user_id": "u1",
        "memory_context": "ctx",
        "chat_history": [],
        "sub_queries": [],
        "domain": ALZHEIMERS,
        "metadata": {},
    }
    base.update(over)
    return base


@pytest.fixture()
def stubbed():
    with patch.object(ga, "retrieve", return_value=[_Chunk()]) as retrieve, \
         patch("mao.providers.gateway.complete", return_value=_completion(WRITTEN)) as chat:
        yield {"retrieve": retrieve, "chat": chat}


# ---------------------------------------------------------------------------
# P0-1 — an answer is never deferred to the streaming endpoint
# ---------------------------------------------------------------------------

def test_standard_risk_generates_even_when_streaming(stubbed) -> None:
    out = ga.graphrag_node(_state(_want_stream=True, risk_level="standard"))
    assert out["response"] == ANSWER
    assert not out.get("_stream_messages")


def test_high_risk_generates_even_when_streaming(stubbed) -> None:
    out = ga.graphrag_node(_state(_want_stream=True, risk_level="high"))
    assert out["response"] == ANSWER
    assert not out.get("_stream_messages")


def test_missing_risk_level_generates_even_when_streaming(stubbed) -> None:
    """Fail-safe: an unset risk must never be treated as skip-verification."""
    out = ga.graphrag_node(_state(_want_stream=True))
    assert out["response"] == ANSWER
    assert not out.get("_stream_messages")


def test_low_risk_is_not_deferred_either(stubbed) -> None:
    """P04G: what the writer returns is not an answer until its quotes are checked, so it cannot be streamed."""
    out = ga.graphrag_node(_state(_want_stream=True, risk_level="low"))
    assert out["response"] == ANSWER
    assert not out["_stream_messages"] and not out["_stream_model"]


def test_non_streaming_request_always_generates(stubbed) -> None:
    out = ga.graphrag_node(_state(_want_stream=False, risk_level="low"))
    assert out["response"] == ANSWER
    assert not out.get("_stream_messages")


# ---------------------------------------------------------------------------
# Domain-aware retrieval propagation
# ---------------------------------------------------------------------------

def test_single_query_retrieval_receives_the_domain(stubbed) -> None:
    ga.graphrag_node(_state(domain="stroke"))
    assert stubbed["retrieve"].call_args.kwargs["domain"] == "stroke"


def test_parallel_sub_query_retrieval_receives_the_domain(stubbed) -> None:
    ga.graphrag_node(_state(domain="stroke", sub_queries=["a?", "b?"]))
    assert stubbed["retrieve"].call_count == 2
    for call in stubbed["retrieve"].call_args_list:
        assert call.kwargs["domain"] == "stroke"


def test_missing_domain_falls_back_to_the_default(stubbed) -> None:
    """R5: the fallback is UNSCOPED, not a domain.

    It used to be `"alzheimer"` — a label no Corpus V1 chunk carries — so a
    state with no classifier output silently asked for a boost that could never
    land. `UNSCOPED` says that, instead of looking like a choice.
    """
    state = _state()
    del state["domain"]
    ga.graphrag_node(state)
    assert stubbed["retrieve"].call_args.kwargs["domain"] == UNSCOPED


# ---------------------------------------------------------------------------
# Prompts come from the registry
# ---------------------------------------------------------------------------

def test_system_prompt_comes_from_the_registry(stubbed) -> None:
    ga.graphrag_node(_state(memory_context=""))
    system = stubbed["chat"].call_args.kwargs["messages"][0]["content"]
    assert get_prompt("graphrag.synthesis").template in system


def test_module_holds_no_inline_system_prompt() -> None:
    assert not hasattr(ga, "_GRAPHRAG_SYSTEM")
