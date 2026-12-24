"""D-03 HA s.2.7 (T-31): closes P04 MEDIUM-2.

A policy `EgressRefused` at the vector sink used to be caught by a blanket handler in each agent,
read as "no documents", and answered from live PubMed and the web. It now leaves the node: no
provider, PubMed or web call, and not the "evidence service unavailable" refusal either.
"""
from __future__ import annotations

import base64
import io
from typing import Any

import pytest
from fastapi import HTTPException

from mao.agents import clinical_agent, graphrag_agent, summarizer_agent
from mao.agents.evidence_refusal import EVIDENCE_REFUSAL
from mao.core.state import make_initial_state
from mao.providers import gateway
from mao.rag.retrieval import hybrid as hybrid_leg
from mao.trust.egress.gateway import EgressRefused
from tests.rag.reachable_package import reachable_package
from tests.trust.recorders import RecordingProvider

MESSAGE = "vector_store/evidence_search: purpose not permitted"


@pytest.fixture()
def outbound(monkeypatch: pytest.MonkeyPatch):
    import mao.core.web_search as web_search_module

    calls: list[str] = []
    provider = RecordingProvider()
    monkeypatch.setattr(graphrag_agent, "_web_search", lambda *a, **k: calls.append("web") or [])
    monkeypatch.setattr(graphrag_agent, "_live_pubmed_search", lambda *a, **k: calls.append("pubmed") or [])
    monkeypatch.setattr(web_search_module, "web_search", lambda *a, **k: calls.append("web") or [])
    monkeypatch.setattr(hybrid_leg, "_sleep", lambda s: None)
    gateway.set_provider(provider)
    try:
        yield calls, provider
    finally:
        gateway.reset_provider()


def _pdf() -> str:
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for i, line in enumerate(["MEMORY CLINIC REVIEW", "Complete heart block, permanent pacemaker in situ.",
                              "Donepezil 10mg od commenced.", "MMSE 21/30 at review.", "Aged 84."]):
        pdf.drawString(58, 780 - 20 * i, line)
    pdf.save()
    return base64.b64encode(buffer.getvalue()).decode()


def _state(kind: str) -> dict[str, Any]:
    state = make_initial_state("Summarise donepezil and bradycardia evidence.", "u-ha")
    if kind == "graphrag-pool":
        state["sub_queries"] = ["donepezil dosing", "bradycardia risk", "pacemakers"]
    if kind == "clinical-pdf":
        state["metadata"] = {"report_b64": _pdf()}
    return state


SITES = [
    ("graphrag", graphrag_agent.graphrag_node),
    ("graphrag-pool", graphrag_agent.graphrag_node),
    ("clinical-text", clinical_agent.clinical_node),
    ("clinical-pdf", clinical_agent.clinical_node),
    ("summarizer", summarizer_agent.summarizer_node),
]


@pytest.mark.parametrize("kind, node", SITES, ids=[k for k, _ in SITES])
def test_it_leaves_the_node_and_nothing_else_does(kind, node, outbound) -> None:
    calls, provider = outbound

    def refuse(texts: Any) -> None:
        raise EgressRefused(MESSAGE)

    state = _state(kind)
    with reachable_package() as r:
        r.mp.setattr("mao.trust.egress.sinks.authorise_vector_query", refuse)
        with pytest.raises(EgressRefused):
            node(state)
    assert calls == [] and provider.calls == []
    assert state.get("output_blocked_by") != EVIDENCE_REFUSAL


def test_in_the_pool_a_refusal_wins_over_an_outage(outbound) -> None:
    """One sub-query is refused, the others find the cluster down: the refusal is the outcome."""
    from tests.rag.test_ha_seam import Faulty

    calls, provider = outbound
    import mao.trust.egress.sinks as sinks

    real = sinks.authorise_vector_query

    def refuse_one(texts: Any) -> None:
        if any("bradycardia" in t for t in texts):
            raise EgressRefused(MESSAGE)
        real(texts)

    with reachable_package(Faulty(ConnectionError("down"))) as r:
        r.client.target = r.package.collection
        r.mp.setattr("mao.trust.egress.sinks.authorise_vector_query", refuse_one)
        with pytest.raises(EgressRefused):
            graphrag_agent.graphrag_node(_state("graphrag-pool"))
    assert calls == [] and provider.calls == []


class TestWhatTheCallerGets:
    """`run_graph`, the one place both chat routes invoke the graph."""

    @staticmethod
    def _run(exc: Exception, monkeypatch: pytest.MonkeyPatch) -> HTTPException:
        import asyncio

        from mao.api import invocation

        def explode(*args: Any, **kwargs: Any) -> Any:
            raise exc

        monkeypatch.setattr(invocation, "get_graph", lambda: None)
        monkeypatch.setattr(invocation, "invoke_with_usage", explode)
        with pytest.raises(HTTPException) as caught:
            asyncio.run(invocation.run_graph({"user_query": "q"}, "req-1"))
        return caught.value

    def test_a_policy_refusal_is_a_generic_500(self, monkeypatch) -> None:
        http = self._run(EgressRefused(MESSAGE), monkeypatch)
        assert http.status_code == 500 and MESSAGE not in str(http.detail) and "EgressRefused" not in str(http.detail)

    def test_an_identifier_refusal_is_the_structured_422(self, monkeypatch) -> None:
        from mao.trust.egress.gateway import IdentifierAtEgress

        http = self._run(IdentifierAtEgress(("mrn",), "vector_store", "evidence_search"), monkeypatch)
        assert http.status_code == 422 and http.detail["code"] == "IDENTIFIER_AT_EGRESS"


def test_once_the_answer_is_decided_no_further_sub_query_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    started: list[str] = []

    def retrieve(query: str, **kwargs: Any) -> list:
        started.append(query)
        if query == "q0":
            raise EgressRefused(MESSAGE)
        time.sleep(0.3)
        return []

    monkeypatch.setattr(graphrag_agent, "retrieve", retrieve)
    with pytest.raises(EgressRefused):
        graphrag_agent._retrieve_evidence("q", [f"q{i}" for i in range(12)], "UNSCOPED")
    # 3 workers, plus the one that the failing worker may pick up before the cancellation
    assert len(started) <= 4
