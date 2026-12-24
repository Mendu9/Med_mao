"""D-03 v1 (SR-01) tier 3: when the evidence package cannot be queried, the answer is a refusal.

Owner decision: on ANY package failure the graphrag, clinical and summarizer routes return a
structured refusal ("evidence service unavailable") - no PubMed, no web search, no synthesis, no
provider call of any kind after the failure. A package that WAS queried and returned weak or zero
hits is not a failure: the G7-2 literature supplement on that path is unchanged.

Rule (b)/(d): every fault is injected AT THE CLIENT (the fake cluster's `query_points` or
`get_aliases` raising, a client that cannot be built, an alias that moved), never by replacing
`retrieve` or `native_hybrid_search`; the production retrieval code runs. Every egress decision
(`authorise` at the sinks and at the provider gateway) is recorded, and the provider is the
recorder bound at `gateway.set_provider`, the last seam before the vendor SDK.
"""
from __future__ import annotations

import asyncio
import base64
import io
import threading
from typing import Any

import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from mao.agents import clinical_agent, graphrag_agent, summarizer_agent
from mao.agents.evidence_refusal import EVIDENCE_REFUSAL, REFUSAL_MESSAGE
from mao.core.state import make_initial_state
from mao.providers import gateway
from mao.rag.retrieval import hybrid as hybrid_leg
from mao.rag.vector_store import VectorStoreError
from mao.trust.egress.gateway import RequestProtection, protected_request
from mao.trust.egress.policy import Destination
from tests.rag.reachable_package import reachable_package
from tests.rag.test_promoted_retrieval import _FakeClient
from tests.trust.recorders import RecordingMemory, RecordingProvider

#: Synthetic identifiers - none belongs to a real person.
PATIENT_NAME = "Odile Vantongeren"
MRN = "Z9081726"
IDENTIFIERS = (PATIENT_NAME, "Vantongeren", MRN)
REPORT_LINES = [
    "MEMORY CLINIC REVIEW",
    f"Patient Name: {PATIENT_NAME}",
    f"MRN: {MRN}",
    "Complete heart block, permanent pacemaker in situ.",
    "Donepezil 10mg od commenced.",
    "MMSE 21/30 at review.",
    "Aged 84.",
]
QUESTION = "Is donepezil safe for this patient?"


def _report_pdf_b64() -> str:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    height = 780
    for line in REPORT_LINES:
        pdf.drawString(58, height, line)
        height -= 20
    pdf.save()
    return base64.b64encode(buffer.getvalue()).decode()


class _Faulty(_FakeClient):
    """The fake cluster with a fault: every `query_points` (or `get_aliases`) raises *fault*."""

    def __init__(self, target: str | None, *, query: BaseException | None = None,
                 aliases: BaseException | None = None, fail_first_query_only: bool = False) -> None:
        super().__init__(target)
        self.query_fault, self.alias_fault = query, aliases
        self.fail_first_query_only = fail_first_query_only
        self._lock = threading.Lock()

    def get_aliases(self) -> Any:
        if self.alias_fault is not None:
            self.calls.append("get_aliases:failed")
            raise self.alias_fault
        return super().get_aliases()

    def query_points(self, **kwargs: Any) -> Any:
        with self._lock:
            fault = self.query_fault
            if self.fail_first_query_only:
                self.query_fault = None
        if fault is not None:
            self.calls.append("query_points:failed")
            raise fault
        return super().query_points(**kwargs)


def _unexpected(status: int) -> UnexpectedResponse:
    return UnexpectedResponse(status, "status", b"", httpx.Headers())


#: (id, client factory taking the package collection). Each is a package failure at the client.
CLIENT_FAULTS = [
    ("timeout", lambda c: _Faulty(c, query=TimeoutError("timed out"))),
    ("connection", lambda c: _Faulty(c, query=ConnectionError("refused"))),
    ("response_handling", lambda c: _Faulty(c, query=ResponseHandlingException(httpx.ConnectError("down")))),
    ("unexpected_503", lambda c: _Faulty(c, query=_unexpected(503))),
    ("alias_listing_times_out", lambda c: _Faulty(c, aliases=TimeoutError("timed out"))),
    ("moved_alias", lambda c: _FakeClient("mao_knowledge__dx_decoy0000000")),
]


class Egress:
    """Every egress DECISION (destination, purpose, texts), recorded at the authorise call sites."""

    def __init__(self) -> None:
        self.decisions: list[tuple[str, str, tuple[str, ...]]] = []
        self.web: list[str] = []
        self.pubmed: list[str] = []

    def destinations(self) -> set[str]:
        return {d for d, _, _ in self.decisions}

    def leaked(self, needles: tuple[str, ...]) -> list[str]:
        blob = "\n".join(t for _, _, texts in self.decisions for t in texts)
        return [n for n in needles if n in blob]


@pytest.fixture()
def egress(monkeypatch: pytest.MonkeyPatch) -> Egress:
    import mao.core.web_search as web_search_module
    import mao.providers.gateway as provider_gateway
    import mao.trust.egress.sinks as sinks

    record = Egress()

    def recording(real):  # noqa: ANN001, ANN202
        def authorise(**kwargs: Any) -> Any:
            record.decisions.append((str(kwargs.get("destination")), str(kwargs.get("purpose")),
                                     tuple(str(t) for t in kwargs.get("texts") or ())))
            return real(**kwargs)
        return authorise

    monkeypatch.setattr(sinks, "authorise", recording(sinks.authorise))
    monkeypatch.setattr(provider_gateway, "authorise", recording(provider_gateway.authorise))

    def web(query: str, num_results: int = 5) -> list[dict[str, str]]:
        record.web.append(query)
        return []

    def pubmed(query: str, max_results: int = 5) -> list[dict[str, str]]:
        record.pubmed.append(query)
        return []

    monkeypatch.setattr(graphrag_agent, "_web_search", web)
    monkeypatch.setattr(graphrag_agent, "_live_pubmed_search", pubmed)
    monkeypatch.setattr(web_search_module, "web_search", web)
    monkeypatch.setattr(hybrid_leg, "_sleep", lambda seconds: None)
    return record


@pytest.fixture()
def provider():
    recording = RecordingProvider()
    gateway.set_provider(recording)
    try:
        yield recording
    finally:
        gateway.reset_provider()


def _assert_refused(state: dict[str, Any], *, mode: str) -> None:
    assert state["response"] == REFUSAL_MESSAGE
    assert state["metadata"]["refusal"] == EVIDENCE_REFUSAL and state["metadata"]["mode"] == mode
    assert state["output_blocked"] is True and state["output_blocked_by"] == EVIDENCE_REFUSAL
    assert state.get("retrieved_docs") == [] and state.get("web_results") == []
    assert state.get("_stream_messages") == []
    assert state["metadata"].get("sources") == [] and state["metadata"].get("web_sources") == []


def _assert_nothing_after_the_failure(egress: Egress, provider: RecordingProvider) -> None:
    assert provider.calls == [], "a provider call was made after the package failed"
    assert egress.web == [] and egress.pubmed == [], "a literature fallback ran after the package failed"
    assert egress.destinations() <= {str(Destination.VECTOR_STORE)}, egress.destinations()


# ---------------------------------------------------------------------------
# graphrag
# ---------------------------------------------------------------------------


class TestGraphragRefuses:
    @pytest.mark.parametrize("make_client", [f for _, f in CLIENT_FAULTS], ids=[i for i, _ in CLIENT_FAULTS])
    def test_a_single_query_refuses(self, make_client, egress: Egress, provider: RecordingProvider) -> None:
        state = make_initial_state("Should donepezil be titrated in sinus bradycardia?", "u-d03")
        with reachable_package() as r:
            r.mp.setattr(hybrid_leg, "_read_client", lambda c=make_client(r.package.collection): c)
            with protected_request(RequestProtection(trace_id="d03-graphrag")):
                out = graphrag_agent.graphrag_node(state)
        _assert_refused(out, mode="graphrag")
        assert out["agent_used"] == "graphrag"
        _assert_nothing_after_the_failure(egress, provider)

    def test_a_streamed_request_does_not_defer_a_provider_call(self, egress: Egress,
                                                               provider: RecordingProvider) -> None:
        state = make_initial_state("what does donepezil do?", "u-d03")
        state.update(_want_stream=True, risk_level="low")
        with reachable_package(_Faulty("unused", query=TimeoutError("timed out"))) as r:
            r.client.target = r.package.collection
            out = graphrag_agent.graphrag_node(state)
        _assert_refused(out, mode="graphrag")
        assert out["_stream_messages"] == [] and out.get("_stream_model", "") == ""
        _assert_nothing_after_the_failure(egress, provider)

    def test_one_failing_sub_query_refuses_the_whole_answer(self, egress: Egress,
                                                            provider: RecordingProvider) -> None:
        state = make_initial_state("donepezil and bradycardia and pacemakers", "u-d03")
        state["sub_queries"] = ["donepezil dosing", "bradycardia risk", "pacemaker interaction"]
        with reachable_package(_Faulty("unused", query=_unexpected(400), fail_first_query_only=True)) as r:
            r.client.target = r.package.collection
            out = graphrag_agent.graphrag_node(state)
        assert r.client.calls.count("query_points:failed") == 1
        assert r.client.calls.count("query_points:mao_retrieval") >= 1  # the other sub-queries were served
        _assert_refused(out, mode="graphrag")
        _assert_nothing_after_the_failure(egress, provider)

    def test_every_sub_query_failing_refuses(self, egress: Egress, provider: RecordingProvider) -> None:
        state = make_initial_state("donepezil and bradycardia", "u-d03")
        state["sub_queries"] = ["donepezil dosing", "bradycardia risk"]
        with reachable_package(_Faulty("unused", aliases=ConnectionError("down"))):
            out = graphrag_agent.graphrag_node(state)
        _assert_refused(out, mode="graphrag")
        _assert_nothing_after_the_failure(egress, provider)


# ---------------------------------------------------------------------------
# clinical
# ---------------------------------------------------------------------------


class TestClinicalRefuses:
    @pytest.mark.parametrize("make_client", [f for _, f in CLIENT_FAULTS], ids=[i for i, _ in CLIENT_FAULTS])
    def test_the_report_route_refuses_and_no_patient_text_leaves(self, make_client, egress: Egress,
                                                                  provider: RecordingProvider) -> None:
        memory = RecordingMemory()
        from mao.memory import interface as memory_interface

        memory_interface.set_memory_store(memory)
        try:
            state = make_initial_state(QUESTION, "u-d03")
            state["metadata"] = {"report_b64": _report_pdf_b64()}
            with reachable_package() as r:
                r.mp.setattr(hybrid_leg, "_read_client", lambda c=make_client(r.package.collection): c)
                with protected_request(RequestProtection(trace_id="d03-clinical")):
                    out = clinical_agent.clinical_node(state)
        finally:
            memory_interface.reset_memory_store()
        _assert_refused(out, mode="pdf_report")
        assert out["agent_used"] == "clinical"
        _assert_nothing_after_the_failure(egress, provider)
        assert memory.calls == []
        assert egress.leaked(IDENTIFIERS) == []
        # nothing the caller sent, and nothing of the report, is in what goes back or gets cached
        assert not any(n in repr(out["metadata"]) or n in out["response"] for n in IDENTIFIERS)
        assert out.get("report_card") in (None, {})

    def test_the_text_route_refuses(self, egress: Egress, provider: RecordingProvider) -> None:
        state = make_initial_state(QUESTION, "u-d03")
        with reachable_package(_Faulty("unused", query=ConnectionError("refused"))) as r:
            r.client.target = r.package.collection
            out = clinical_agent.clinical_node(state)
        _assert_refused(out, mode="text_question")
        _assert_nothing_after_the_failure(egress, provider)

    def test_a_client_that_cannot_be_built_refuses(self, egress: Egress, provider: RecordingProvider) -> None:
        def no_credentials() -> Any:
            raise VectorStoreError("VECTOR_BACKEND=qdrant requires QDRANT_CLUSTER_ENDPOINT and QDRANT_API_KEY")

        real_read_client = hybrid_leg._read_client
        state = make_initial_state(QUESTION, "u-d03")
        with reachable_package() as r:
            r.mp.setattr(hybrid_leg, "_read_client", real_read_client)
            r.mp.setattr(hybrid_leg, "_client", None)
            r.mp.setattr(hybrid_leg, "build_qdrant_client", no_credentials)
            out = clinical_agent.clinical_node(state)
        _assert_refused(out, mode="text_question")
        _assert_nothing_after_the_failure(egress, provider)


# ---------------------------------------------------------------------------
# summarizer
# ---------------------------------------------------------------------------


class TestSummarizerRefuses:
    @pytest.mark.parametrize("make_client", [f for _, f in CLIENT_FAULTS], ids=[i for i, _ in CLIENT_FAULTS])
    def test_kb_retrieval_refuses(self, make_client, egress: Egress, provider: RecordingProvider) -> None:
        state = make_initial_state("Summarise what is known about donepezil and bradycardia.", "u-d03")
        with reachable_package() as r:
            r.mp.setattr(hybrid_leg, "_read_client", lambda c=make_client(r.package.collection): c)
            out = summarizer_agent.summarizer_node(state)
        _assert_refused(out, mode="kb_retrieval")
        assert out["agent_used"] == "summarizer"
        _assert_nothing_after_the_failure(egress, provider)

    def test_inline_text_needs_no_package(self, egress: Egress, provider: RecordingProvider) -> None:
        state = make_initial_state("Summarize this: " + "Donepezil is a cholinesterase inhibitor. " * 6, "u-d03")
        with reachable_package(_Faulty("unused", query=TimeoutError("timed out"))):
            out = summarizer_agent.summarizer_node(state)
        assert out["metadata"]["mode"] == "inline" and "refusal" not in out["metadata"]
        assert provider.calls


# ---------------------------------------------------------------------------
# What is NOT a package failure
# ---------------------------------------------------------------------------


class TestWhatIsNotAPackageFailure:
    def test_an_egress_refusal_is_not_turned_into_the_evidence_refusal(self, egress: Egress,
                                                                       provider: RecordingProvider) -> None:
        from mao.trust.egress.gateway import EgressRefused

        def refuse(texts: Any) -> None:
            raise EgressRefused("vector_store/evidence_search: identifier at egress")

        for route in (graphrag_agent.graphrag_node, clinical_agent.clinical_node, summarizer_agent.summarizer_node):
            state = make_initial_state("Summarise donepezil and bradycardia evidence.", "u-d03")
            with reachable_package() as r:
                r.mp.setattr("mao.trust.egress.sinks.authorise_vector_query", refuse)
                # D-03 HA s.2.7: it leaves the node (P04 MEDIUM-2), rather than becoming an answer
                with pytest.raises(EgressRefused):
                    route(state)
            assert state.get("output_blocked_by") != EVIDENCE_REFUSAL, route.__name__
            assert state.get("response") != REFUSAL_MESSAGE, route.__name__
        assert provider.calls == [] and egress.web == [] and egress.pubmed == []

    def test_a_weak_served_result_still_takes_the_g7_2_supplement(self, egress: Egress,
                                                                  provider: RecordingProvider) -> None:
        """The package was queried and served: uncalibrated scores are insufficient, so PubMed and the web
        are consulted exactly as before D-03 v1, and the answer is synthesised."""
        state = make_initial_state("what does donepezil do?", "u-d03")
        with reachable_package() as r:
            out = graphrag_agent.graphrag_node(state)
        assert r.client.calls[-1] == "query_points:mao_retrieval"
        assert "refusal" not in out["metadata"] and out.get("output_blocked") is not True
        assert out["metadata"]["chunks_retrieved"] == 3 and out["metadata"]["rag_sufficient"] is False
        assert egress.pubmed == ["what does donepezil do?"] and egress.web == ["what does donepezil do?"]
        assert provider.calls

    def test_a_served_zero_hit_result_still_takes_the_g7_2_supplement(self, egress: Egress,
                                                                      provider: RecordingProvider) -> None:
        from types import SimpleNamespace

        class Empty(_FakeClient):
            def query_points(self, **kwargs: Any) -> Any:
                self.calls.append("query_points:empty")
                return SimpleNamespace(points=[])

        state = make_initial_state("what does donepezil do?", "u-d03")
        with reachable_package(Empty("unused")) as r:
            r.client.target = r.package.collection
            out = graphrag_agent.graphrag_node(state)
        assert "refusal" not in out["metadata"] and out["metadata"]["chunks_retrieved"] == 0
        assert egress.web and egress.pubmed and provider.calls


# ---------------------------------------------------------------------------
# After the node: the graph, finalisation, the cache and memory
# ---------------------------------------------------------------------------


SUPERVISION_PROMPTS = {"judge.safety", "council.accuracy", "council.hallucination", "council.safety",
                       "domain_supervisor.reconcile", "senior_supervisor.completeness"}
SYNTHESIS_PROMPTS = {"clinical.synthesis", "graphrag.synthesis", "summarizer.synthesis",
                     "summarizer.map", "summarizer.reduce"}


class TestTheRefusalSurvivesTheGraph:
    def test_no_supervisor_repairs_it_and_nothing_is_called_after_it(self, graph_harness, egress: Egress,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
        from mao.api.chat_support import _may_cache_response
        from mao.rag.retriever import retrieve

        monkeypatch.setattr(clinical_agent, "retrieve", retrieve)  # the harness stubs it; D-03 needs the real one
        with reachable_package(_Faulty("unused", query=TimeoutError("timed out"))) as r:
            r.client.target = r.package.collection
            result = graph_harness.invoke("what does donepezil do?", sub_queries=["a", "b"])
        called = {c.prompt_name for c in graph_harness.provider.calls}
        assert result["agent_used"] == "clinical"
        assert result["response"] == REFUSAL_MESSAGE
        assert not called & (SUPERVISION_PROMPTS | SYNTHESIS_PROMPTS), called
        assert result["council_verdict"]["passed"] is True
        assert result["council_verdict"]["skipped"] == EVIDENCE_REFUSAL

        final = graph_harness.finalize(result)
        assert final["response"] == REFUSAL_MESSAGE  # no disclaimer, no "flagged" rewrite
        assert final["output_blocked"] is True and final["output_blocked_by"] == EVIDENCE_REFUSAL
        assert not _may_cache_response(final)
        assert getattr(graph_harness.memory, "written", []) == []
        assert egress.web == [] and egress.pubmed == []

    def test_a_served_answer_still_runs_the_whole_chain(self, graph_harness) -> None:
        """Non-vacuity: the skip is for the refusal only."""
        result = graph_harness.invoke("what does donepezil do?", sub_queries=["a", "b"])
        called = {c.prompt_name for c in graph_harness.provider.calls}
        assert {"judge.safety", "domain_supervisor.reconcile", "senior_supervisor.completeness"} <= called
        assert result["response"] != REFUSAL_MESSAGE


def test_the_refusal_says_unavailable_and_try_again() -> None:
    text = REFUSAL_MESSAGE.lower()
    assert "evidence service is unavailable" in text and "try again later" in text


def test_finalize_does_not_turn_the_refusal_into_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from mao.agents.evidence_refusal import refusal_state
    from mao.api.finalize import finalize_response

    state = refusal_state(make_initial_state("q", "u"), agent="graphrag", mode="graphrag", classification="transient")
    final = asyncio.run(finalize_response(state, "sess-d03"))
    assert final["response"] == REFUSAL_MESSAGE and final["metadata"]["refusal"] == EVIDENCE_REFUSAL
