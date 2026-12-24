"""SR-03: a hermetic ``/chat`` through graphrag reaches no live evidence provider.

``hermetic_external`` (tests/conftest.py) faked the encoder, Qdrant, ingestion, DNS, Groq, mem0 and Redis, but not
the two external evidence sources graphrag falls back to when retrieval is insufficient:

    mao/agents/graphrag_agent.py  _live_pubmed_search(user_query)  -> NCBI E-utilities (biopython)
    mao/agents/graphrag_agent.py  _web_search(user_query)          -> Brave, SerpAPI, DuckDuckGo (httpx, ddgs)

Whether those reached the network depended on the machine: on one without ``ddgs``, biopython, ``PUBMED_EMAIL`` or a
search key every provider gave up before any I/O, so the gap stayed invisible to a suite run there. These probes
make the environment the worst case instead (biopython "installed", ``PUBMED_EMAIL`` set) and bind a spy to every
REAL provider leaf still in place, so they fail on any machine while the gap is open, with no live call.

The leaves are the I/O functions BENEATH the two entry points, never the entry points themselves: ``web_search`` and
``live_pubmed_search`` run the egress authorisation at the sink (A-4), and the hermetic fakes must leave that
control running (tests/trust/test_every_sink_is_authorised.py drives it in a hermetic module).

``TestTheProbeCanFail`` is the mutation control: with the real leaves put back, the same request must reach them.
"""
from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

import mao.core.web_search as web_search_module
import mao.data.ingest_pubmed as ingest_pubmed

#: The real provider leaves, captured at collection, before any fixture can replace them.
REAL_LEAVES: dict[str, tuple[types.ModuleType, str, Callable[..., Any]]] = {
    "web:brave": (web_search_module, "_brave_search", web_search_module._brave_search),
    "web:serpapi": (web_search_module, "_serpapi_search", web_search_module._serpapi_search),
    "web:duckduckgo": (web_search_module, "_ddg_search", web_search_module._ddg_search),
    "pubmed:esearch": (ingest_pubmed, "_search_pubmed", ingest_pubmed._search_pubmed),
    "pubmed:efetch": (ingest_pubmed, "_fetch_pubmed_batch", ingest_pubmed._fetch_pubmed_batch),
}

#: A clean clinical question: the sink authorisation passes it, so the fallback really runs.
QUESTION = "Should donepezil be titrated in a patient with sinus bradycardia?"


def _live_entrez() -> types.ModuleType:
    """A stand-in for an installed ``Bio.Entrez``: any use of it is a live NCBI call, and fails the test."""

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a live NCBI E-utilities call was attempted")

    entrez = types.ModuleType("Bio.Entrez")
    entrez.email = None  # type: ignore[attr-defined]
    entrez.esearch = entrez.efetch = entrez.read = refuse  # type: ignore[attr-defined]
    return entrez


@pytest.fixture
def configured_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The worst case for hermeticity: every evidence provider is configured to reach out."""
    bio = types.ModuleType("Bio")
    bio.Entrez = _live_entrez()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "Bio", bio)
    monkeypatch.setitem(sys.modules, "Bio.Entrez", bio.Entrez)  # type: ignore[attr-defined]
    monkeypatch.setattr(ingest_pubmed, "_BIOPYTHON_AVAILABLE", True)
    monkeypatch.setenv("PUBMED_EMAIL", "hermetic-probe@example.org")


@pytest.fixture
def live_calls(monkeypatch: pytest.MonkeyPatch, configured_environment: None) -> Iterator[list[str]]:
    """Wrap every REAL provider leaf that is still bound with a spy that records and returns no results."""
    seen: list[str] = []
    for label, (module, attr, real) in REAL_LEAVES.items():
        if getattr(module, attr) is real:
            def spy(*_args: Any, _label: str = label, **_kwargs: Any) -> list[Any]:
                seen.append(_label)
                return []

            monkeypatch.setattr(module, attr, spy)
    yield seen


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, scripted_provider: Callable[..., Any]) -> Iterator[TestClient]:
    """The real app with the router sending the question to graphrag and retrieval finding nothing."""
    from mao.agents import graphrag_agent
    from mao.api.main import app
    from mao.memory.interface import reset_memory_store, set_memory_store
    from mao.safety import verification
    from tests.trust.recorders import RecordingMemory

    scripted_provider({"router.classify": "graphrag"})
    set_memory_store(RecordingMemory())
    # The vector store is not the seam under test: an empty hit list is what makes graphrag fall back.
    monkeypatch.setattr(graphrag_agent, "retrieve", lambda *a, **k: [])
    monkeypatch.setattr(verification, "check_all_claims", lambda claims, premise: [])
    with TestClient(app) as test_client:
        yield test_client
    reset_memory_store()


def _post_chat(client: TestClient) -> Any:
    return client.post("/chat", json={"query": QUESTION, "user_id": "hermeticity-probe"})


class TestTheHermeticChatReachesNoLiveEvidenceSource:
    def test_no_real_web_or_pubmed_provider_is_called(self, client: TestClient, live_calls: list[str]) -> None:
        response = _post_chat(client)
        assert response.status_code == 200, response.text
        assert live_calls == [], f"a hermetic /chat reached a live evidence provider: {sorted(set(live_calls))}"

    def test_the_fallback_reached_the_hermetic_fakes(
        self, client: TestClient, live_calls: list[str], hermetic_external: dict
    ) -> None:
        """Non-vacuity: the request did fall back to both sources, and the fakes saw it.

        The fakes' log is module-scoped, so only this request's calls are read."""
        before = len(hermetic_external["evidence_calls"])
        assert _post_chat(client).status_code == 200
        calls = hermetic_external["evidence_calls"][before:]
        reached = {call["source"] for call in calls}
        assert {"web", "pubmed"} <= reached, f"the graphrag fallback did not reach both fakes: {sorted(reached)}"
        assert all("donepezil" in call["query"] for call in calls), calls


class TestTheProbeCanFail:
    """Mutation control: put the real leaves back and the same request must reach them."""

    @pytest.fixture
    def real_leaves(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for module, attr, real in REAL_LEAVES.values():
            monkeypatch.setattr(module, attr, real)

    def test_the_spy_sees_the_real_leaves_when_they_are_bound(
        self, client: TestClient, real_leaves: None, live_calls: list[str]
    ) -> None:
        assert _post_chat(client).status_code == 200
        assert {"web:brave", "pubmed:esearch"} <= set(live_calls), (
            f"with the real leaves bound the probe saw {sorted(set(live_calls))}: it is not bound to the right seam"
        )
