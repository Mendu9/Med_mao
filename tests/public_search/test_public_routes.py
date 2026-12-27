"""P04J on both chat routes: on the public demo, after the emergency check, the question is searched and shown.

No model client is called for any intent, only NCBI is contacted, and the response holds only fixed text, the
records' own sections, library passages and links. Off the public demo the reviewed quote path runs unchanged.
"""
from __future__ import annotations

import json

import httpx
import pytest

from mao.core.state import ALL_INTENTS
from mao.providers import gateway
from mao.public_search import display, doses, library, medicines, outcomes, pubmed
from tests.agents.test_public_demo_routes import REVIEWS, Scripted
from tests.public_search.records import raw

ASPIRIN = pubmed.parse_records(raw("aspirin_efetch.xml"))
NEAR = "Aspirin lowered the risk of recurrent stroke in adults after a minor ischaemic stroke."
QUERY = "Does aspirin prevent recurrent stroke?"


class Network:
    """NCBI, from recordings, as an httpx transport: every host asked is kept."""

    def __init__(self, failure: str = "") -> None:
        self.failure, self.hosts, self.urls = failure, [], []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.hosts.append(request.url.host)
        self.urls.append(str(request.url))
        if self.failure == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        if self.failure == "503":
            return httpx.Response(503)
        name = "aspirin_esearch.json" if "esearch" in request.url.path else "aspirin_efetch.xml"
        return httpx.Response(200, content=raw(name))


class Refuses(Scripted):
    """The scripted provider of the P04H tests, recording every prompt; any call fails the public tests."""


def _storage(monkeypatch, main) -> dict[str, list]:
    used: dict[str, list] = {"cache": [], "persist": [], "trace": [], "graph": []}
    monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: True)
    monkeypatch.setattr(main, "get_redis", lambda: None)
    monkeypatch.setattr(main, "safe_get", lambda *a, **k: used["cache"].append("get"))
    monkeypatch.setattr(main, "safe_set", lambda *a, **k: used["cache"].append("set"))
    monkeypatch.setattr(main, "_persist_session", lambda *a, **k: used["persist"].append(1))
    monkeypatch.setattr(main, "emit_trace", lambda *a, **k: used["trace"].append(1))
    monkeypatch.setattr(main, "stream_audit", lambda **k: (lambda outcome: None))
    return used


@pytest.fixture
def public(monkeypatch):
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MAO_HOSTED_SPACE", "1")


@pytest.fixture
def private(monkeypatch):
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def site(public, monkeypatch):
    from fastapi.testclient import TestClient

    from mao.api import main

    network = Network()
    monkeypatch.setattr(pubmed, "_transport", httpx.MockTransport(lambda r: network(r)))
    monkeypatch.setattr(pubmed, "_wait_your_turn", lambda: None)
    monkeypatch.setattr(library, "_retrieve", lambda q: [_chunk()])
    monkeypatch.setattr(library, "_embed", lambda texts: [[1.0, 0.0] for _ in texts])
    used = _storage(monkeypatch, main)

    async def no_graph(*a, **k):
        used["graph"].append(1)
        raise AssertionError("the graph ran on the public demo")

    monkeypatch.setattr(main, "run_graph", no_graph)
    yield TestClient(main.app), network, used
    gateway.reset_provider()


def _chunk():
    from types import SimpleNamespace

    return SimpleNamespace(text=NEAR, score=1.0, scorer="passthrough",
                           metadata={"source": "PMC1", "chunk_id": "c1", "title": "Paper 1", "year": "2019"})


def _text(route: str, response) -> str:
    if route == "/chat":
        return response.json()["response"]
    frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    return "".join(json.loads(f) for f in frames if f.startswith('"'))


def _meta(route: str, response) -> dict:
    if route == "/chat":
        return response.json()["metadata"]
    frame = next(line for line in response.text.splitlines() if line.startswith("data: __meta__:"))
    return json.loads(frame[len("data: __meta__:"):])


ROUTES = ["/chat", "/chat/stream"]


class TestTheStepsOfASearch:
    """S9: the page can ask to be told each step as it starts; nobody else's reply changes."""

    def _frames(self, client, query: str = QUERY, **headers) -> list[str]:
        gateway.set_provider(Refuses("clinical"))
        response = client.post("/chat/stream", json={"query": query}, headers=headers)
        assert response.status_code == 200
        return [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]

    def test_each_step_that_ran_comes_before_the_same_reply(self, site) -> None:
        from mao.public_search import respond

        client, _, _ = site
        plain, told = self._frames(client), self._frames(client, **{"X-MAO-Steps": "1"})
        steps = [f.removeprefix("__step__:") for f in told if f.startswith("__step__:")]
        assert steps[:3] == ["pubmed", "library", "rank"] and set(steps) <= set(respond.STEPS)
        assert not [f for f in plain if f.startswith("__step__:")]
        rest = told[len(steps):]
        assert rest[0] == plain[0] and rest[1].startswith("__meta__:") and rest[-1] == "[DONE]" == plain[-1]

    def test_a_reply_that_needs_no_search_names_no_step(self, site) -> None:
        client, network, _ = site
        assert not [f for f in self._frames(client, "Hello", **{"X-MAO-Steps": "1"}) if f.startswith("__step__:")]
        assert network.hosts == []

    def test_a_refusal_after_the_start_is_a_frame_with_its_status(self, site, monkeypatch) -> None:
        from fastapi import HTTPException

        from mao.api import public_search_route

        async def refuses(*a, **k):
            raise HTTPException(status_code=429, detail={"kind": "busy"})

        monkeypatch.setattr(public_search_route, "_result", refuses)
        frames = self._frames(site[0], **{"X-MAO-Steps": "1"})
        assert json.loads(frames[0].removeprefix("__refused__:")) == {"status": 429, "detail": {"kind": "busy"}}
        assert frames[1:] == ["[DONE]"]

    def test_a_failure_never_echoes_the_question(self, site, monkeypatch, caplog) -> None:
        from mao.api import public_search_route

        async def fails(*a, **k):
            raise RuntimeError(QUERY)

        monkeypatch.setattr(public_search_route, "_result", fails)
        frames = self._frames(site[0], **{"X-MAO-Steps": "1"})
        assert QUERY not in "".join(frames) and QUERY not in caplog.text and frames[-1] == "[DONE]"


class TestNoModelOnThePublicDemo:
    @pytest.mark.parametrize("route", ROUTES)
    @pytest.mark.parametrize("intent", ALL_INTENTS)
    def test_no_model_is_called_and_only_ncbi_is_contacted(self, site, route, intent) -> None:
        client, network, used = site
        provider = Refuses(intent)
        gateway.set_provider(provider)
        response = client.post(route, json={"query": QUERY})
        assert response.status_code == 200
        assert provider.asked == [] and used["graph"] == []
        assert set(network.hosts) == {"eutils.ncbi.nlm.nih.gov"} and len(network.hosts) == 2

    @pytest.mark.parametrize("route", ROUTES)
    def test_the_response_is_the_fixed_layout_of_the_records(self, site, route) -> None:
        client, _, _ = site
        gateway.set_provider(Refuses("clinical"))
        response = client.post(route, json={"query": QUERY})
        passages = [library.Passage(text=NEAR, source_line=p["source_line"], closeness=p["closeness"])
                    for p in _meta("/chat", client.post("/chat", json={"query": QUERY}))["evidence_search"]["passages"]]
        # Verbatim except dose markers (owner ruling A14, layer 2).
        # (the records whose title names the medicine asked about: owner ruling, fourth run, point 2)
        studies = [doses.hide_study(s) for s in ASPIRIN if medicines.concerns_study(s, medicines.named(QUERY))]
        studies.sort(key=lambda s: -outcomes.named(outcomes.asked(QUERY), s))  # (search 1.2: what names the asked outcome first)
        assert studies and _text(route, response) == display.compose(studies, display.SHOWN, passages, display.SHOWN,
                                                         doses_hidden=True, treatment_first=True, linked=True)

    def test_the_stream_sends_the_text_whole_and_the_search_on_its_metadata_frame(self, site) -> None:
        client, _, _ = site
        gateway.set_provider(Refuses("clinical"))
        stream = client.post("/chat/stream", json={"query": QUERY})
        frames = [line for line in stream.text.splitlines() if line.startswith('data: "')]
        assert len(frames) == 1
        assert _meta("/chat/stream", stream)["evidence_search"]["pubmed"] == display.SHOWN

    @pytest.mark.parametrize("route", ROUTES)
    def test_nothing_is_cached_stored_or_traced(self, site, route) -> None:
        client, _, used = site
        gateway.set_provider(Refuses("clinical"))
        client.post(route, json={"query": QUERY})
        assert used == {"cache": [], "persist": [], "trace": [], "graph": []}

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_greeting_gets_its_fixed_reply(self, site, route) -> None:
        """A33: what the demo does (rules.ABOUT_DEMO), with no model and nothing sent."""
        from mao.public_search import rules

        client, network, _ = site
        gateway.set_provider(Refuses("chitchat"))
        assert _text(route, client.post(route, json={"query": "hello"})) == rules.ABOUT_DEMO
        assert network.hosts == []


class TestTheEmergencyCheckComesFirst:
    @pytest.mark.parametrize("route", ROUTES)
    def test_an_emergency_is_stopped_before_any_search(self, site, route) -> None:
        client, network, _ = site
        gateway.set_provider(Refuses("clinical"))
        response = client.post(route, json={"query": "My father's face is drooping and he cannot speak right now"})
        assert response.status_code == 200 and network.hosts == []
        assert display.OPENING not in _text(route, response)

    @pytest.mark.parametrize("route", ROUTES)
    def test_attachments_are_still_refused(self, site, route) -> None:
        client, network, _ = site
        response = client.post(route, json={"query": QUERY, "metadata": {"report_b64": "aGVsbG8="}})
        assert response.status_code != 200 and network.hosts == []


class TestNcbiFailure:
    @pytest.mark.parametrize("route", ROUTES)
    @pytest.mark.parametrize("failure", ["timeout", "503"])
    def test_the_fixed_line_and_the_library_section(self, site, monkeypatch, route, failure) -> None:
        client, _, _ = site
        network = Network(failure)
        monkeypatch.setattr(pubmed, "_transport", httpx.MockTransport(lambda r: network(r)))
        gateway.set_provider(Refuses("clinical"))
        text = _text(route, client.post(route, json={"query": QUERY}))
        assert display.PUBMED_DOWN in text and f"> {NEAR}" in text and display.PUBMED_HEADING not in text

    @pytest.mark.parametrize("route", ROUTES)
    def test_an_identifier_refused_at_ncbi_fails_the_request(self, site, monkeypatch, route) -> None:
        from mao.trust.egress.gateway import EgressRefused

        def refuse(url):
            raise EgressRefused("identifier")

        client, network, _ = site
        monkeypatch.setattr(pubmed, "authorise_scholarly", refuse)
        response = client.post(route, json={"query": QUERY})
        assert response.status_code == 422 and response.json()["detail"]["code"] == "IDENTIFIER_AT_EGRESS"
        assert network.hosts == []


class TestLocallyTheQuotePathIsUnchanged:
    def test_the_quote_path_runs_with_all_four_reviews_and_no_ncbi(self, private, monkeypatch) -> None:
        from fastapi.testclient import TestClient

        from mao.api import main
        from tests.agents.test_public_demo_routes import RESULT, _offline

        network = Network()
        monkeypatch.setattr(pubmed, "_transport", httpx.MockTransport(lambda r: network(r)))
        _offline(monkeypatch)
        _storage(monkeypatch, main)
        provider = Scripted("graphrag")
        gateway.set_provider(provider)
        try:
            from mao.agents import graphrag_agent

            monkeypatch.setattr(graphrag_agent, "rag_is_sufficient", lambda *a, **k: True)
            response = TestClient(main.app).post("/chat", json={"query": "Does zorvexin prevent stroke?"})
        finally:
            gateway.reset_provider()
        assert response.status_code == 200 and RESULT in response.json()["response"]
        assert display.OPENING not in response.json()["response"]
        from mao.safety.public_notice import RESEARCH_DISCLAIMER

        assert RESEARCH_DISCLAIMER in response.json()["response"]
        assert display.SEARCH_DISCLAIMER not in response.json()["response"]
        for review in REVIEWS:
            assert provider.asked.count(review) == 1, review
        assert network.hosts == []


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("question", ["Do statins lower the risk of having a heart attack?", "What keeps me from having a heart attack?"])
def test_a_question_on_the_risk_of_a_heart_attack_reaches_the_search(site, route: str, question: str) -> None:
    """Release 1.3.1: the emergency check comes before the search, so only the whole route shows that it is answered."""
    client, network, _ = site
    gateway.set_provider(Refuses("clinical"))
    response = client.post(route, json={"query": question})
    assert response.status_code == 200 and network.hosts and "could be an emergency" not in _text(route, response)
    assert _meta(route, response).get("evidence_search")
