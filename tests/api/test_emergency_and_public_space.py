"""The emergency check and the public Space's attachment refusal, on both chat routes."""
from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from mao.api import main
from mao.safety.public_notice import ATTACHMENTS_REFUSED, BUILT_IN_REPORT_NAME, EMERGENCY_NOTICE

EMERGENCY = "My father's face is drooping and he cannot speak zebrafish"
QUESTION = "What are the signs of a stroke?"
ROUTES = ("/chat", "/chat/stream")
SPACE_VARS = ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE")


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.text = ""

    def emit(self, record: logging.LogRecord) -> None:
        self.text += record.getMessage() + "\n"


@pytest.fixture()
def api(monkeypatch: pytest.MonkeyPatch):
    """The app with the graph, the guardrails' store and the caches replaced. `seen` lists what ran."""
    seen: list[str] = []
    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)

    async def run_graph(state, request_id):
        seen.append("graph")
        seen.append(str(state["chat_history"]))
        return {"response": "An answer.", "agent_used": "graphrag", "intent": "graphrag", "metadata": {}}

    async def finalize(result, request_id):
        return result

    monkeypatch.setattr(main, "run_graph", run_graph)
    monkeypatch.setattr(main, "finalize_response", finalize)
    monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: seen.append("rate") or True)
    monkeypatch.setattr(main, "get_redis", lambda: None)
    monkeypatch.setattr(main, "safe_get", lambda *a, **k: None)
    monkeypatch.setattr(main, "safe_set", lambda *a, **k: None)
    monkeypatch.setattr(main, "_persist_session", lambda *a, **k: seen.append("persist"))
    monkeypatch.setattr(main, "emit_trace", lambda *a, **k: seen.append("trace"))
    monkeypatch.setattr(main, "stream_audit", lambda **k: (lambda outcome: seen.append("audit")))
    return TestClient(main.app), seen


def _text(route: str, response) -> str:
    if route == "/chat":
        return response.json()["response"]
    words = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    return "".join(json.loads(w) for w in words if w.startswith('"'))


@pytest.mark.parametrize("route", ROUTES)
def test_an_emergency_is_answered_before_anything_else_runs_and_leaves_no_words(api, route) -> None:
    client, seen = api
    capture, root = _Capture(), logging.getLogger()
    level = root.level
    root.addHandler(capture)
    root.setLevel(logging.DEBUG)
    try:
        response = client.post(route, json={"query": EMERGENCY})
    finally:
        root.removeHandler(capture)
        root.setLevel(level)
    assert response.status_code == 200
    assert "112" in _text(route, response) and "Note the time" in _text(route, response)
    assert seen == []
    assert "zebrafish" not in capture.text


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("extra", [
    {"query": EMERGENCY + " x" * 5000},
    {"query": EMERGENCY, "metadata": {"report_path": "C:/secret"}},
])
def test_an_emergency_outranks_request_validation(api, route, extra) -> None:
    client, seen = api
    response = client.post(route, json=extra)
    assert response.status_code == 200 and "112" in _text(route, response) and seen == []


@pytest.mark.parametrize("route", ROUTES)
def test_an_ordinary_invalid_request_is_still_refused(api, route) -> None:
    client, _ = api
    assert client.post(route, json={"query": "q" * 9000}).status_code == 422


@pytest.mark.parametrize("route", ROUTES)
def test_an_emergency_outranks_the_rate_limit(api, route, monkeypatch) -> None:
    client, _ = api
    monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: False)
    assert client.post(route, json={"query": EMERGENCY}).status_code == 200
    refused = client.post(route, json={"query": QUESTION})
    assert refused.status_code == 429 and refused.json()["detail"].startswith(EMERGENCY_NOTICE)


@pytest.mark.parametrize("route", ROUTES)
def test_a_stopped_message_goes_no_further_on_the_next_turn_and_the_notice_stays(api, route) -> None:
    client, seen = api
    history = [{"role": "user", "content": EMERGENCY}, {"role": "assistant", "content": "Call now."}]
    text = _text(route, client.post(route, json={"query": "can I give him aspirin", "chat_history": history}))
    assert text.startswith(EMERGENCY_NOTICE)
    assert "graph" in seen and "[]" in seen and not [s for s in seen if "zebrafish" in s or "Call now" in s]


def test_a_client_that_leaves_during_the_notice_is_still_audited() -> None:
    import asyncio

    from mao.api import emergency, sse
    from mao.safety.emergency import NOTICE

    outcomes: list[str] = []

    async def leave() -> None:
        frames = emergency.notice_first(
            NOTICE, sse.chunked_text_stream(text="x", trailer=lambda: "", on_outcome=outcomes.append), outcomes.append)
        await frames.__anext__()
        await frames.aclose()

    asyncio.run(leave())
    assert outcomes == ["cancelled"]


@pytest.mark.parametrize("route", ROUTES)
def test_a_question_about_emergencies_is_answered_under_the_notice(api, route) -> None:
    client, seen = api
    text = _text(route, client.post(route, json={"query": QUESTION}))
    assert text.startswith(EMERGENCY_NOTICE) and "An answer." in text and "graph" in seen


@pytest.mark.parametrize("route", ROUTES)
def test_an_ordinary_question_gets_no_notice(api, route) -> None:
    client, _ = api
    assert _text(route, client.post(route, json={"query": "Does donepezil help memory?"})).strip() == "An answer."


@pytest.mark.parametrize("route", ROUTES)
def test_no_route_logs_the_question(api, route) -> None:
    client, _ = api
    capture, root = _Capture(), logging.getLogger()
    level = root.level
    root.addHandler(capture)
    root.setLevel(logging.DEBUG)
    try:
        client.post(route, json={"query": "Does donepezil help zebrafish memory?"})
    finally:
        root.removeHandler(capture)
        root.setLevel(level)
    assert "query_chars" in capture.text and "zebrafish" not in capture.text


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("marker", SPACE_VARS)
@pytest.mark.parametrize("metadata", [
    {"report_b64": "AAAA"}, {"image_b64": ""}, {"audio_b64": "AAAA"}, {"dicom_b64": "AAAA"},
    {"patient_fields": {"name": "A"}}, {"filename": "letter.pdf"},
    {"filename": BUILT_IN_REPORT_NAME, "report_b64": "AAAA"},
])
def test_a_public_space_refuses_every_attachment(api, route, marker, metadata, monkeypatch) -> None:
    client, seen = api
    monkeypatch.setenv(marker, "owner/space")
    response = client.post(route, json={"query": "Does donepezil help memory?", "metadata": metadata})
    assert response.status_code == 400 and response.json()["detail"] == ATTACHMENTS_REFUSED
    assert seen == []


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("metadata", [{}, {"domain": "stroke"}, {"filename": BUILT_IN_REPORT_NAME}])
def test_a_public_space_still_answers_and_takes_the_invented_report(api, route, metadata, monkeypatch) -> None:
    import httpx

    from mao.public_search import pubmed
    from tests.public_search.test_public_routes import Network

    client, _ = api
    monkeypatch.setenv("SPACE_ID", "owner/space")
    # P04J: on a Space the question is searched in PubMed. NCBI is served from recordings, so nothing leaves the
    # test (P11 M-4: unstubbed, this test sent a live request, and the network guard tripped on it).
    network = Network()
    monkeypatch.setattr(pubmed, "_transport", httpx.MockTransport(lambda r: network(r)))
    monkeypatch.setattr(pubmed, "_wait_your_turn", lambda: None)
    response = client.post(route, json={"query": "Does donepezil help memory?", "metadata": metadata})
    assert response.status_code == 200
    assert set(network.hosts) == {pubmed.HOST}            # the public search ran, and it asked NCBI alone


@pytest.mark.parametrize("route", ROUTES)
def test_an_attachment_is_accepted_off_a_space(api, route) -> None:
    client, seen = api
    response = client.post(route, json={"query": "Summarise this", "metadata": {"report_b64": "AAAA"}})
    assert response.status_code == 200 and "graph" in seen


@pytest.mark.parametrize("route", ROUTES)
def test_a_thousand_long_turns_neither_hold_up_the_route_nor_reach_the_graph(api, route) -> None:
    import time

    client, seen = api
    words = " ".join(f"w{i}x" for i in range(1_500))[:7_900]
    history = [{"role": r, "content": words} for _ in range(500) for r in ("user", "assistant")]
    started = time.perf_counter()
    response = client.post(route, json={"query": QUESTION, "chat_history": history})
    assert response.status_code == 200 and time.perf_counter() - started < 10
    assert "graph" in seen


@pytest.mark.parametrize("route", ROUTES)
def test_the_checks_run_off_the_event_loop(api, route, monkeypatch) -> None:
    import asyncio

    client, _ = api
    on_loop: list[bool] = []
    real = main.emergency.check

    def watched(text):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real(text)

    monkeypatch.setattr(main.emergency, "check", watched)
    monkeypatch.setattr("mao.safety.emergency.check", watched)
    client.post(route, json={"query": QUESTION, "chat_history": [{"role": "user", "content": "hi"}]})
    assert on_loop == [False, False]
