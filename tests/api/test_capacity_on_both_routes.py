"""P11 1.2 on both chat routes: the emergency check first, then the limiter, then the capacity check; a question that
cannot be covered is refused with 429 and the visitor's message, before the graph runs, and an admitted question's
reservation is released however it ends."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mao.api import main
from mao.core import capacity, rate_limiter

EMERGENCY = "My father's face is drooping and he cannot speak"
QUESTION = "What are the signs of a stroke?"
ROUTES = ("/chat", "/chat/stream")


@pytest.fixture()
def api(monkeypatch: pytest.MonkeyPatch):
    seen: list[str] = []
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE"):
        monkeypatch.delenv(name, raising=False)

    async def run_graph(state, request_id):
        seen.append("graph")
        return {"response": "An answer.", "agent_used": "graphrag", "intent": "graphrag", "metadata": {}}

    async def finalize(result, request_id):
        return result

    monkeypatch.setattr(main, "run_graph", run_graph)
    monkeypatch.setattr(main, "finalize_response", finalize)
    monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: True)
    monkeypatch.setattr(main, "get_redis", lambda: None)
    monkeypatch.setattr(main, "safe_get", lambda *a, **k: None)
    monkeypatch.setattr(main, "safe_set", lambda *a, **k: None)
    monkeypatch.setattr(main, "_persist_session", lambda *a, **k: None)
    monkeypatch.setattr(main, "emit_trace", lambda *a, **k: None)
    monkeypatch.setattr(main, "stream_audit", lambda **k: (lambda outcome: None))
    return TestClient(main.app), seen


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("kind", ["busy", "paused"])
def test_a_question_the_allowance_cannot_cover_is_not_started(api, route, kind, monkeypatch) -> None:
    client, seen = api

    def refuse(client=""):
        raise capacity.CapacityRefused(kind)

    monkeypatch.setattr(main.capacity, "admit", refuse)
    response = client.post(route, json={"query": QUESTION})
    assert response.status_code == 429
    # A refusal keeps the emergency notice a stroke question carries (mao/api/emergency.py), above the message.
    assert response.json()["detail"].endswith(capacity.CapacityRefused(kind).message)
    assert response.headers["retry-after"] == str(capacity.CapacityRefused(kind).retry_after)
    assert seen == []


@pytest.mark.parametrize("route", ROUTES)
def test_the_emergency_check_still_runs_first(api, route, monkeypatch) -> None:
    client, _ = api

    def refuse(client=""):
        raise capacity.CapacityRefused("day")

    monkeypatch.setattr(main.capacity, "admit", refuse)
    response = client.post(route, json={"query": EMERGENCY})
    assert response.status_code == 200 and "112" in response.text


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("fails", [False, True])
def test_an_admitted_question_releases_its_reservation(api, route, fails, monkeypatch) -> None:
    client, seen = api
    tickets: list[capacity.Ticket] = []
    released: list[bool] = []

    class _Ticket(capacity.Ticket):
        def release(self) -> None:
            released.append(True)

    clients: list[str] = []

    def admit(client=""):
        clients.append(client)
        tickets.append(_Ticket(1))
        return tickets[-1]

    monkeypatch.setattr(main.capacity, "admit", admit)
    if fails:
        async def broken(state, request_id):
            raise RuntimeError("graph failed")
        monkeypatch.setattr(main, "run_graph", broken)
    client_ = TestClient(main.app, raise_server_exceptions=False)
    response = client_.post(route, json={"query": QUESTION})
    assert (response.status_code == 200) is (not fails)
    assert len(tickets) == 1 and released == [True]
    assert clients == ["testclient"]                    # admitted per client, by its effective address


@pytest.mark.parametrize("route", ROUTES)
def test_the_daily_cap_says_the_day_is_used_up_not_a_minute(api, route, monkeypatch) -> None:
    client, _ = api
    monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: False)
    monkeypatch.setattr(main, "daily_cap_reached", lambda: True)
    response = client.post(route, json={"query": QUESTION})
    assert response.status_code == 429 and response.json()["detail"].endswith(capacity.DAY_MESSAGE)


def test_daily_cap_reached_reads_the_in_process_count(monkeypatch) -> None:
    monkeypatch.setenv(rate_limiter.DAILY_CAP_ENV, "2")
    monkeypatch.setattr(rate_limiter, "_redis_client", lambda: None)
    rate_limiter.reset_rate_limits()
    try:
        assert not rate_limiter.daily_cap_reached()
        assert rate_limiter.check_rate_limit("u1", "198.51.100.1") and rate_limiter.check_rate_limit("u2", "198.51.100.2")
        assert rate_limiter.daily_cap_reached()
    finally:
        rate_limiter.reset_rate_limits()
