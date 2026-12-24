"""P04D 3: reviews of one model run one at a time, every member still runs, and nothing retries underneath ours."""
from __future__ import annotations

import asyncio

import pytest

from mao.agents import llm_council
from mao.core import llm


@pytest.fixture
def calls(monkeypatch):
    """Records (member, how many calls were in flight when it started)."""
    seen: list[tuple[str, int]] = []
    running = 0

    async def review(member, response, context):
        nonlocal running
        seen.append((member, running))
        running += 1
        await asyncio.sleep(0.01)
        running -= 1
        return member, "VERDICT: PASS. Fine.", True

    monkeypatch.setattr(llm_council, "_async_call_agent", review)
    return seen


def test_members_on_one_model_never_overlap_and_all_run(calls) -> None:
    verdict = asyncio.run(llm_council.run_council_async("answer", "ctx"))
    assert sorted(m for m, _ in calls) == ["accuracy", "hallucination", "safety"]
    assert all(running == 0 for _, running in calls)
    assert verdict["passed"] is True


def test_members_on_different_models_run_side_by_side(calls, monkeypatch) -> None:
    monkeypatch.setattr(llm_council, "_model_for", lambda member: "a" if member == "safety" else "b")
    asyncio.run(llm_council.run_council_async("answer", "ctx"))
    assert len(calls) == 3
    assert calls[1][1] == 1, "the second model's first review waited for the first model's"
    assert all(running <= 1 for _, running in calls), "two reviews of one model overlapped"


def test_a_member_cut_off_before_its_verdict_did_not_review(monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(llm_council.gateway, "complete",
                        lambda **k: SimpleNamespace(text="", truncated=True))
    verdict = asyncio.run(llm_council.run_council_async("answer", "ctx"))
    assert verdict["passed"] is False and verdict["blocked_by"] == llm_council.REVIEW_UNAVAILABLE


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_a_dropped_call_is_repeated_twice_and_no_more(monkeypatch, failures) -> None:
    import groq
    import httpx

    from mao.core import retry

    waits: list[float] = []
    monkeypatch.setattr(retry, "TRANSIENT_WAITS", (0.5, 1.0))
    monkeypatch.setattr(retry.time, "sleep", waits.append)
    tries = 0

    def flaky():
        nonlocal tries
        tries += 1
        if tries <= failures:
            raise groq.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        return "ok"

    if failures == 3:
        with pytest.raises(groq.APIConnectionError):
            retry.with_groq_retry(flaky)
    else:
        assert retry.with_groq_retry(flaky) == "ok"
    assert tries == min(failures + 1, 3) and waits == [0.5, 1.0][:failures]


@pytest.mark.parametrize(("kind", "seconds", "expected"), [
    ("bad request", None, 1), ("timeout", None, 1), ("server error", None, 3), ("server error", 0.1, 1)])
def test_only_a_call_dropped_within_the_budget_is_repeated(monkeypatch, kind, seconds, expected) -> None:
    import groq
    import httpx

    from mao.core import retry

    request = httpx.Request("POST", "https://example.invalid")
    error = {
        "bad request": groq.BadRequestError("bad", response=httpx.Response(400, request=request), body=None),
        "timeout": groq.APITimeoutError(request=request),
        "server error": groq.InternalServerError("down", response=httpx.Response(503, request=request), body=None),
    }[kind]
    monkeypatch.setattr(retry, "TRANSIENT_WAITS", (0.5, 1.0))
    monkeypatch.setattr(retry.time, "sleep", lambda wait: None)
    monkeypatch.setattr(retry, "remaining_seconds", lambda: seconds)
    tries = []

    def refused():
        tries.append(1)
        raise error

    with pytest.raises(type(error)):
        retry.with_groq_retry(refused)
    assert len(tries) == expected


def test_one_member_that_cannot_review_still_withholds_and_the_rest_still_run(monkeypatch) -> None:
    ran = []

    async def review(member, response, context):
        ran.append(member)
        return member, "VERDICT: PASS. Fine.", member != "accuracy"

    monkeypatch.setattr(llm_council, "_async_call_agent", review)
    verdict = asyncio.run(llm_council.run_council_async("answer", "ctx"))
    assert sorted(ran) == ["accuracy", "hallucination", "safety"]
    assert verdict["passed"] is False and verdict["blocked_by"] == llm_council.REVIEW_UNAVAILABLE


def test_the_groq_clients_do_not_retry_underneath_our_own_retry(monkeypatch) -> None:
    built = []

    class Client:
        def __init__(self, **kwargs):
            built.append(kwargs)

    import groq

    monkeypatch.setattr(llm, "Groq", Client)
    monkeypatch.setattr(groq, "AsyncGroq", Client)
    monkeypatch.setattr(llm, "_groq_client", None)
    monkeypatch.setattr(llm, "_async_groq_client", None)
    for factory in ("_get_groq_client", "_get_async_groq_client"):
        real = getattr(llm, factory)
        real()
    assert [k["max_retries"] for k in built] == [0, 0]
