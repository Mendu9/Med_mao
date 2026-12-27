"""Release 1.3 review, finding 3: a search whose visitor left keeps its ticket until its work has ended, and its work ends
at the next step. No ticket is ever kept longer."""
from __future__ import annotations

import asyncio
import logging
import threading
import time

import pytest

from mao.api import public_search_route
from mao.core import capacity
from mao.public_search import library, pubmed, rerank, respond
from mao.safety.emergency import Outcome

QUESTION = "Does aspirin prevent recurrent stroke?"


@pytest.fixture()
def slow(monkeypatch):
    """The scorer waits for `go`; PubMed answers at once."""
    study = pubmed.Study("1", "Aspirin for recurrent stroke", "J", "2020", ("Randomized Controlled Trial",),
                         (("CONCLUSIONS", "Aspirin reduced recurrent stroke."),), ())
    go, scored = threading.Event(), []

    def score(question, texts):
        scored.append(1)
        assert go.wait(20)
        return [20.0] * len(texts)

    monkeypatch.setenv("MAO_CAPACITY_CHECK", "1")
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: pubmed.Candidates([study], complete=True))
    monkeypatch.setattr(library, "passages", lambda q: [])
    monkeypatch.setattr(rerank, "_score", score)
    capacity.reset()
    yield go, scored
    go.set()
    _until(lambda: not capacity._in_flight)
    capacity.reset()


def _until(true, seconds: float = 10.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end and not true():
        time.sleep(0.02)
    return bool(true())


def _free() -> int:
    return rerank._slots._value


async def _visit(client: str = "a", leave: str = "") -> list[str]:
    """One visitor, as the route and `ReleaseCapacity` treat one: leaves at the step *leave*."""
    ticket = capacity.admit(client)
    frames: list[str] = []
    try:
        response = await public_search_route.streamed(QUESTION, "r", time.perf_counter(), Outcome(), [], steps=True)
        stream = response.body_iterator
        async for frame in stream:
            frames.append(frame)
            if leave and leave in frame:
                await asyncio.sleep(0.2)
                await stream.aclose()
                break
    finally:
        ticket.release()
    return frames


def test_a_search_that_still_works_keeps_its_ticket_and_a_third_is_refused(slow) -> None:
    go, scored = slow

    async def two() -> None:
        await _visit(leave="rank")
        assert len(capacity._in_flight) == 1 and _free() == 1, "its thread is scoring still"
        await _visit(leave="rank")

    asyncio.run(two())
    assert _until(lambda: len(capacity._in_flight) == 1), "the second one only waited for its turn: it is gone"
    assert _free() == 1, "another visitor can be ranked"
    held = capacity.admit("a")
    with pytest.raises(capacity.CapacityRefused):
        capacity.admit("a")
    held.release()
    go.set()
    assert _until(lambda: not capacity._in_flight and _free() == 2) and len(scored) == 1


def test_another_visitor_is_not_busy_because_of_one_who_left(slow) -> None:
    from mao.public_search import display

    go, _ = slow

    async def visits() -> list[str]:
        for _ in range(2):
            await _visit(leave="rank")
        await asyncio.sleep(0.5)
        other = asyncio.create_task(_visit("b"))
        await asyncio.sleep(0.5)
        go.set()
        return await other

    said = "".join(asyncio.run(visits()))
    assert display.BUSY not in said and "Aspirin for recurrent stroke" in said


def test_a_visitor_who_left_before_the_ranking_is_never_ranked(slow, monkeypatch) -> None:
    _, scored = slow
    at_library = threading.Event()

    def wait(q):
        at_library.set()
        time.sleep(0.6)
        return []

    monkeypatch.setattr(library, "passages", wait)
    asyncio.run(_visit(leave="library"))
    assert at_library.is_set() and _until(lambda: not capacity._in_flight) and scored == []


@pytest.mark.parametrize("error", [RuntimeError("x"), TimeoutError("x")])
def test_the_ticket_comes_back_after_an_error(slow, monkeypatch, error) -> None:
    def fails(q):
        raise error

    monkeypatch.setattr(respond, "answer", fails)
    for _ in range(4):  # more than one visitor may hold at once
        asyncio.run(_visit())
        assert _until(lambda: not capacity._in_flight)


def test_the_ticket_comes_back_after_an_answer_and_after_work_that_never_began(slow) -> None:
    from concurrent.futures import Future

    slow[0].set()
    asyncio.run(_visit())
    assert not capacity._in_flight
    ticket, work = capacity.admit("a"), Future()
    capacity.hold_until(work)
    ticket.release()
    assert len(capacity._in_flight) == 1
    work.cancel()
    assert not capacity._in_flight


def test_nothing_is_left_waiting_when_the_visitor_leaves(slow, caplog) -> None:
    """Finding 7: asyncio said "Task was destroyed but it is pending!" for each."""
    import gc

    async def leaves() -> None:
        await _visit(leave="rank")
        await asyncio.sleep(0)
        assert [t for t in asyncio.all_tasks() if t is not asyncio.current_task()] == []

    with caplog.at_level(logging.ERROR, logger="asyncio"):
        asyncio.run(leaves())
        gc.collect()
    assert "destroyed" not in caplog.text
