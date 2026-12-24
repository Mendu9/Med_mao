"""The shared thread pool must never stay dead (P04-F1).

`mao/api/executor.py` is a process-global `ThreadPoolExecutor`. Lifespan startup replaces it and
lifespan shutdown tears it down, which is right for a process that then exits. On the Space the API
does **not** own the process: `app.py` runs it on a daemon thread of the Streamlit process, so a
shutdown of the API leaves a live process holding a shut-down pool, and every route that hands work
to it answers 500 for the rest of the Space's life ("cannot schedule new futures after shutdown").

The same mechanism made the suite order-dependent: a test that drove the real lifespan killed the
pool for every later test that built its own app.

`get_executor()` therefore returns a *live* pool: it replaces a pool that has been shut down.
"""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mao.api import executor as ex
from mao.api.routes import records


@pytest.fixture(autouse=True)
def _fresh():
    ex.restart_executor()
    yield
    ex.restart_executor()


def test_a_shut_down_pool_is_replaced_not_returned():
    first = ex.get_executor()
    ex.shutdown_executor(wait=True)
    second = ex.get_executor()
    assert second is not first
    assert second.submit(lambda: 7).result(timeout=5) == 7


def test_the_pool_is_reused_while_it_is_alive():
    assert ex.get_executor() is ex.get_executor()


def test_restart_gives_a_new_pool():
    first = ex.get_executor()
    assert ex.restart_executor() is not first


def test_restart_shuts_the_pool_it_replaces_down(monkeypatch):
    """MEDIUM-5: the previous pool was abandoned, leaking up to 8 threads per replacement.

    `restart_executor` runs on every lifespan startup, and on the Space the API's lifespan can
    run repeatedly inside one long-lived Streamlit process. An abandoned `ThreadPoolExecutor`
    keeps its idle worker threads: nothing joins them, and the interpreter holds them until exit.
    """
    first = ex.get_executor()
    assert not first._shutdown
    second = ex.restart_executor()
    assert second is not first
    assert first._shutdown, "the replaced pool was abandoned without shutdown()"
    assert not second._shutdown
    assert second.submit(lambda: 11).result(timeout=5) == 11


def test_restart_does_not_wait_for_work_in_flight():
    """A lifespan startup must not block on whatever the previous pool was still running."""
    import threading

    release = threading.Event()
    first = ex.get_executor()
    held = first.submit(release.wait)
    try:
        second = ex.restart_executor()          # must return without joining `held`
        assert second is not first
        assert second.submit(lambda: 1).result(timeout=5) == 1
    finally:
        release.set()
        held.result(timeout=5)


def test_the_replaced_pool_is_shut_down_even_when_something_still_holds_it():
    """Why `shutdown(wait=False)` and not "CPython will collect it".

    CPython reclaims an *unreferenced* abandoned `ThreadPoolExecutor` through the weakref its
    worker threads hold, so there the threads do exit once the executor's last reference drops.
    That is the measured bound on the leak, and it is weaker than it first looks - but it is not
    a bound at all while anything still holds a reference to the old pool (a pending future, a
    traceback, a diagnostic that kept it), and it depends on collection timing. Shutting it down
    explicitly is deterministic and does not reason about who else is holding what.
    """
    first = ex.get_executor()
    first.submit(lambda: None).result(timeout=5)
    still_referenced = first
    ex.restart_executor()
    assert still_referenced._shutdown, (
        "the replaced pool stays alive for as long as anything references it"
    )


def test_a_route_still_answers_after_a_lifespan_shutdown(monkeypatch):
    """The failure this prevents: a 500 from every subsequent request, not a 429 or a 404."""
    monkeypatch.setattr(records, "save_feedback", lambda **kw: True)
    monkeypatch.setattr(records, "_feedback_allowed", lambda ip: True)
    app = FastAPI()
    app.include_router(records.router)
    client = TestClient(app)
    ex.shutdown_executor(wait=True)
    resp = client.post("/feedback", json={"session_id": "s1", "thumbs_up": True, "comment": "ok"})
    assert resp.status_code == 200, resp.text
