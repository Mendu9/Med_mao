"""D-03 HA s.3.3 (T-13b, B-5): one lock. Nothing closes a client in use, and nobody is refused for arriving late."""
from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from mao.rag.retrieval import replica
from mao.rag.retrieval.replica_identity import ReplicaRefused
from tests.rag.local_replica import replica_env


def _in_threads(fn: Any, n: int) -> list[Any]:
    out: list[Any] = []
    start = threading.Barrier(n)

    def run() -> None:
        start.wait()
        try:
            out.append(fn())
        except BaseException as exc:  # noqa: BLE001
            out.append(exc)

    threads = [threading.Thread(target=run) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(out) == n
    return out


def test_stale_arrivals_cause_one_reopen_and_all_are_served(tmp_path) -> None:
    """The reopening thread is not the one that opened it, so this also covers SQLite's thread check."""
    with replica_env(tmp_path) as r:
        now = [replica._clock()]
        r.mp.setattr(replica, "_clock", lambda: now[0])
        now[0] += 10_000
        assert len(r.opened) == 1
        out = _in_threads(lambda: len(replica.replica_search("amyloid", r.package, 10)), 8)
        assert out == [6] * 8
        assert len(r.opened) == 2 and replica._latched is False


def test_an_arrival_during_a_reverification_waits_and_is_served_by_the_new_handle(tmp_path) -> None:
    with replica_env(tmp_path) as r:
        entered, release = threading.Event(), threading.Event()
        real = replica._check_files

        def slow(*args: Any) -> None:
            entered.set()
            assert release.wait(20)
            real(*args)

        r.mp.setattr(replica, "_check_files", slow)
        replica._close_handle()
        results: list[Any] = []

        def ask() -> None:
            results.append(replica.replica_search("amyloid", r.package, 10))

        first, second = threading.Thread(target=ask), threading.Thread(target=ask)
        first.start()
        assert entered.wait(20)
        second.start()
        time.sleep(0.2)
        assert results == []  # it is waiting, not refused
        release.set()
        first.join(20)
        second.join(20)
        assert [len(x) for x in results] == [6, 6] and len(r.opened) == 2


def test_a_query_in_flight_is_never_closed(tmp_path) -> None:
    with replica_env(tmp_path) as r:
        client = r.opened[0].client
        in_query = threading.Event()
        closed_during: list[bool] = []
        query, close = client.query_points, client.close

        def slow_query(**kw: Any) -> Any:
            in_query.set()
            time.sleep(0.3)
            out = query(**kw)
            in_query.clear()
            return out

        def spying_close() -> None:
            closed_during.append(in_query.is_set())
            close()

        client.query_points, client.close = slow_query, spying_close
        t = threading.Thread(target=lambda: replica.replica_search("amyloid", r.package, 10))
        t.start()
        assert in_query.wait(10)
        r.mp.setattr(replica, "_stale", lambda package: True)
        assert len(replica.replica_search("amyloid", r.package, 10)) == 6
        t.join(10)
        assert closed_during and closed_during[0] is False


def test_a_request_waiting_while_another_latches_it_is_refused(tmp_path) -> None:
    """The first request's fault is gone by the time the second gets the lock; it must not be served anyway."""
    with replica_env(tmp_path) as r:
        entered, release = threading.Event(), threading.Event()
        real, calls = replica._check_files, []

        def fails_once(*args: Any) -> None:
            calls.append(args)
            if len(calls) > 1:
                return real(*args)
            entered.set()
            assert release.wait(20)
            raise OSError("one read error")

        r.mp.setattr(replica, "_check_files", fails_once)
        replica._close_handle()
        results: list[Any] = []

        def ask() -> None:
            try:
                results.append(replica.replica_search("amyloid", r.package, 10))
            except ReplicaRefused as exc:
                results.append(str(exc))

        first, second = threading.Thread(target=ask), threading.Thread(target=ask)
        first.start()
        assert entered.wait(20)
        second.start()
        time.sleep(0.3)  # past the unlocked latch check, waiting on the lock
        release.set()
        first.join(20)
        second.join(20)
        assert sorted(results) == ["latched", "verification failed"] and len(calls) == 1


def test_a_wait_timeout_refuses_once_and_latches_nothing(tmp_path) -> None:
    with replica_env(tmp_path) as r:
        r.mp.setenv(replica.WAIT_ENV, "0.05")
        with replica._lock:
            with pytest.raises(ReplicaRefused, match="busy"):
                replica.replica_search("amyloid", r.package, 10)
        assert replica._latched is False
        assert len(replica.replica_search("amyloid", r.package, 10)) == 6


def test_a_failed_query_refuses_once_and_latches_nothing(tmp_path) -> None:
    def broken(**kw: Any) -> Any:
        raise RuntimeError("SECRET")

    with replica_env(tmp_path) as r:
        client = r.opened[0].client
        good, client.query_points = client.query_points, broken
        with pytest.raises(ReplicaRefused) as caught:
            replica.replica_search("amyloid", r.package, 10)
        assert "SECRET" not in str(caught.value) and caught.value.__cause__ is None
        client.query_points = good
        assert replica._latched is False and len(replica.replica_search("amyloid", r.package, 10)) == 6
        assert not replica._lock.locked()
