"""Child-session cases for test_the_network_guard_is_on_by_default.py.

The name does not match ``test_*.py``, so the suite never collects this file. The parent test runs it by path in a
fresh ``pytest`` with no ``-p`` option, and judges the child session's exit status and output. No case touches the
network: a case first asserts the guard is installed, and only then makes the guarded call.
"""
from __future__ import annotations

import socket

import pytest

from scripts.w8_repro import pytest_guard as G


def test_case_guarded_connect_trips() -> None:
    assert G.installed() and socket.socket.connect is G._guarded_connect, "the guard is not installed"
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(G.GuardTrip):
            sock.connect(("203.0.113.7", 9))  # TEST-NET-3: refused by the guard before any I/O
    finally:
        sock.close()


@pytest.mark.network
def test_case_network_marked_runs_unguarded() -> None:
    assert not G.installed(), "a network session must not load the guard"
