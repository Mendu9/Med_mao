"""SR-03: the network guard is on for every session by default, and the opt-out is marked and explicit.

Until SR-03 the guard (scripts/w8_repro/pytest_guard.py) ran only when a session passed
``-p scripts.w8_repro.pytest_guard``. A plain ``pytest`` was unguarded, so a test that reached the live web passed
quietly. These tests run a fresh child ``pytest``, with no ``-p`` option, over guard_probe_cases.py and check
three things:

* a trip fails that session (exit status 3);
* a ``@pytest.mark.network`` test is skipped there;
* only ``MAO_ALLOW_NETWORK_TESTS=1`` runs it, without the guard and without any unmarked test.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.w8_repro import pytest_guard as G

REPO = Path(__file__).resolve().parents[2]
CASES = "tests/hermeticity/guard_probe_cases.py"


def _child(*args: str, allow_network: bool = False) -> subprocess.CompletedProcess[str]:
    # PYTEST_ADDOPTS could carry the parent's options (e.g. -p) into the child; the child sees only these.
    env = {key: value for key, value in os.environ.items() if key not in ("MAO_ALLOW_NETWORK_TESTS", "PYTEST_ADDOPTS")}
    env["PYTHONIOENCODING"] = "utf-8"
    if allow_network:
        env["MAO_ALLOW_NETWORK_TESTS"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "pytest", CASES, "-q", "-p", "no:cacheprovider", "-rs", *args],
        cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=600, check=False,
    )


def test_this_session_is_guarded(pytestconfig: pytest.Config) -> None:
    assert pytestconfig.pluginmanager.has_plugin("scripts.w8_repro.pytest_guard")
    assert G.installed() and socket.socket.connect is G._guarded_connect


def test_a_plain_pytest_session_fails_on_a_trip() -> None:
    run = _child("-k", "guarded_connect_trips")
    out = run.stdout + run.stderr
    assert "1 passed" in out, out[-2000:]
    assert run.returncode == 3, f"a guard trip did not fail the session (exit {run.returncode}):\n{out[-2000:]}"
    assert "GUARD TRIPPED" in out and "socket to a non-loopback address" in out


def test_a_network_test_is_skipped_by_default() -> None:
    run = _child("-k", "network_marked")
    out = run.stdout + run.stderr
    assert run.returncode == 0 and "1 skipped" in out, out[-2000:]
    assert "MAO_ALLOW_NETWORK_TESTS=1" in out


def test_the_opt_in_runs_only_network_tests_and_without_the_guard() -> None:
    run = _child(allow_network=True)
    out = run.stdout + run.stderr
    assert run.returncode == 0, out[-2000:]
    assert "1 passed" in out and "1 deselected" in out, out[-2000:]


def test_disabling_the_guard_without_the_opt_in_is_refused() -> None:
    """``-p no:<guard>`` silently skipped it; a guarded session without its guard is now a usage error."""
    run = _child("-p", "no:scripts.w8_repro.pytest_guard")
    out = run.stdout + run.stderr
    assert run.returncode == pytest.ExitCode.USAGE_ERROR, out[-2000:]
    assert "network guard is not loaded" in out, out[-2000:]


def test_a_network_session_that_loads_the_guard_is_refused() -> None:
    """The two settings contradict each other: the guard would trip every marked test."""
    run = _child("-p", "scripts.w8_repro.pytest_guard", allow_network=True)
    out = run.stdout + run.stderr
    assert run.returncode == pytest.ExitCode.USAGE_ERROR, out[-2000:]
    assert "cannot be combined" in out, out[-2000:]
