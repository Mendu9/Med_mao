"""Owner ruling on the in-image test (2026-12-19): what the first visitor sees during the start-up wait must be a clear
starting message, not an error. On the Space the first page load starts the in-process API, which loads its models
before it accepts a request (about three minutes in the image). Until then the chat tab says the demo is starting,
and a question asked meanwhile gets that message, not "Something went wrong"."""
from __future__ import annotations

import importlib
import threading
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

import deploy.huggingface.space_entrypoint as entry
from app.public_page import SERVICE_ERROR, STARTING

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")
SPACE_VARS = ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY")


def test_the_starting_message_is_plain_and_says_what_works_now() -> None:
    assert "starting" in STARTING.lower() and "minutes" in STARTING
    assert "saved" in STARTING.lower()
    assert not any(word in STARTING.lower() for word in ("error", "wrong", "failed", "sorry"))


class _Alive:
    def is_alive(self) -> bool:
        return True


def test_the_api_is_starting_only_while_its_thread_runs_and_its_port_is_not_yet_open(monkeypatch) -> None:
    monkeypatch.setattr(entry, "_last_start", entry.time.monotonic())
    monkeypatch.setattr(entry, "_api_thread", None)
    assert entry.api_starting() is False
    monkeypatch.setattr(entry, "_api_thread", _Alive())
    monkeypatch.setattr(entry, "port_in_use", lambda port: False)
    assert entry.api_starting() is True
    monkeypatch.setattr(entry, "port_in_use", lambda port: True)
    assert entry.api_starting() is False
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    monkeypatch.setattr(entry, "_api_thread", dead)
    monkeypatch.setattr(entry, "port_in_use", lambda port: False)
    assert entry.api_starting() is False


def test_a_start_that_takes_far_longer_than_expected_is_no_longer_called_starting(monkeypatch) -> None:
    """Review of the in-image fixes, MEDIUM-1: a thread wedged while loading must not read as starting for ever."""
    monkeypatch.setattr(entry, "_api_thread", _Alive())
    monkeypatch.setattr(entry, "port_in_use", lambda port: False)
    monkeypatch.setattr(entry, "_last_start", entry.time.monotonic() - entry.STARTING_SECONDS - 1)
    assert entry.api_starting() is False
    monkeypatch.setattr(entry, "_last_start", entry.time.monotonic() - entry.STARTING_SECONDS + 30)
    assert entry.api_starting() is True
    assert 300 <= entry.STARTING_SECONDS <= 900


@pytest.fixture()
def down(monkeypatch: pytest.MonkeyPatch) -> None:
    """The API refuses connections, as while it loads its models."""
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)

    def refused(*args, **kwargs):
        raise requests.exceptions.ConnectionError("refused")

    monkeypatch.setattr(requests, "post", refused)
    monkeypatch.setattr(requests, "get", refused)
    monkeypatch.setattr(requests.sessions.Session, "request", lambda self, *a, **k: refused())


def _page(starting: bool, monkeypatch) -> AppTest:
    monkeypatch.setattr(entry, "api_starting", lambda: starting)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _infos(at: AppTest) -> list[str]:
    return [str(e.value) for e in at.info]


def test_a_visitor_sees_the_starting_message_while_the_api_starts(down, monkeypatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    assert STARTING in _infos(_page(True, monkeypatch))


def test_no_starting_message_once_the_api_is_up_or_off_a_space(down, monkeypatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    assert STARTING not in _infos(_page(False, monkeypatch))
    monkeypatch.delenv("SPACE_ID")
    assert STARTING not in _infos(_page(True, monkeypatch))


def _ask(starting: bool, monkeypatch) -> str:
    at = _page(starting, monkeypatch)
    at.chat_input[0].set_value("Does dabigatran prevent stroke in atrial fibrillation?").run()
    assert not at.exception, [e.message for e in at.exception]
    return at.session_state["messages"][-1]["content"]


def test_a_question_asked_while_the_api_starts_gets_the_starting_message(down, monkeypatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    answer = _ask(True, monkeypatch)
    assert STARTING in answer and SERVICE_ERROR not in answer


def test_a_refused_connection_after_the_start_is_still_the_service_error(down, monkeypatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    answer = _ask(False, monkeypatch)
    assert SERVICE_ERROR in answer and STARTING not in answer
