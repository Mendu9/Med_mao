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


# Search 1.2: what is answered by rule is answered while the demo starts; only a search waits.

@pytest.mark.parametrize("question,said", (
    ("What is the emergency number in Germany?", "112"), ("Should I take aspirin after my stroke?", "pharmacist"),
    ("What is Med MAO?", "This demo searches"), ("How do I bake a cake?", "nothing was searched"),
    ("My father cannot speak and his face is drooping right now", "emergency"),
))
def test_a_fixed_reply_is_given_while_the_api_starts(question, said, down, monkeypatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    at = _page(True, monkeypatch)
    at.chat_input[0].set_value(question).run()
    text = at.session_state["messages"][-1]["content"]
    assert said in text and STARTING not in text


def test_library_results_stay_on_the_page_when_pubmed_fails(monkeypatch) -> None:
    from mao.public_search import display, library, pubmed, respond

    def failed(*_args, **_kwargs):
        raise pubmed.PubMedUnavailable("down")

    passage = "Exercise after a stroke improved walking speed in the reviewed trials."
    kept = library.Passage(text=passage, source_line="Reviewed library", closeness=0.95)
    monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setattr(respond, "_search_pubmed", failed)
    monkeypatch.setattr(respond, "_library_section", lambda _q: ([kept], display.SHOWN))
    out = respond.answer("Does exercise after a stroke improve walking?")

    class Reply:
        status_code = 200

        def raise_for_status(self): ...
        def json(self): return out
        def iter_lines(self):
            import json
            return iter([f"data: {json.dumps(out['response'])}", f"data: __meta__:{json.dumps(out)}", "data: [DONE]"])
        def __enter__(self): return self
        def __exit__(self, *_): ...

    monkeypatch.setattr(requests, "post", lambda *a, **k: Reply())
    at = _page(False, monkeypatch)
    at.chat_input[0].set_value("Does exercise after a stroke improve walking?").run()
    text = at.session_state["messages"][-1]["content"]
    assert display.PUBMED_DOWN in text and passage in text


def test_a_saved_search_does_not_call_its_open_abstract_collapsed() -> None:
    from app.streamlit_app import _as_saved
    from mao.public_search import saved

    texts = [_as_saved(e["response"]) for e in saved.load().searches]
    assert any("also shown below the answer" in t for t in texts) and not any("collapsed" in t for t in texts)
