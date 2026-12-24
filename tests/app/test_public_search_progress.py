"""Owner ruling on the tuning (2026-12-18), point 1: while the public demo searches PubMed and ranks the studies, the
chat shows a line saying so, and the answer replaces it. The local build shows no such line.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import requests
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from mao.public_search.display import SEARCHING

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")
ANSWER = "Studies found in PubMed."


@pytest.fixture()
def events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    seen: list[str] = []
    markdown = DeltaGenerator.markdown

    def spy(self, body, *args, **kwargs):
        seen.append(str(body))
        return markdown(self, body, *args, **kwargs)

    class _Stream:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            seen.append("<first frame>")
            yield f"data: {ANSWER}"
            yield "data: [DONE]"

    monkeypatch.setattr(DeltaGenerator, "markdown", spy)
    monkeypatch.setattr(requests, "post", lambda *a, **k: _Stream())
    return seen


def _ask(events: list[str]) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    events.clear()
    at.chat_input[0].set_value("Does dabigatran prevent stroke in atrial fibrillation?").run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def test_the_public_demo_says_it_is_searching_until_the_answer_comes(events, monkeypatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    at = _ask(events)
    assert "about 10 seconds" in SEARCHING
    assert SEARCHING in events and events.index(SEARCHING) < events.index("<first frame>")
    answer = at.session_state["messages"][-1]["content"]
    assert ANSWER in answer and SEARCHING not in answer


def test_the_local_build_shows_no_searching_line(events) -> None:
    _ask(events)
    assert SEARCHING not in events
