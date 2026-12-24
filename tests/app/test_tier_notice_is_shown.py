"""D-03 HA T-38: the UI shows the tier-2 notice, keeps it across the rerun, and never sends it back."""
from __future__ import annotations

import json
from typing import Any

import pytest

from mao.api.protected_input import EVIDENCE_TIER_NOTICE
from tests.app.test_evidence_refusal_is_shown_as_a_refusal import _Context, _Recorder

FLAT = {"agent_used": "graphrag", "evidence_tier": "replica", "evidence_tier_notice": EVIDENCE_TIER_NOTICE}
NESTED = {"response": "A.", "metadata": {k: v for k, v in FLAT.items() if k.startswith("evidence")}}


class _Session(_Recorder):
    """The recorder, plus a session and one chat message typed by the user (once)."""

    def __init__(self, typed: str | None, messages: list[dict[str, Any]]) -> None:
        super().__init__()
        self.typed = typed
        self.session_state = {"messages": messages, "user_id": "u", "request_count": 0, "last_metadata": {}}

    def chat_input(self, *args: Any, **kwargs: Any) -> str | None:
        return self.typed

    def empty(self) -> Any:
        return self

    def button(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def chat_message(self, *args: Any) -> Any:
        return _Context(self)

    def infos(self) -> list[str]:
        return [args[0] for name, args in self.calls if name == "info"]


@pytest.fixture
def module():
    import app.streamlit_app as m

    return m


def _tab(module, monkeypatch, *, typed: str | None, messages: list[dict[str, Any]], tokens: list[str] = []):
    st = _Session(typed, messages)
    monkeypatch.setattr(module, "st", st)
    histories: list[Any] = []

    def stream(query: str, user_id: str, history: list, metadata: Any = None):
        histories.append(history)
        yield from tokens

    monkeypatch.setattr(module, "_stream_response", stream)
    module._render_chat_tab()
    return st, histories


@pytest.mark.parametrize("meta", [FLAT, NESTED], ids=["stream-frame", "chat-response"])
def test_it_is_rendered_inline_and_the_answer_furniture_stays(meta, module, monkeypatch) -> None:
    st = _Session(None, [])
    monkeypatch.setattr(module, "st", st)
    module._render_response_meta(dict(meta))
    assert st.infos() == [EVIDENCE_TIER_NOTICE]


def test_it_is_rendered_in_the_report_tab(module, monkeypatch) -> None:
    st = _Session(None, [])
    monkeypatch.setattr(module, "st", st)
    module._render_report_result(dict(NESTED))
    assert st.infos() == [EVIDENCE_TIER_NOTICE]


def test_an_ordinary_answer_shows_no_notice(module, monkeypatch) -> None:
    st, _ = _tab(module, monkeypatch, typed="q", messages=[], tokens=["An answer.", '__meta__:{"agent_used": "x"}'])
    assert st.infos() == [] and not st.session_state["messages"][-1]["notice"]


def test_it_survives_the_rerun_and_is_not_sent_back(module, monkeypatch) -> None:
    st, _ = _tab(module, monkeypatch, typed="q", messages=[], tokens=["An answer.", f"__meta__:{json.dumps(FLAT)}"])
    assert st.infos() == [EVIDENCE_TIER_NOTICE]
    messages = st.session_state["messages"]
    assert messages[-1]["content"] == "An answer."

    rerun, _ = _tab(module, monkeypatch, typed=None, messages=messages)
    assert rerun.infos() == [EVIDENCE_TIER_NOTICE]

    _, histories = _tab(module, monkeypatch, typed="next", messages=messages, tokens=["B."])
    assert histories == [[{"role": "user", "content": "q"}, {"role": "assistant", "content": "An answer."}]]


def test_the_timeout_fallback_carries_the_metadata(module, monkeypatch) -> None:
    def timed_out(*args: Any, **kwargs: Any) -> Any:
        raise module.requests.exceptions.ReadTimeout

    monkeypatch.setattr(module.requests, "post", timed_out)
    monkeypatch.setattr(module, "_chat_fallback", lambda *a: ("A.", NESTED))
    frames = [t for t in module._stream_response("q", "u", []) if t.startswith("__meta__:")]
    assert [json.loads(f[len("__meta__:"):]) for f in frames] == [NESTED]

    monkeypatch.setattr(module, "_chat_fallback", lambda *a: ("Error", {}))
    assert not [t for t in module._stream_response("q", "u", []) if t.startswith("__meta__:")]
