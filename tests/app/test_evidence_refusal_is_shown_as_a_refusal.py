"""D-03 v1 (SR-01): the UI shows the evidence refusal as a refusal - not as an error, not as an empty answer.

The refusal reaches the UI two ways: on `/chat/stream` its text arrives as tokens and the marker on the
trailing `__meta__` frame (`mao.api.sse.meta_payload`); on `/chat` (the Report Analysis tab and the
stream's fallback) as `metadata["refusal"]`. Both must render the refusal notice and none of the answer
furniture (sources, scores, a confidence warning).
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from mao.agents.evidence_refusal import EVIDENCE_REFUSAL, REFUSAL_MESSAGE, refusal_state
from mao.api import sse
from mao.core.state import make_initial_state


class _Recorder:
    """Every streamlit call the renderer makes, by name."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def __getattr__(self, name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, args))
            return _Context(self)

        return call

    def names(self) -> list[str]:
        return [n for n, _ in self.calls]


class _Context:
    def __init__(self, recorder: _Recorder) -> None:
        self.recorder = recorder

    def __enter__(self) -> _Recorder:
        return self.recorder

    def __exit__(self, *exc: Any) -> bool:
        return False


@pytest.fixture()
def ui(monkeypatch: pytest.MonkeyPatch):
    import app.streamlit_app as module

    recorder = _Recorder()
    monkeypatch.setattr(module, "st", recorder)
    return module, recorder


def _stream_frame() -> dict[str, Any]:
    state = refusal_state(make_initial_state("q", "u"), agent="graphrag", mode="graphrag", classification="transient")
    frame = sse.meta_payload(state, "graphrag", 12.0)
    assert frame.startswith("data: __meta__:")
    return json.loads(frame[len("data: __meta__:"):].strip())


def test_the_stream_frame_carries_the_refusal() -> None:
    assert _stream_frame()["refusal"] == EVIDENCE_REFUSAL


def test_an_ordinary_frame_is_unchanged() -> None:
    frame = sse.meta_payload({"metadata": {"sources": []}}, "graphrag", 1.0)
    assert "refusal" not in json.loads(frame[len("data: __meta__:"):].strip())


@pytest.mark.parametrize("meta", [
    pytest.param(_stream_frame, id="stream-frame"),
    pytest.param(lambda: {"response": REFUSAL_MESSAGE, "metadata": {"refusal": EVIDENCE_REFUSAL, "sources": []}},
                 id="chat-response"),
])
def test_the_chat_tab_renders_a_refusal_notice_and_no_answer_furniture(ui, meta) -> None:
    module, st = ui
    module._render_response_meta(meta())
    assert st.names() == ["info"]
    assert st.calls[0][1][0] == module.EVIDENCE_REFUSAL_NOTICE
    notice = module.EVIDENCE_REFUSAL_NOTICE.lower()
    assert "unavailable" in notice and "try again later" in notice and "error" not in notice


def test_the_report_tab_renders_a_refusal_notice_not_a_clinical_summary(ui) -> None:
    module, st = ui
    module._render_report_result({"response": REFUSAL_MESSAGE, "agent_used": "clinical",
                                  "metadata": {"refusal": EVIDENCE_REFUSAL, "mode": "pdf_report"}})
    assert st.names() == ["info"]


def test_an_answer_still_renders_as_an_answer(ui) -> None:
    module, st = ui
    module._render_report_result({"response": "A summary.", "agent_used": "clinical", "metadata": {}})
    assert "info" not in st.names() and ("markdown", ("### Clinical Summary",)) in st.calls
    st.calls.clear()
    module._render_response_meta({"agent_used": "graphrag", "intent": "research", "latency_ms": 5.0})
    assert "info" not in st.names()


def test_the_ui_token_is_the_agents_token() -> None:
    import app.streamlit_app as module

    assert module.EVIDENCE_REFUSAL == EVIDENCE_REFUSAL


#: Owner, 2026-12-13: on the public demo the report tab shows library quotes, so its heading says what they are.
PUBLIC_REPORT_HEADING = "### Related research from the library (not about this patient)"


def test_on_the_public_demo_the_report_heading_says_the_quotes_are_not_about_this_patient(ui, monkeypatch) -> None:
    module, st = ui
    monkeypatch.setenv("MAO_HOSTED_SPACE", "1")
    module._render_report_result({"response": "A quote.", "agent_used": "graphrag", "metadata": {}})
    headings = [c[1][0] for c in st.calls if c[0] == "markdown" and str(c[1][0]).startswith("#")]
    assert headings[:1] == [PUBLIC_REPORT_HEADING]
    assert ("markdown", ("### Clinical Summary",)) not in st.calls


def test_in_the_local_build_the_report_heading_is_unchanged(ui, monkeypatch) -> None:
    module, st = ui
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE"):
        monkeypatch.delenv(name, raising=False)
    module._render_report_result({"response": "A summary.", "agent_used": "clinical", "metadata": {}})
    assert ("markdown", ("### Clinical Summary",)) in st.calls
