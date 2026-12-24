"""What every visitor to the app sees: the emergency line, the data warning, the title, and no uploader on a Space."""
from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import public_page
from mao.safety.public_notice import EMERGENCY_NOTICE, NO_REAL_PATIENT_DATA, RESEARCH_DISCLAIMER

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")


@pytest.fixture()
def page(monkeypatch: pytest.MonkeyPatch):
    # tests/app/test_graph_explorer.py leaves a mocked Streamlit in this module.
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return lambda: AppTest.from_file(APP, default_timeout=60).run()


def _tab(at: AppTest, label: str):
    assert not at.exception, [e.message for e in at.exception]
    return next(t for t in at.tabs if t.label == label)


@pytest.mark.parametrize("label", ["Chat", "Patient Report"])
def test_the_emergency_line_opens_both_tabs_and_the_data_warning_is_there(page, label) -> None:
    tab = _tab(page(), label)
    assert tab.warning[0].value == EMERGENCY_NOTICE
    assert all(number in EMERGENCY_NOTICE for number in ("112", "911", "999"))
    shown = [w.value for w in tab.warning] + [c.value for c in tab.caption]
    assert any(NO_REAL_PATIENT_DATA in text for text in shown)


def _uploaders(at: AppTest) -> list:
    return [e for e in _tab(at, "Patient Report") if e.type == "file_uploader"]


def test_a_space_hides_the_uploader_and_keeps_the_invented_report(page, monkeypatch) -> None:
    # A33: the tab is hidden on the public page until PDF uploads return; its public form stays tested, so that
    # REPORT_TAB_ON_PUBLIC_PAGE alone can bring it back.
    monkeypatch.setattr(public_page, "REPORT_TAB_ON_PUBLIC_PAGE", True)
    assert len(_uploaders(page())) == 1
    monkeypatch.setenv("SPACE_ID", "owner/space")
    at = page()
    assert not at.exception and _uploaders(at) == []
    box = next(c for c in at.checkbox if c.key == "report_use_demo")
    assert "invented" in box.label


def test_nothing_a_visitor_sees_says_clinical_decision_support(page) -> None:
    at = page()
    assert at.title[0].value == "Med MAO"
    assert not at.exception
    shown = [e.value for kind in (at.markdown, at.caption, at.warning, at.info, at.title) for e in kind]
    assert len(shown) > 10
    assert not [s for s in shown if "decision support" in s.lower()]
    for source in ("mao/safety/verification.py", "mao/report/report_card.py", "mao/guardrails/input_guardrails.py"):
        assert not re.search(r"decision[ -](support|making)", (ROOT / source).read_text(encoding="utf-8"), re.I), source


def test_the_answer_and_the_report_card_carry_the_same_disclaimer() -> None:
    from mao.report.report_card import build_report_card
    from mao.safety.verification import CLINICAL_DISCLAIMER

    card = build_report_card(stage="", stage_interpretation="", clinical_significance="", literature_evidence=[],
                             recommended_next_steps=[], confidence_score=None)
    assert RESEARCH_DISCLAIMER in CLINICAL_DISCLAIMER and card.disclaimer == RESEARCH_DISCLAIMER


def test_the_page_answers_an_emergency_without_the_api(monkeypatch) -> None:
    import app.streamlit_app as ui

    monkeypatch.setattr(ui.requests, "post", lambda *a, **k: pytest.fail("the API was called"))
    assert "112" in "".join(ui._stream_response("my dads face has dropped on one side", "u", []))


def test_a_stopped_message_shows_the_fixed_answer_and_calls_nothing(page, monkeypatch) -> None:
    import requests

    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("the API was called"))
    at = page()
    at.chat_input[0].set_value("my dads face has dropped on one side").run()
    assert not at.exception
    assert "Note the time" in at.session_state["messages"][-1]["content"]


def test_an_emergency_in_the_report_notes_is_answered_without_the_api(page, monkeypatch) -> None:
    import requests

    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("the API was called"))
    at = page()
    next(c for c in at.checkbox if c.key == "report_use_demo").set_value(True)
    next(t for t in at.text_area if t.key == "report_clinical_notes").set_value("his face has dropped, he cannot speak")
    at.run()
    next(b for b in at.button if b.label == "Analyse Report").click().run()
    assert not at.exception and any("Note the time" in e.value for e in at.error)


def test_the_notice_stays_when_the_answer_is_unavailable(page, monkeypatch) -> None:
    import requests

    def unreachable(*args, **kwargs):
        raise requests.exceptions.ConnectionError

    monkeypatch.setattr(requests, "post", unreachable)
    at = page()
    at.chat_input[0].set_value("What are the signs of a stroke?").run()
    answer = at.session_state["messages"][-1]["content"]
    from app.public_page import SERVICE_ERROR  # P11: fixed text, no internal address

    assert answer.startswith(EMERGENCY_NOTICE) and SERVICE_ERROR in answer



def test_a_failed_stream_discards_the_partial_answer_and_says_so(page, monkeypatch) -> None:
    import requests

    class _Stream:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            yield 'data: "Half an ans"'
            yield 'data: {"code": "STREAM_FAILED", "request_id": "r", "discard_partial": true}'
            yield "data: [DONE]"

    monkeypatch.setattr(requests, "post", lambda *a, **k: _Stream())
    at = page()
    at.chat_input[0].set_value("Does donepezil help memory?").run()
    answer = at.session_state["messages"][-1]["content"]
    assert "Half an ans" not in answer and "failed" in answer and "try again" in answer


def test_the_notice_survives_a_retried_answer(page, monkeypatch) -> None:
    # The early notice's timing is not visible to AppTest; this only checks the final answer.
    import requests

    calls: list[str] = []

    def post(url, *args, **kwargs):
        calls.append(url)
        if url.endswith("/chat/stream"):
            raise requests.exceptions.ReadTimeout

        class _Reply:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"response": "A retried answer.", "sources": []}

        return _Reply()

    monkeypatch.setattr(requests, "post", post)
    at = page()
    at.chat_input[0].set_value("What are the signs of a stroke?").run()
    answer = at.session_state["messages"][-1]["content"]
    assert len(calls) == 2 and answer.startswith(EMERGENCY_NOTICE) and "A retried answer." in answer


@pytest.mark.parametrize("label", ["Chat", "Patient Report"])
def test_a_space_shows_the_search_disclaimer_and_never_says_written_by_ai(page, monkeypatch, label) -> None:
    """Owner, 2026-12-13: on the public path no model writes, so "written by AI" would be false there."""
    # A33: the tab is hidden on the public page until PDF uploads return; its public form stays tested, so that
    # REPORT_TAB_ON_PUBLIC_PAGE alone can bring it back.
    monkeypatch.setattr(public_page, "REPORT_TAB_ON_PUBLIC_PAGE", True)
    from mao.public_search.display import SEARCH_DISCLAIMER

    def shown(at: AppTest) -> list[str]:
        tab = _tab(at, label)
        return [w.value for w in tab.warning] + [c.value for c in tab.caption]

    private = shown(page())
    assert any(RESEARCH_DISCLAIMER in text for text in private)
    monkeypatch.setenv("SPACE_ID", "owner/space")
    public = shown(page())
    assert any(SEARCH_DISCLAIMER in text for text in public)
    assert not [text for text in public if RESEARCH_DISCLAIMER in text or "written by AI" in text]
