"""What a visitor to the public page reads is true, plain and complete on every tab."""
from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from app import medical_updates, public_page
from app.public_page import SERVICE_ERROR
from mao.public_search.display import TREATMENT
from mao.safety.public_notice import EMERGENCY_NOTICE

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")
SPACE_VARS = ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY")


@pytest.fixture()
def page(monkeypatch: pytest.MonkeyPatch):
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)

    def run(public: bool = True) -> AppTest:
        if public:
            monkeypatch.setenv("SPACE_ID", "owner/space")
        at = AppTest.from_file(APP, default_timeout=60).run()
        assert not at.exception, [e.message for e in at.exception]
        return at

    return run


def _text(node) -> str:
    return "\n".join(str(e.value) for kind in ("markdown", "caption", "info", "warning", "error")
                     for e in getattr(node, kind))


def _page_tabs(at: AppTest) -> list:
    """The tabs of the page, without the two lists inside Medical updates."""
    return [t for t in at.tabs if t.label not in (medical_updates.NEWS, medical_updates.TRIALS)]


def test_every_public_tab_has_the_emergency_notice_and_the_treatment_line(page) -> None:
    at = page()
    assert public_page.PRIVACY_NOTICE in [c.value for c in at.caption], "above the tabs, so on every one"
    for tab in _page_tabs(at):
        assert tab.warning[0].value == EMERGENCY_NOTICE, tab.label
        assert TREATMENT in _text(tab), tab.label


def test_the_public_page_promises_only_a_search(page) -> None:
    text = _text(page())
    for phrase in ("clinical summaries", "Biomedical AI", "Multi-Agent Orchestrator", "explain the test results"):
        assert phrase not in text, phrase
    assert public_page.ABOUT in text and public_page.ASK in text
    boxes = [str(t.placeholder) for t in page().text_area]
    assert not [b for b in boxes if "explain the test results" in b], "no model explains anything there"


def test_the_question_box_comes_before_the_saved_searches(page) -> None:
    """On a phone the box was more than two screens down, below nine saved searches."""
    order = []

    def walk(node) -> None:
        kind = getattr(node, "type", "")
        if kind == "chat_input":
            order.append("box")
        if kind == "expander" and getattr(node, "label", "") == public_page.SAVED_SEARCHES:
            order.append("saved")
        for child in (getattr(node, "children", None) or {}).values():
            walk(child)

    walk(page().tabs[0])
    assert order[0] == "box" and order.count("saved") >= 1


def test_operator_only_diagnostics_are_not_described_to_visitors(page) -> None:
    text = _text(page())
    assert "RAGAS" not in text and "Operator-only" not in text


def test_the_results_tab_has_a_plain_name_and_dates_both_sets(page) -> None:
    at = page()
    assert public_page.RESULTS_TAB_LABEL in [t.label for t in at.tabs]
    assert "Eval Dashboard" not in [t.label for t in at.tabs]
    assert "2026-12-19" in public_page.EVALS_SCOPE and "Phase 2" in public_page.EVALS_SCOPE
    assert "2026-12-10" not in public_page.EVALS_SCOPE, "no evidence file was built on that day"


def test_headings_never_skip_a_level(page) -> None:
    """The page title is level 1, so a tab starts at level 2."""
    for public in (False, True):
        for tab in _page_tabs(page(public)):
            levels = []
            for e in tab:
                if e.type in ("title", "header", "subheader", "heading"):
                    levels.append(int(e.tag[1]))
                elif e.type == "markdown" and (m := re.match(r"(#+) ", e.value)):
                    levels.append(len(m.group(1)))
            assert levels[0] == 2, (tab.label, levels)
            assert all(b - a <= 1 for a, b in zip(levels, levels[1:], strict=False)), (tab.label, levels)


def _analyse(at: AppTest) -> AppTest:
    next(c for c in at.checkbox if c.key == "report_use_demo").set_value(True).run()
    next(b for b in at.button if b.label in ("Analyse Report", "Find related research")).click().run()
    assert not at.exception
    return at


@pytest.mark.parametrize("error", [ValueError("secret detail at /internal/path"),
                                   requests.exceptions.ConnectionError("refused by internal-host")])
@pytest.mark.parametrize("public", [True, False])
def test_a_failed_report_shows_fixed_text_and_no_internal_detail(page, monkeypatch, error, public) -> None:
    # A33: the tab is hidden on the public page until PDF uploads return; its public form stays tested, so that
    # REPORT_TAB_ON_PUBLIC_PAGE alone can bring it back.
    monkeypatch.setattr(public_page, "REPORT_TAB_ON_PUBLIC_PAGE", True)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(requests, "post", fail)
    shown = "\n".join(e.value for e in _analyse(page(public)).error)
    assert SERVICE_ERROR in shown
    for detail in ("secret detail", "internal-host", "/internal/path", "localhost", "API server"):
        assert detail not in shown, detail


class _Reply:
    status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"response": "Quoted text.", "agent_used": "public_search", "intent": "public_search",
                "latency_ms": 10.0, "metadata": {}}


def test_the_public_report_tab_shows_the_invented_report_and_no_internal_names(page, monkeypatch) -> None:
    # A33: the tab is hidden on the public page until PDF uploads return; its public form stays tested, so that
    # REPORT_TAB_ON_PUBLIC_PAGE alone can bring it back.
    monkeypatch.setattr(public_page, "REPORT_TAB_ON_PUBLIC_PAGE", True)
    monkeypatch.setattr(requests, "post", lambda *a, **k: _Reply())
    at = _analyse(page())
    tab = next(t for t in at.tabs if t.label == "Patient Report")
    report = next(e for e in tab.expander if "invented report" in e.label)
    assert "Hippocampal atrophy" in report.code[0].value
    text = _text(tab)
    assert "Quoted text." in text and "public_search" not in text and "Latency" not in text


def _report_shown(at: AppTest) -> str:
    tab = next(t for t in at.tabs if t.label == "Patient Report")
    return next(e for e in tab.expander if "invented report" in e.label).code[0].value


def test_the_public_page_hides_the_doses_in_the_invented_report(page, monkeypatch) -> None:
    """The public demo shows no dose anywhere, so not in its own example either. The rest of the report is whole."""
    # A33: the tab is hidden on the public page until PDF uploads return; its public form stays tested, so that
    # REPORT_TAB_ON_PUBLIC_PAGE alone can bring it back.
    monkeypatch.setattr(public_page, "REPORT_TAB_ON_PUBLIC_PAGE", True)
    dose = re.compile(r"\d\s*(?:mg|mcg|IU)\b")
    local, public = _report_shown(page(False)), _report_shown(page())  # the fixture sets public mode for good
    assert len(dose.findall(local)) == 5 and not dose.search(public)
    assert public.count("[dose hidden on this demo]") == 5 and "Donepezil" in public
    for kept in ("MMSE score: 18/30", "450 pg/mL", "ICD-10: G30.9", "1. Reassess in 6 months"):
        assert kept in public, kept


def test_captions_meet_the_contrast_minimum(page) -> None:
    """Streamlit draws a caption at 60% opacity (3.7:1 on white). The notices are captions, so they are drawn darker."""
    styles = [m.value for m in page().markdown if "<style>" in m.value]
    assert styles == [public_page.READABLE_CAPTIONS, medical_updates.WAIT_STYLE]
    assert not any("url(" in style or "@import" in style for style in styles)
