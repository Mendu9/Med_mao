"""P11 2.3, 2.4 and the owner's additions of 2026-12-13: what the public Space shows and says.

* System Health and the usage figures are hidden on a public Space; the graph tab says it is a rejected experiment.
* A privacy notice says what leaves, what is kept and what to leave out; the README says the same.
* "Report a problem" links to the GitHub issues page, with "do not include medical details".
* The Evals tab names its bundle's date and scope.
* On a public Space no turn is saved anywhere, whatever DATABASE_URL says.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import public_page

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")
SPACE_VARS = ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY")


@pytest.fixture()
def page(monkeypatch: pytest.MonkeyPatch):
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)
    return lambda: AppTest.from_file(APP, default_timeout=60).run()


def _labels(at: AppTest) -> list[str]:
    assert not at.exception, [e.message for e in at.exception]
    return [t.label for t in at.tabs]


def _all_text(at: AppTest) -> str:
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success"):
        parts += [str(e.value) for e in getattr(at, kind)]
    return "\n".join(parts)


def test_a_public_space_hides_system_health_and_labels_the_graph_as_rejected(page, monkeypatch) -> None:
    assert "System Health" in _labels(page())
    monkeypatch.setenv("SPACE_ID", "owner/space")
    labels = _labels(page())
    assert "System Health" not in labels
    assert public_page.GRAPH_TAB_LABEL in labels
    # The 43% check judged another graph, so the label no longer gives it: tests/app/test_graph_tab_is_honest.py.
    assert public_page.GRAPH_TAB_LABEL == "Rejected experiment: a map of links"
    assert "Groq API Usage" not in _all_text(page())


def test_the_graph_tab_keeps_its_name_off_a_space(page) -> None:
    assert "Graph Explorer" in _labels(page())


def test_the_privacy_notice_says_what_leaves_and_what_to_leave_out(page, monkeypatch) -> None:
    notice = public_page.PRIVACY_NOTICE
    for phrase in ("PubMed", "US National Library of Medicine",
                   "with the personal details the app recognises removed", "Qdrant Cloud",
                   "Hugging Face", "No accounts", "not stored", "not written to any log",
                   "Do not enter personal or medical details"):
        assert phrase in notice, phrase
    assert "with personal details removed" not in notice, "the scrubber misses some (owner, 2026-12-23)"
    monkeypatch.setenv("SPACE_ID", "owner/space")
    text = _all_text(page())
    assert notice in text and public_page.LOCAL_PRIVACY_NOTICE not in text


#: The owner's words (2026-12-23), whole: a copy somebody runs does more with a question than the public demo.
LOCAL_NOTICE = (
    "Privacy. No accounts. This copy runs on your own computer or server. The app removes the personal details it "
    "recognises from your question, but it can miss some. The rest may be sent to the AI model provider set up for "
    "this copy, to PubMed, to web search services and Wikipedia, and to the database that holds the library. The "
    "question, with those details removed, and the answer are saved in this copy's database if one is connected, and "
    "answers are kept in its cache for up to an hour. Do not enter personal or medical details."
)


def test_a_copy_that_is_not_the_public_space_shows_its_own_privacy_notice(page) -> None:
    text = _all_text(page())
    assert public_page.LOCAL_PRIVACY_NOTICE.replace("**", "") == LOCAL_NOTICE
    assert public_page.LOCAL_PRIVACY_NOTICE in text and public_page.PRIVACY_NOTICE not in text
    for untrue in ("Nothing else leaves", "not stored", "Hugging Face"):
        assert untrue not in public_page.LOCAL_PRIVACY_NOTICE, untrue


def test_report_a_problem_links_to_the_issues_page_without_medical_details(page) -> None:
    assert public_page.ISSUES_URL == "https://github.com/Mendu9/Med_mao/issues"
    assert public_page.ISSUES_URL in public_page.REPORT_PROBLEM
    assert "do not include medical details" in public_page.REPORT_PROBLEM
    assert public_page.REPORT_PROBLEM in _all_text(page())


def test_the_evals_tab_names_its_bundles_date_and_scope(page) -> None:
    from app.dashboard import bundle

    built = bundle.load()["source"]["date"]
    assert "Phase 2" in public_page.EVALS_SCOPE and "release tests" in public_page.EVALS_SCOPE
    text = _all_text(page())
    assert public_page.EVALS_SCOPE in text and f"dated {built}" in text


def test_the_readme_carries_the_same_privacy_notice() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Privacy" in readme and public_page.PRIVACY_NOTICE in readme
    assert "This notice describes the public demo only" in readme


def test_the_readme_says_what_the_public_demo_does_and_what_only_the_full_app_does() -> None:
    from mao.public_search import rerank

    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "medcpt" in rerank.SPEC_ID and "A small ranking model, MedCPT, orders the PubMed studies" in readme
    assert "No AI writes its answers" in readme and "**The full app**" in readme
    assert "There is no reranker on the" not in readme and "There is no reranker and no GraphRAG on the request path" not in readme
    assert "Eval Dashboard tab" not in readme and f"{public_page.RESULTS_TAB_LABEL} tab" in readme


def test_nothing_on_a_public_space_suggests_image_or_scan_analysis(page, monkeypatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    at = page()
    shown = (_all_text(at) + "\n".join(_labels(at))).lower()
    for phrase in ("upload a scan", "image analysis", "scan analysis", "mri scan", "x-ray", "radiology report"):
        assert phrase not in shown, phrase


def test_no_turn_is_saved_on_a_public_space(monkeypatch) -> None:
    from mao.api import chat_support

    saved: list[str] = []
    monkeypatch.setattr(chat_support, "save_chat_session", lambda **k: saved.append(k["pii_scrubbed_query"]))
    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)
    chat_support._persist_session("q", "u", {"response": "a"}, "r")
    assert saved == ["q"]
    monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setenv("DATABASE_URL", "postgresql://someone@db.example.org/mao")
    chat_support._persist_session("q", "u", {"response": "a"}, "r")
    assert saved == ["q"]


def test_no_answer_is_cached_on_a_public_space(monkeypatch) -> None:
    from mao.api import chat_support

    result = {"response": "a", "output_blocked": False}
    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)
    assert chat_support._may_cache_response(result) is True
    monkeypatch.setenv("SPACE_ID", "owner/space")
    assert chat_support._may_cache_response(result) is False


@pytest.mark.parametrize("error", [ValueError("secret detail at /internal/path"),
                                   __import__("requests").exceptions.ConnectionError("refused")])
def test_a_failure_shows_fixed_text_and_no_internal_detail(monkeypatch, error) -> None:
    import app.streamlit_app as module

    def fail(*a, **k):
        raise error

    monkeypatch.setattr(module.requests, "post", fail)
    monkeypatch.setattr(module, "API_URL", "http://internal-host:8080")
    shown = "".join(module._stream_response("q", "u", [])) + module._chat_fallback("q", "u", [])[0]
    assert "secret detail" not in shown and "internal-host" not in shown and "/internal/path" not in shown
    assert "try again" in shown.lower()
