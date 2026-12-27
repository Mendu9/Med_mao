"""OPEN_ISSUES A33, 2026-12-24: the public page shows a visitor only what a visitor needs.

* No graph tab, and no graph drawn, on the public page; the full app keeps its Graph Explorer.
* The Patient Report tab is hidden on the public page until PDF uploads return (owner, 2026-12-24), by one switch,
  ``public_page.REPORT_TAB_ON_PUBLIC_PAGE``; its code and its tests stay.
* No technical line (route, agent, milliseconds) under a public answer; the full app keeps it.
* "Evaluation & Reliability" (S9) shows that both release tests failed, and lists the Phase-2 experiments below, closed.
* "Not for emergencies" opens each public tab once; the chat does not repeat it by the question box.
* A library passage's line leaves out a kind that is not known.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from app import medical_updates, public_page
from mao.safety.public_notice import EMERGENCY_NOTICE
from tests.app.test_evidence_refusal_is_shown_as_a_refusal import _Recorder

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")
SPACE_VARS = ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY")


@pytest.fixture()
def page(monkeypatch: pytest.MonkeyPatch):
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)

    def run(public: bool) -> AppTest:
        if public:
            monkeypatch.setenv("SPACE_ID", "owner/space")
        else:
            monkeypatch.delenv("SPACE_ID", raising=False)
        at = AppTest.from_file(APP, default_timeout=60).run()
        assert not at.exception, [e.message for e in at.exception]
        return at

    return run


def _page_tabs(at: AppTest) -> list:
    """The tabs of the page, without the two lists inside Medical updates."""
    return [t for t in at.tabs if t.label not in (medical_updates.NEWS, medical_updates.TRIALS)]


def _labels(at: AppTest) -> list[str]:
    return [t.label for t in _page_tabs(at)]


def _text(node) -> str:
    return "\n".join(str(e.value) for kind in ("markdown", "caption", "info", "warning", "error", "header",
                                               "subheader")
                     for e in getattr(node, kind))


# --- 1 and the owner's decision: three tabs on the public page, the full app unchanged ---

def test_the_public_page_has_three_tabs_and_the_full_app_keeps_all_six(page) -> None:
    assert _labels(page(False)) == ["Chat", "Graph Explorer", "Patient Report", "System Health", "Eval Dashboard",
                                     medical_updates.LABEL]
    assert _labels(page(True)) == ["Chat", public_page.RESULTS_TAB_LABEL, medical_updates.LABEL]


def test_the_public_page_draws_no_graph(page, monkeypatch) -> None:
    import app.graph_explorer as graph

    drawn: list[str] = []
    monkeypatch.setattr(graph, "render_graph_explorer", lambda *a, **k: drawn.append("public"))
    page(True)
    assert drawn == []
    page(False)
    assert drawn == ["public"], "the full app still draws it"


def test_one_switch_brings_the_report_tab_back(page, monkeypatch) -> None:
    assert public_page.REPORT_TAB_ON_PUBLIC_PAGE is False
    monkeypatch.setattr(public_page, "REPORT_TAB_ON_PUBLIC_PAGE", True)
    assert _labels(page(True)) == ["Chat", "Patient Report", public_page.RESULTS_TAB_LABEL, medical_updates.LABEL]


def test_no_label_of_the_removed_graph_tab_is_left() -> None:
    assert not hasattr(public_page, "GRAPH_TAB_LABEL")
    assert "GRAPH_TAB_LABEL" not in (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")


# --- 2: no technical line under a public answer ---

class _St(_Recorder):
    def captions(self) -> list[str]:
        return [str(args[0]) for name, args in self.calls if name == "caption"]


META = {"agent_used": "evidence_search", "intent": "evidence_search", "latency_ms": 12907.0, "metadata": {}}


@pytest.mark.parametrize("public", [True, False])
def test_the_technical_line_is_only_in_the_full_app(monkeypatch, public: bool) -> None:
    import app.streamlit_app as module

    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)
    if public:
        monkeypatch.setenv("SPACE_ID", "owner/space")
    st = _St()
    monkeypatch.setattr(module, "st", st)
    module._render_response_meta(dict(META))
    line = [c for c in st.captions() if "12907 ms" in c]
    assert line == [] if public else len(line) == 1 and "evidence_search" in line[0]


# --- 3: Test results opens on the release tests ---

def _results(at: AppTest):
    return next(t for t in at.tabs if t.label == public_page.RESULTS_TAB_LABEL)


def test_test_results_opens_on_the_two_failed_release_tests(page) -> None:
    from app.dashboard.spec import RELEASE_VIEW

    tab = _results(page(True))
    headers = [h.value for h in tab.header]
    assert headers[0] == RELEASE_VIEW, headers
    failed = [w.value for w in tab.warning if w.value.startswith("**Result: failed.**")]
    assert len(failed) == 2 and not [i for i in tab.info if "Result: passed" in str(i.value)]
    assert not [r for r in tab.radio if r.key == "_evals_section"], "no section picker that opens on Phase 2"


def test_the_phase_2_experiments_are_listed_below_closed_one_sentence_each(page) -> None:
    from app.dashboard import ui
    from app.dashboard.spec import RELEASE_VIEW, VIEWS

    earlier = [v for v in VIEWS if v != RELEASE_VIEW]
    assert list(ui.EARLIER) == earlier
    for view, sentence in ui.EARLIER.items():
        assert sentence.endswith(".") and sentence.count(". ") == 0, view
        for code in ("W4", "W7", "W8", "W9", "HOLD", "FA-", "MAO-P2", "P2-"):
            assert code not in sentence, (view, code)
    at = page(True)
    tab = _results(at)
    text = _text(tab)
    folds = [x.label for x in tab.expander]
    assert folds.index(ui.EARLIER_HEADING) > folds.index("Both failed tests in full, with ranges")
    for view, sentence in ui.EARLIER.items():
        assert f"**{view}:** {sentence}" in text, view
    picker = next(s for s in tab.selectbox if s.key == "_evals_earlier")
    assert picker.value is None and list(picker.options) == earlier
    for code in ("MAO-P2-FA", "HOLD", "FA-4"):
        assert code not in text, f"{code} shows before anything is opened"


def test_an_earlier_experiment_opens_on_request_and_keeps_its_record(page) -> None:
    at = page(True)
    picker = next(s for s in _results(at).selectbox if s.key == "_evals_earlier")
    picker.set_value("Embeddings, rerankers and models").run()
    assert not at.exception
    text = _text(_results(at))
    assert "Embeddings, rerankers and models" in [h.value for h in _results(at).header]
    assert "NOT MET" in text, "the W8 failure is shown whole once opened"


def test_the_results_tab_still_names_its_evidence_file_date(page) -> None:
    from app.dashboard import bundle

    built = bundle.load()["source"]["date"]
    assert f"dated {built}" in _text(_results(page(True)))


def test_the_full_app_keeps_the_section_picker(page) -> None:
    at = page(False)
    tab = next(t for t in at.tabs if t.label == "Eval Dashboard")
    assert [r for r in tab.radio if r.key == "_evals_section"]


# --- 4: the emergency notice once per public tab ---

def test_each_public_tab_opens_with_the_emergency_notice_and_shows_it_once(page) -> None:
    at = page(True)
    for tab in _page_tabs(at):
        assert tab.warning[0].value == EMERGENCY_NOTICE, tab.label
        assert _text(tab).count("Not for emergencies") == 1, tab.label


def test_the_full_app_keeps_the_notice_by_the_question_box(page) -> None:
    chat = page(False).tabs[0]
    assert EMERGENCY_NOTICE in [c.value for c in chat.caption]


# --- 5: no unknown kind on a library line ---

class _Chunk:
    def __init__(self, metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.source_id = metadata["source"]
        self.trust_tier = "corpus"
        self.title = ""
        self.url = ""


@pytest.mark.parametrize(("year", "label"), [("2019", "(2019)"), (None, "(year unknown)")])
def test_a_library_line_leaves_out_a_kind_that_is_not_known(year, label) -> None:
    from mao.public_search import library

    line = library._line(_Chunk({"source": "PMC1", "doc_id": "PMC1", "year": year}))
    assert line.startswith(f"{label} PMC1. Licence: ") and "kind unknown" not in line


def test_a_library_line_keeps_a_known_kind() -> None:
    from mao.public_search import library
    from mao.rag import source_labels

    rows, _ = source_labels._library()
    article = next(k for k, v in rows.items() if v.get("type") == "review-article")
    line = library._line(_Chunk({"source": article, "doc_id": article, "year": None}))
    assert line.startswith(f"({rows[article]['year']} · review) ")


def test_a_pubmed_line_leaves_out_a_kind_that_is_not_known() -> None:
    from mao.public_search import display
    from mao.public_search.pubmed import Study

    study = Study(pmid="1", title="T", journal="J", year="2020", shown_types=("Journal Article",), conclusions=(),
                  abstract=())
    assert display.study_label(study) == "2020"
    assert display.study_line(study).startswith("2020. J. Journal Article. ")


# --- The visitor test of the private Space, 2026-12-24 (A33, items 1 to 14) ---

def test_1_the_tab_icon_is_drawn_by_the_app_and_fetched_from_nowhere() -> None:
    """An emoji icon made each visitor's browser fetch an image from cdn.jsdelivr.net, a third party. The icon is an
    SVG the app writes as a data URL, so nothing is fetched; no binary file ships (the Space repository takes none, R4)."""
    import ast

    source = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", "") == "set_page_config"]
    (call,) = calls
    icon = next(k.value for k in call.keywords if k.arg == "page_icon")
    assert isinstance(icon, ast.Name) and icon.id == "PAGE_ICON"
    import app.streamlit_app as module

    import base64

    head, _, body = module.PAGE_ICON.partition(",")
    assert head == "data:image/svg+xml;base64", "a data URL: the browser draws it and fetches nothing"
    svg = base64.b64decode(body).decode("ascii")
    assert svg.startswith("<svg ") and "href" not in svg and "url(" not in svg, "the icon refers to nothing outside"
    assert "PIL" not in source, "the icon adds no dependency the manifests do not declare"
    from streamlit.commands.page_config import _get_favicon_string

    assert _get_favicon_string(module.PAGE_ICON) == module.PAGE_ICON, "Streamlit passes it to the page unchanged"
    assert not list((ROOT / "app").rglob("*.png")) and not list((ROOT / "app").rglob("*.ico"))


@pytest.mark.parametrize("question", ["hello", "Hi!", "hey", "thanks", "who are you?", "What can you do?", "help",
                                      "Help!", "what is this?", "how does this work?"])
def test_2_3_a_greeting_or_a_question_about_the_demo_gets_what_it_does_and_an_example(question) -> None:
    from mao.public_search import respond, rules

    result = respond.answer(question)
    assert result["response"] == rules.ABOUT_DEMO and result["intent"] == "about_demo"
    for untrue in ("clinical", "AI assistant", "I'm MAO"):
        assert untrue not in rules.ABOUT_DEMO, untrue
    assert "No AI writes the answer" in rules.ABOUT_DEMO and "?" in rules.ABOUT_DEMO.split("For example: ", 1)[1]


@pytest.mark.parametrize("question", ["help", "help me", "Help!", "HELP ME."])
def test_r1_help_gets_the_emergency_line(question) -> None:
    """Someone in trouble may type only "help" (review R1)."""
    from mao.public_search import respond, rules

    reply = respond.answer(question)["response"]
    assert rules.EMERGENCY_LINE in reply and all(number in reply for number in ("112", "911", "999"))


def test_2_the_full_app_keeps_its_greeting() -> None:
    from mao.agents.chitchat_agent import chitchat_node

    assert "I'm MAO" in chitchat_node({"user_query": "hi"})["response"]


@pytest.mark.parametrize("question", ["help, how much aspirin should I take?", "who are you? how many mg of donepezil "
                                      "should I take"])
def test_3_a_dose_question_still_gets_the_dosing_refusal(question) -> None:
    from mao.public_search import respond

    assert respond.answer(question)["intent"] == "dosing_refusal"


def test_3_an_emergency_still_wins_over_the_explanation(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from mao.api import main
    from mao.safety.emergency import check

    question = "help, my husband's face is drooping and he cannot speak"
    assert check(question).message
    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: True)
    reply = TestClient(main.app).post("/chat", json={"query": question})
    assert reply.status_code == 200 and "112" in reply.json()["response"]
    assert reply.json()["intent"] != "about_demo"


def test_4_the_busy_message_names_the_network_not_the_visitor() -> None:
    from mao.core import capacity

    assert capacity.MAX_PER_CLIENT == 2, "the limit is unchanged"
    assert "network" in capacity.BUSY_MESSAGE and "You already" not in capacity.BUSY_MESSAGE
    assert "two searches" in capacity.BUSY_MESSAGE.lower()


def test_5_the_box_stops_at_the_apis_limit(page) -> None:
    from mao.api.main import ChatRequest

    limit = next(m.max_length for m in ChatRequest.model_fields["query"].metadata if hasattr(m, "max_length"))
    for public in (True, False):
        assert page(public).chat_input[0].proto.max_chars == limit


class _Reply:
    def __init__(self, status: int, detail: str = "") -> None:
        self.status_code = status
        self.detail = detail

    def json(self) -> dict:
        return {"detail": self.detail}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import requests

            raise requests.exceptions.HTTPError(str(self.status_code))

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


class _Body:
    """A real API response's status and body, as the page reads them."""

    def __init__(self, status: int, body: Any) -> None:
        self.status_code = status
        self.body = body

    def json(self) -> Any:
        return self.body


def _api_reply(monkeypatch, payload: dict, *, public: bool = True, graph_raises: Exception | None = None) -> _Body:
    from fastapi.testclient import TestClient

    from mao.api import main

    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)
    if public:
        monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: True)
    if graph_raises is not None:
        async def run_graph(state, request_id):
            raise graph_raises

        monkeypatch.setattr(main, "run_graph", run_graph)
        monkeypatch.setattr(main, "get_redis", lambda: None)
        monkeypatch.setattr(main, "safe_get", lambda *a, **k: None)
    response = TestClient(main.app).post("/chat", json=payload)
    return _Body(response.status_code, response.json())


def _shown(monkeypatch, reply: _Body, *, public: bool = True) -> str:
    import app.streamlit_app as module

    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)
    if public:
        monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setattr(module.requests, "post", lambda *a, **k: reply)
    return module._chat_fallback("q", "u", [])[0]


def test_r2_a_question_over_the_limit_says_it_is_too_long(monkeypatch) -> None:
    reply = _api_reply(monkeypatch, {"query": "x" * 21000})
    assert reply.status_code == 422
    assert _shown(monkeypatch, reply) == public_page.TOO_LONG
    assert _shown(monkeypatch, reply, public=False) == public_page.TOO_LONG


def test_r2_an_identifier_refusal_says_personal_details_not_too_long(monkeypatch) -> None:
    from types import SimpleNamespace

    from mao.api.protected_input import identifier_at_egress

    refused = identifier_at_egress(SimpleNamespace(refusals=["PERSON"]), "req-1")
    reply = _Body(refused.status_code, {"detail": refused.detail})
    assert reply.status_code == 422 and reply.body["detail"]["code"] == "IDENTIFIER_AT_EGRESS"
    assert _shown(monkeypatch, reply) == public_page.PERSONAL_DETAILS


def test_r2_a_refused_handoff_gets_the_general_line(monkeypatch) -> None:
    from mao.api.protected_input import handoff_refused
    from mao.trust.handoff.compiler import HandoffRefused

    refused = handoff_refused(HandoffRefused("No safe projection.", ("age",)), "req-2")
    reply = _Body(refused.status_code, {"detail": refused.detail})
    assert reply.status_code == 422
    assert _shown(monkeypatch, reply) == public_page.NOT_SEARCHED_GENERAL
    assert _shown(monkeypatch, reply, public=False) == refused.detail, "the full app keeps the API's own words"


def test_r2_an_ambiguous_report_header_gets_the_general_line(monkeypatch) -> None:
    from mao.core.deident.ambiguity import AmbiguityReport, AmbiguousDocument

    reply = _api_reply(monkeypatch, {"query": "Does aspirin prevent stroke?"}, public=False,
                       graph_raises=AmbiguousDocument(AmbiguityReport()))
    assert reply.status_code == 422 and "could not be de-identified" in reply.body["detail"]
    assert _shown(monkeypatch, reply) == public_page.NOT_SEARCHED_GENERAL
    assert public_page.TOO_LONG not in _shown(monkeypatch, reply, public=False)


@pytest.mark.parametrize("query", ["Does aspirin prevent stroke?", "What are the signs of a stroke?"])
def test_r2_a_refused_attachment_gets_the_general_line_and_keeps_an_emergency_notice(monkeypatch, query) -> None:
    reply = _api_reply(monkeypatch, {"query": query, "metadata": {"report_b64": "JVBERi0="}})
    assert reply.status_code == 422 and reply.body["detail"].endswith("PDF uploads are switched off in this release.")
    shown = _shown(monkeypatch, reply)
    assert public_page.NOT_SEARCHED_GENERAL in shown and public_page.TOO_LONG not in shown
    noticed = reply.body["detail"].startswith(EMERGENCY_NOTICE)
    assert noticed is ("signs of a stroke" in query) and shown.startswith(EMERGENCY_NOTICE) is noticed


def test_a_refusal_keeps_a_german_emergency_notice(monkeypatch) -> None:
    from mao.safety.emergency_german import EMERGENCY_NOTICE as GERMAN_NOTICE

    reply = _api_reply(monkeypatch, {"query": "Was sind Anzeichen für einen Schlaganfall?", "metadata": {"report_b64": "JVBERi0="}})
    assert reply.status_code == 422 and reply.body["detail"].startswith(GERMAN_NOTICE)
    assert _shown(monkeypatch, reply).startswith(GERMAN_NOTICE)


def test_5_an_invalid_request_is_explained_on_the_public_page(monkeypatch) -> None:
    import app.streamlit_app as module

    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(module.requests, "post", lambda *a, **k: _Reply(400, "Invalid request"))
    assert "".join(module._stream_response("q", "u", [])) == "Invalid request"
    monkeypatch.setenv("SPACE_ID", "owner/space")
    shown = "".join(module._stream_response("q", "u", [])) + module._chat_fallback("q", "u", [])[0]
    assert shown == public_page.NOT_SEARCHED * 2


def test_6_a_question_of_only_spaces_is_ignored(page, monkeypatch) -> None:
    import requests

    sent: list[object] = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: sent.append(a) or _Reply(500))
    at = page(True)
    at.chat_input[0].set_value("     ").run()
    assert not at.exception and sent == [] and at.session_state["messages"] == []


def test_7_12_every_out_of_scope_reply_has_the_emergency_line_and_the_follow_up_hint() -> None:
    from mao.public_search import respond, rules

    for question in ("¿Qué hago? Mi padre no puede hablar y tiene la cara caída", "What about in older people?"):
        assert respond.answer(question)["response"] == rules.OUT_OF_SCOPE
    assert all(number in rules.OUT_OF_SCOPE for number in ("112", "911", "999"))
    assert "condition or medicine" in rules.OUT_OF_SCOPE


def _order(tab) -> list[str]:
    order: list[str] = []

    def walk(node) -> None:
        kind = getattr(node, "type", "")
        value = str(getattr(node, "value", "") or "")
        if kind == "chat_input":
            order.append("box")
        elif value == EMERGENCY_NOTICE:
            order.append("emergency")
        elif value.startswith("**Do not enter real patient information"):
            order.append("data")
        elif value == public_page.ASK:
            order.append("ask")
        for child in (getattr(node, "children", None) or {}).values():
            walk(child)

    walk(tab)
    return order


def test_8_10_the_box_comes_straight_after_the_two_warnings_on_the_public_page(page) -> None:
    assert _order(page(True).tabs[0])[:4] == ["emergency", "data", "box", "ask"]


def test_8_the_privacy_notice_and_the_problem_link_are_folded_on_the_public_page(page) -> None:
    at = page(True)
    folded = next(e for e in at.expander if e.label == public_page.ABOUT_THIS_DEMO)
    shown = [c.value for c in folded.caption]
    assert public_page.PRIVACY_NOTICE in shown and public_page.REPORT_PROBLEM in shown


def test_9_saved_searches_are_not_headed_live_and_the_store_is_unchanged(page) -> None:
    from mao.public_search import display, saved

    stored = saved.load()
    assert all(f"**{display.PUBMED_HEADING}**" in s["response"] for s in stored.searches if "PubMed" in s["response"])
    at = page(True)
    picker = at.selectbox(key="saved_search")
    texts = []
    for option in picker.options:  # one is open at a time (S9)
        at = at.selectbox(key="saved_search").set_value(option).run()
        texts += [m.value for e in at.expander if e.label == public_page.SAVED_SEARCHES for m in e.markdown]
    assert texts and not [t for t in texts if "Live from PubMed" in t or "kind unknown" in t]
    assert any(public_page.SAVED_PUBMED_HEADING in t for t in texts)


def test_11_the_selected_tab_is_drawn_in_the_text_colour() -> None:
    """Streamlit sets the red on the tab button and its label inherits it, so a rule on the label alone changes
    nothing (seen in Chrome: still 3.3:1). The button itself must take the text colour."""
    import re

    rules = dict(re.findall(r"([^{}]+)\{([^}]*)\}", public_page.READABLE_CAPTIONS.removeprefix("<style>")))
    rules = {k.strip(): v for k, v in rules.items()}
    assert "color: inherit !important" in rules['button[data-baseweb="tab"][aria-selected="true"]']


def test_13_the_menu_offers_no_developer_items() -> None:
    lines = [line.strip() for line in (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    assert lines == ["[client]", 'toolbarMode = "minimal"', "[server]", "maxUploadSize = 10"]


def test_13_the_page_names_the_upload_limit_that_the_reader_has() -> None:
    from mao.public_search import report_reader
    config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert f"maxUploadSize = {report_reader.MAX_BYTES // 1_000_000}\n" in config.replace("\r\n", "\n")


# --- Design points A to E (2026-12-24) ---

def test_a_an_example_button_runs_the_same_search_as_a_typed_question(page, monkeypatch) -> None:
    import requests

    asked: list[tuple[str, str]] = []

    def post(url, json=None, **kwargs):
        asked.append((url.rsplit("/", 1)[-1], json["query"]))
        return _Reply(400, "Fixed reply.")

    at = page(True)
    buttons = [b for b in at.tabs[0].button if b.key and b.key.startswith("example_")]
    assert [b.label for b in buttons] == list(public_page.EXAMPLES) and 3 <= len(buttons) <= 4
    monkeypatch.setattr(requests, "post", post)
    buttons[0].click().run()
    assert not at.exception
    assert asked == [("stream", public_page.EXAMPLES[0])], "the typed question's route: /chat/stream"
    assert [m["content"] for m in at.session_state["messages"]][:1] == [public_page.EXAMPLES[0]]
    assert not [b for b in at.tabs[0].button if b.key and b.key.startswith("example_")], "hidden after a question"


def test_a_the_full_app_shows_no_example_buttons(page) -> None:
    assert not [b for b in page(False).button if b.key and b.key.startswith("example_")]


def test_b_a_public_title_is_its_pubmed_link_built_from_the_pmid_and_escaped() -> None:
    from mao.public_search import display
    from mao.public_search.pubmed import Study

    study = Study(pmid="123", title="A [trial](http://x.example) *of* aspirin", journal="J", year="2020",
                  shown_types=("Review",), conclusions=(), abstract=())
    title = display.study_title(1, study, linked=True)
    assert title == ("**1. [A \\[trial\\]\\(http://x.example\\) \\*of\\* aspirin]"
                     "(https://pubmed.ncbi.nlm.nih.gov/123/)**")
    assert "https://" not in display.study_line(study, linked=True)
    odd = Study(**{**study.__dict__, "pmid": "12x"})
    assert "](" not in display.study_title(1, odd, linked=True) and odd.link in display.study_line(odd, linked=True)
    assert display.study_title(1, study) == "**1. A \\[trial\\]\\(http://x.example\\) \\*of\\* aspirin**"


@pytest.mark.parametrize(("n", "few"), [(1, True), (2, True), (3, False)])
def test_e_one_or_two_studies_get_the_few_matches_line(n: int, few: bool) -> None:
    from mao.public_search import display
    from mao.public_search.pubmed import Study

    studies = [Study(pmid=str(i + 1), title=f"T{i}", journal="J", year="2020", shown_types=("Review",),
                     conclusions=(("", "C."),), abstract=()) for i in range(n)]
    text = display.compose(studies, display.SHOWN, [], display.EMPTY, linked=True)
    assert (display.FEW_STUDIES in text) is few
    assert display.FEW_STUDIES not in display.compose(studies, display.SHOWN, [], display.EMPTY)


def test_d_the_chat_reads_at_most_900_px_wide() -> None:
    """Streamlit's panels follow the tab row inside one parent, so ':first-of-type' matched nothing (seen in Chrome:
    1,120 px). The chat panel is the one whose id ends in -tabpanel-0 (Chrome: 900 px; Test results keeps 1,120)."""
    assert 'div[data-baseweb="tab-panel"][id$="-tabpanel-0"] {max-width: 900px;}' in public_page.READABLE_CAPTIONS
    assert "first-of-type" not in public_page.READABLE_CAPTIONS


# --- 15: the first page after a restart showed "partially initialized module 'pandas'" ---

def test_15_the_page_libraries_are_whole_before_the_api_thread_starts() -> None:
    """Cause: plotly reads pandas with get_module("pandas", should_load=False), that is sys.modules.get without the
    import lock, so while the API thread was importing pandas the page got the half-loaded module (pd.Series missing).
    The entry point now imports the page's libraries whole, on the page thread, before it starts the API thread. Run
    in a fresh interpreter, where nothing has imported pandas yet."""
    import subprocess
    import sys

    script = (
        "import runpy, sys\n"
        "from deploy.huggingface import space_entrypoint as e\n"
        "seen = []\n"
        "def start():\n"
        "    seen.append(all(m in sys.modules and not getattr(sys.modules[m].__spec__, '_initializing', False)\n"
        "                    for m in e.PAGE_MODULES))\n"
        "    return False\n"
        "e.start_background_services = start\n"
        "e.configure_environment = lambda: None\n"
        "runpy.run_module = lambda *a, **k: None\n"
        "e.main()\n"
        "assert {'pandas', 'numpy', 'pyarrow'} <= set(e.PAGE_MODULES), e.PAGE_MODULES\n"
        "assert seen == [True], seen\n"
        "assert hasattr(sys.modules['pandas'], 'Series')\n"
    )
    done = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]


def test_r3_the_newest_exchange_is_first_under_the_box(page, monkeypatch) -> None:
    import requests

    monkeypatch.setattr(requests, "post", lambda url, json=None, **k: _Reply(400, f"Reply to {json['query']}"))
    at = page(True)
    at.chat_input[0].set_value("Does aspirin prevent stroke?").run()
    at.chat_input[0].set_value("Does statin use prevent dementia?").run()
    assert not at.exception
    order: list[str] = []

    def walk(node) -> None:
        kind = getattr(node, "type", "")
        if kind == "chat_input":
            order.append("box")
        if kind == "markdown" and str(node.value).startswith(("Does ", "Reply to ")):
            order.append(str(node.value))
        for child in (getattr(node, "children", None) or {}).values():
            walk(child)

    walk(at.tabs[0])
    order = list(dict.fromkeys(order))  # AppTest keeps the elements of the run that called st.rerun beside the new
    assert order[:5] == ["box", "Does statin use prevent dementia?", "Reply to Does statin use prevent dementia?",
                         "Does aspirin prevent stroke?", "Reply to Does aspirin prevent stroke?"], order


def test_r3_the_full_app_keeps_the_oldest_first(page, monkeypatch) -> None:
    import requests

    monkeypatch.setattr(requests, "post", lambda url, json=None, **k: _Reply(400, f"Reply to {json['query']}"))
    at = page(False)
    at.chat_input[0].set_value("First question?").run()
    at.chat_input[0].set_value("Second question?").run()
    shown = [m.value for m in at.tabs[0].markdown if str(m.value) in ("First question?", "Second question?")]
    assert list(dict.fromkeys(shown)) == ["First question?", "Second question?"]
