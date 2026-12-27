"""P11 M-5: on the public Space the chat tab shows the saved example searches at once, with no request sent.

They are drawn from the committed store only, so they still show when the API, PubMed and Qdrant are all down.
Off a Space (the local build, where a model writes the answers) they are not shown.
"""
from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from app import public_page
from mao.public_search import saved

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")
SPACE_VARS = ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY")


@pytest.fixture()
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every HTTP request the page tries; each fails, as when the API is down."""
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in SPACE_VARS:
        monkeypatch.delenv(name, raising=False)
    tried: list[str] = []

    def down(self, method, url, *a, **k):
        tried.append(str(url))
        raise requests.exceptions.ConnectionError("down")

    monkeypatch.setattr(requests.sessions.Session, "request", down)
    return tried


def _run() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def test_a_public_space_shows_every_saved_search_with_its_label_and_date(sent, monkeypatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    store = saved.load()
    assert store is not None
    at = _run()
    # S9: one folded part with a list to choose from, in place of one part for each saved search.
    assert [e.label for e in at.expander].count(public_page.SAVED_SEARCHES) == 1
    assert at.selectbox(key="saved_search").options == [entry["question"] for entry in store.searches]
    from app.streamlit_app import _as_saved

    for entry in store.searches:
        # A33: shown with the saved heading in place of "Live from PubMed" and no unknown kind; the store is unchanged.
        assert _as_saved(entry["response"]) in (text := _opened(at, entry["question"]))
        assert saved.heading(store, entry) in text and not re.search(r"(?<!\]\()https?://", text)
    assert sent == [], sent


def _opened(at: AppTest, heading: str) -> str:
    """The text of the saved searches when *heading* is chosen."""
    at.selectbox(key="saved_search").set_value(heading).run()
    assert not at.exception, [e.message for e in at.exception]
    return next(_text_under(e) for e in at.expander if e.label == public_page.SAVED_SEARCHES)


def test_the_saved_searches_are_not_shown_off_a_space(sent) -> None:
    labels = [e.label for e in _run().expander]
    assert public_page.SAVED_SEARCHES not in labels


def _expanders_inside_expanders(node, inside: bool = False) -> list[str]:
    """The label of every expander that sits inside another one, anywhere in the page."""
    found = []
    is_expander = getattr(node, "type", "") == "expander"
    if is_expander and inside:
        found.append(str(getattr(node, "label", "")))
    for child in (getattr(node, "children", None) or {}).values():
        found += _expanders_inside_expanders(child, inside or is_expander)
    return found


def test_no_expander_is_inside_another_on_a_public_space(sent, monkeypatch) -> None:
    """In-image test, 2026-12-19: Streamlit 1.40, the Space's locked version, refuses an expander inside an expander
    and stops the page there; later versions allow it, so this reads the page's own tree on any version."""
    monkeypatch.setenv("SPACE_ID", "owner/space")
    at = _run()
    assert _expanders_inside_expanders(at._tree) == []
    for option in at.selectbox(key="saved_search").options:
        at.selectbox(key="saved_search").set_value(option).run()
        assert _expanders_inside_expanders(at._tree) == [] and not at.exception


def _text_under(node) -> str:
    own = str(getattr(node, "value", "")) if getattr(node, "type", "") == "markdown" else ""
    return "\n".join([own, *(_text_under(c) for c in (getattr(node, "children", None) or {}).values())])


def test_each_saved_search_still_shows_its_whole_abstracts_under_their_labels(sent, monkeypatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    store = saved.load()
    at = _run()
    checked = 0
    for entry in store.searches:
        text = _opened(at, entry["question"])
        studies = (entry.get("evidence_search") or {}).get("studies") or []
        for n, study in enumerate(studies, 1):
            if study.get("abstract"):
                assert f"Whole abstract: {n}. " in text, (entry["question"], n)
                checked += 1
    assert checked
