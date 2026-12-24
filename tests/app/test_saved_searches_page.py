"""P11 M-5: on the public Space the chat tab shows the saved example searches at once, with no request sent.

They are drawn from the committed store only, so they still show when the API, PubMed and Qdrant are all down.
Off a Space (the local build, where a model writes the answers) they are not shown.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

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
    labels = [e.label for e in at.expander]
    for entry in store.searches:
        assert saved.heading(store, entry) in labels
    shown = "\n".join(str(m.value) for m in at.markdown)
    from app.streamlit_app import _as_saved

    for entry in store.searches:
        # A33: shown with the saved heading in place of "Live from PubMed" and no unknown kind; the store is unchanged.
        assert _as_saved(entry["response"]) in shown
    assert sent == [], sent


def test_the_saved_searches_are_not_shown_off_a_space(sent) -> None:
    labels = [e.label for e in _run().expander]
    assert not any(label.startswith(saved.LABEL) for label in labels)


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


def _text_under(node) -> str:
    own = str(getattr(node, "value", "")) if getattr(node, "type", "") == "markdown" else ""
    return "\n".join([own, *(_text_under(c) for c in (getattr(node, "children", None) or {}).values())])


def test_each_saved_search_still_shows_its_whole_abstracts_under_their_labels(sent, monkeypatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    store = saved.load()
    at = _run()
    panels = {e.label: _text_under(e) for e in at.expander}
    checked = 0
    for entry in store.searches:
        text = panels[saved.heading(store, entry)]
        studies = (entry.get("evidence_search") or {}).get("studies") or []
        for n, study in enumerate(studies, 1):
            if study.get("abstract"):
                assert f"Whole abstract: {n}. " in text, (entry["question"], n)
                checked += 1
    assert checked
