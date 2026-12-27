"""P04J: an abstract with no labelled conclusion is shown whole and collapsed, never in the answer text.

The API puts it on the result's `evidence_search` metadata (`/chat`) and on the stream's metadata frame; the app
shows it in an expander under its study, both on the live answer and when the conversation is drawn again.
"""
from __future__ import annotations

from typing import Any

import pytest

from tests.app.test_evidence_refusal_is_shown_as_a_refusal import _Recorder

SEARCH = {"studies": [
    {"pmid": "1", "title": "With conclusions", "conclusions": [{"label": "CONCLUSIONS", "text": "C."}], "abstract": []},
    {"pmid": "2", "title": "A guideline", "conclusions": [],
     "abstract": [{"label": "IMPORTANCE", "text": "First section."}, {"label": "", "text": "Second  section."}]},
]}


@pytest.fixture()
def ui(monkeypatch: pytest.MonkeyPatch):
    import app.streamlit_app as module

    recorder = _Recorder()
    monkeypatch.setattr(module, "st", recorder)
    return module, recorder


def _shown(recorder: _Recorder) -> list[tuple[str, tuple[Any, ...]]]:
    return [(n, a) for n, a in recorder.calls if n in ("expander", "markdown")]


@pytest.mark.parametrize("meta", [{"evidence_search": SEARCH}, {"metadata": {"evidence_search": SEARCH}}],
                         ids=["stream frame", "/chat"])
def test_only_the_abstract_without_a_conclusion_is_shown_collapsed(ui, meta) -> None:
    module, recorder = ui
    module._render_collapsed_abstracts(module._collapsed_abstracts(meta))
    assert _shown(recorder) == [("expander", ("Whole abstract: 2. A guideline",)),
                                ("markdown", ("*IMPORTANCE*\n> First section.",)),
                                ("markdown", ("> Second  section.",))]


def test_nothing_is_shown_without_a_search(ui) -> None:
    module, recorder = ui
    module._render_collapsed_abstracts(module._collapsed_abstracts({"metadata": {"sources": []}}))
    assert recorder.calls == []


def test_the_abstracts_are_kept_with_the_message_so_a_redraw_shows_them(ui) -> None:
    module, _ = ui
    kept = module._collapsed_abstracts({"evidence_search": SEARCH})
    assert kept == [{"n": 2, "title": "A guideline", "abstract": SEARCH["studies"][1]["abstract"]}]


def test_a_related_studys_conclusions_are_collapsed_and_numbered_on(ui) -> None:
    """Search 1.3: the answer names a related study without its conclusions; the page folds them."""
    module, recorder = ui
    related = [{"pmid": "3", "title": "Beside", "conclusions": [{"label": "CONCLUSIONS", "text": "D."}], "abstract": []}]
    module._render_collapsed_abstracts(module._collapsed_abstracts({"evidence_search": {**SEARCH, "related": related}}))
    assert _shown(recorder)[-2:] == [("expander", ("Conclusions: 3. Beside",)), ("markdown", ("*CONCLUSIONS*\n> D.",))]
