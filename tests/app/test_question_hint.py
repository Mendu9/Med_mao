"""Owner, 2026-12-23: beside the question box, the public page says each question is searched on its own."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.public_page import NO_NAMES, QUESTION_HINT

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")


def test_the_hint_is_the_owners_text() -> None:
    assert QUESTION_HINT == "Each question is searched on its own. Name the condition or medicine each time."
    assert NO_NAMES == "Do not type names or personal details."


@pytest.mark.parametrize("public", [True, False])
def test_the_hint_is_shown_once_and_only_on_the_public_page(monkeypatch: pytest.MonkeyPatch, public: bool) -> None:
    """Elsewhere a question is answered with its conversation, so the sentence would be untrue."""
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE"):
        monkeypatch.delenv(name, raising=False)
    if public:
        monkeypatch.setenv("SPACE_ID", "someone/demo")
    page = AppTest.from_file(APP, default_timeout=60).run()
    shown = [caption.value for tab in page.tabs[:1] for caption in tab.caption]
    assert shown.count(f"{NO_NAMES} {QUESTION_HINT}") == (1 if public else 0)
