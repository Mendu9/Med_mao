"""Owner, 2026-12-20: PDF uploads are off for release 1, so the app shows no upload control anywhere."""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import public_page

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")


@pytest.fixture()
def page(monkeypatch: pytest.MonkeyPatch):
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return lambda: AppTest.from_file(APP, default_timeout=60).run()


@pytest.mark.parametrize("space", [False, True])
def test_no_page_shows_an_upload_control_and_the_invented_report_stays(page, monkeypatch, space: bool) -> None:
    if space:
        monkeypatch.setenv("SPACE_ID", "owner/space")
        # A33: the tab is hidden on the public page until PDF uploads return; its public form stays tested, so that
        # REPORT_TAB_ON_PUBLIC_PAGE alone can bring it back.
        monkeypatch.setattr(public_page, "REPORT_TAB_ON_PUBLIC_PAGE", True)
    at = page()
    assert not at.exception, [e.message for e in at.exception]
    tab = next(t for t in at.tabs if t.label == "Patient Report")
    assert [e for e in tab if e.type == "file_uploader"] == []
    assert "invented" in next(c for c in at.checkbox if c.key == "report_use_demo").label


def test_the_app_never_sends_a_report_attachment() -> None:
    source = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "file_uploader" not in source
    assert '"report_b64"' not in source
