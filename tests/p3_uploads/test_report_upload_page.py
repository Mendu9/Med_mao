"""The upload under the question box: off by default; on, it offers terms, ticks none, and forgets the file."""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from streamlit.proto.Common_pb2 import FileURLs
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.testing.v1 import AppTest

from app import report_upload
from mao.public_search import report_reader
from mao.public_search.report_reader import Reading

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")
STORES: list = []
SECRET = b"%PDF Oluwaseun Kowalski"


def _uploaded() -> UploadedFile:
    """A file in Streamlit's own store, as the browser's upload puts it there."""
    context = get_script_run_ctx()
    record = UploadedFileRec("file-1", "kowalski_oluwaseun.pdf", "application/pdf", SECRET)
    context.uploaded_file_mgr.add_file(context.session_id, record)
    STORES.append(context.uploaded_file_mgr)
    return UploadedFile(record, FileURLs(file_id="file-1", upload_url="", delete_url=""))


@pytest.fixture()
def page(monkeypatch: pytest.MonkeyPatch):
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in ("SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SPACE_ID", "owner/space")
    return AppTest.from_file(APP, default_timeout=60)


def _agreed(page: AppTest) -> AppTest:
    return page.run().checkbox(key="report_agreed").check().run()


def _upload(monkeypatch: pytest.MonkeyPatch, reading: Reading) -> list[str]:
    """Uploads on, one file waiting in the first uploader; the keys the page asks uploaders by."""
    keys: list[str] = []

    def uploader(*_: object, key: str, **__: object) -> UploadedFile | None:
        keys.append(key)
        return _uploaded() if key == "report_file_0" else None

    monkeypatch.setattr(report_upload, "ON", True)
    monkeypatch.setattr(report_upload.st, "file_uploader", uploader)
    monkeypatch.setattr(report_reader, "read", lambda data: reading)
    return keys


def _shown(at: AppTest) -> str:
    assert not at.exception, [e.message for e in at.exception]
    return "\n".join(str(e.value) for kind in (at.markdown, at.caption, at.info, at.warning) for e in kind)


def test_uploads_are_off_until_the_owner_says_yes(page: AppTest) -> None:
    assert report_upload.ON is False
    assert report_upload.LABEL not in [e.label for e in page.run().expander]


def test_no_file_can_be_chosen_before_the_visitor_has_agreed(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    keys = _upload(monkeypatch, Reading("terms", ("stroke",)))
    at = page.run()
    assert at.checkbox(key="report_agreed").value is False and keys == []
    assert report_upload.WHAT_HAPPENS in _shown(at)
    at.checkbox(key="report_agreed").check().run()
    assert keys


def test_the_terms_are_offered_and_none_is_ticked(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    _upload(monkeypatch, Reading("terms", ("dimethyl fumarate", "multiple sclerosis")))
    at = _agreed(page)
    boxes = [c for c in at.checkbox if c.key.startswith("report_term_")]
    assert [(c.label, c.value) for c in boxes] == [("multiple sclerosis", False), ("dimethyl fumarate", False)]
    shown = _shown(at)
    assert report_upload.NOT_ABOUT_YOU in shown and report_upload.WITH_ANOTHER in shown
    assert at.button(key="report_search").disabled


def test_the_file_and_its_name_are_forgotten_once_it_is_read(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    keys = _upload(monkeypatch, Reading("terms", ("stroke",)))
    at = _agreed(page)
    assert keys == ["report_file_0", "report_file_1"]  # the next run asks for a new, empty uploader
    kept = str(at.session_state.filtered_state).lower()
    assert "kowalski" not in kept and "kowalski" not in _shown(at).lower()


def test_streamlits_own_store_no_longer_holds_the_file_when_it_is_read(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Streamlit keeps an upload until the visitor's session ends; the page says it is dropped as soon as it is read."""
    _upload(monkeypatch, Reading("terms", ("stroke",)))
    held: list[int] = []
    monkeypatch.setattr(report_reader, "read", lambda data: held.append(
        sum(len(files) for files in STORES[-1].file_storage.values())) or Reading("terms", ("stroke",)))
    _shown(_agreed(page))
    assert held == [0]


def test_ticked_terms_are_searched_as_a_typed_question_is(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    _upload(monkeypatch, Reading("terms", ("dimethyl fumarate", "multiple sclerosis")))
    sent: list[dict] = []

    def post(url: str, *_: object, json: dict, **__: object) -> None:
        sent.append({"url": url, **json})
        raise requests.exceptions.ConnectionError

    monkeypatch.setattr(requests, "post", post)
    at = _agreed(page)
    for box in at.checkbox:
        if box.key.startswith("report_term_"):
            box.check()
    at.run().button(key="report_search").click().run()
    assert sent and {s["query"] for s in sent} == {"What does research say about multiple sclerosis and dimethyl fumarate?"}
    assert all("report" not in key for s in sent for key in s["metadata"])


@pytest.mark.parametrize("kind", sorted(report_reader.MESSAGES))
def test_every_other_ending_is_said_plainly(page: AppTest, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    _upload(monkeypatch, Reading(kind))
    at = _agreed(page)
    assert report_reader.MESSAGES[kind] in _shown(at)
    assert not [c for c in at.checkbox if c.key.startswith("report_term_")]


def test_more_terms_than_a_study_can_be_about_are_not_searched(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    _upload(monkeypatch, Reading("terms", ("stroke", "epilepsy", "migraine", "aphasia"), all_pages=False))
    at = _agreed(page)
    assert report_reader.PART_READ in _shown(at)
    for box in at.checkbox:
        if box.key.startswith("report_term_"):
            box.check()
    at.run()
    assert report_upload.TOO_MANY in _shown(at) and at.button(key="report_search").disabled


def test_the_terms_can_be_removed(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    _upload(monkeypatch, Reading("terms", ("stroke",)))
    at = _agreed(page)
    at.button(key="report_forget").click().run()
    assert "report_reading" not in at.session_state


def test_taking_the_agreement_back_removes_the_terms(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    _upload(monkeypatch, Reading("terms", ("stroke",)))
    at = _agreed(page)
    assert "report_reading" in at.session_state
    at.checkbox(key="report_agreed").uncheck().run()
    assert "report_reading" not in at.session_state
