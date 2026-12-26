"""Every file a visitor may upload ends with terms or one plain reason, and nothing else of it comes back."""
from __future__ import annotations

import io
import json
import logging
import os
import threading
import time

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.errors import DependencyError
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from mao.public_search import report_reader, report_terms

NAME = "Oluwaseun Kowalski"


def _pdf(*pages: list[str], form: dict[str, str] | None = None) -> bytes:
    out = io.BytesIO()
    canvas = Canvas(out, pagesize=A4)
    for lines in pages:
        for i, line in enumerate(lines):
            canvas.drawString(60, 780 - 14 * i, line)
        for i, (name, value) in enumerate((form or {}).items()):
            canvas.acroForm.textfield(name=name, value=value, x=60, y=400 - 40 * i, width=300, height=20)
        canvas.showPage()
    canvas.save()
    return out.getvalue()


LETTER = _pdf([f"Name: {NAME}", "Atrial fibrillation. Warfarin 3 mg daily.", "Mother had epilepsy."])


def _locked(password: str) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(LETTER)))
    writer.encrypt(password, owner_password="owner", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_a_letter_gives_its_terms_and_nothing_else() -> None:
    reading = report_reader.read(LETTER)
    assert reading == report_reader.Reading("terms", ("warfarin", "atrial fibrillation", "epilepsy"), all_pages=True)


@pytest.mark.parametrize(("data", "kind"), [
    (_pdf([]), "no_text"),                                        # a scan: a page without text
    (_pdf(["Dear Sanjay,", "Thank you for your letter of Tuesday."]), "no_terms"),
    (_locked("secret"), "locked"),
    (LETTER[:200] + b"\x00" * 50, "damaged"),
    (b"", "damaged"),
    (b"PK\x03\x04 this is a Word file", "damaged"),
    (b"%PDF-1.7\n" + b"0" * (report_reader.MAX_BYTES + 1), "too_large"),
], ids=["scan", "no terms", "password", "cut off", "empty", "not a PDF", "too large"])
def test_a_file_that_gives_no_terms_says_why(data: bytes, kind: str) -> None:
    assert report_reader.read(data) == report_reader.Reading(kind)


def test_a_file_with_only_an_owner_password_is_read() -> None:
    assert "warfarin" in report_reader.read(_locked("")).terms


def test_a_lock_this_installation_cannot_open_is_a_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_library(*_: object) -> None:
        raise DependencyError("cryptography is required for AES")

    monkeypatch.setattr(PdfReader, "decrypt", no_library)
    assert report_reader._answer(_locked("")) == {"kind": "locked"}
    monkeypatch.setattr(PdfReader, "__init__", no_library)
    assert report_reader._answer(LETTER) == {"kind": "locked"}


def test_what_is_typed_into_a_form_is_read() -> None:
    assert "epilepsy" in report_reader.read(_pdf(["Clinic form, please complete all fields"], form={"dx": "Epilepsy"})).terms


def test_a_very_long_report_is_read_in_part_and_says_so_in_time() -> None:
    pages = [[f"Page {i}. Warfarin was continued and the blood pressure was measured again. " for _ in range(50)]
             for i in range(report_reader.MAX_PAGES + 40)]
    start = time.monotonic()
    reading = report_reader.read(_pdf(*pages))
    assert reading.kind == "terms" and "warfarin" in reading.terms and not reading.all_pages
    assert time.monotonic() - start < 20


def test_a_reader_that_hangs_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report_reader, "SECONDS", 1)
    monkeypatch.setattr(report_reader, "_COMMAND", (*report_reader._COMMAND[:1], "-c", "import time; time.sleep(60)"))
    start = time.monotonic()
    assert report_reader.read(LETTER) == report_reader.Reading("slow")
    assert time.monotonic() - start < 10


def _answering(monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    monkeypatch.setattr(report_reader, "_COMMAND", (*report_reader._COMMAND[:1], "-c", f"print({answer!r})"))


def test_whatever_the_reader_process_says_only_our_own_words_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    _answering(monkeypatch, json.dumps({"kind": "terms", "terms": [NAME, "warfarin", 7], "all_pages": True}))
    assert report_reader.read(LETTER).terms == ("warfarin",)


@pytest.mark.parametrize("answer", ["", "[]", '{"kind": "' + NAME + '"}', '{"kind": "terms", "terms": 5}', '{"kind": ["terms"]}'])
def test_an_answer_that_is_not_one_of_ours_is_a_damaged_file(monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    _answering(monkeypatch, answer)
    assert report_reader.read(LETTER) == report_reader.Reading("damaged")


def test_the_reader_process_gets_none_of_our_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENROUTER_API_KEY", "QDRANT_API_KEY", "HF_TOKEN", "DATABASE_URL"):
        monkeypatch.setenv(name, "x")
    assert not [name for name in report_reader._environment() if "KEY" in name or "TOKEN" in name or "URL" in name]


def test_only_a_few_reports_are_read_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report_reader, "_SLOTS", threading.BoundedSemaphore(1))
    with report_reader._SLOTS:
        assert report_reader.read(LETTER) == report_reader.Reading("busy")
    assert report_reader.read(LETTER).kind == "terms"  # the place is free again


def test_nothing_is_logged_or_written(caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str], tmp_path,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("TMP", "TEMP", "TMPDIR"):
        monkeypatch.setenv(name, str(tmp_path))
    with caplog.at_level(logging.DEBUG):
        report_reader.read(LETTER)
        report_reader.read(LETTER[:300])
    printed = capfd.readouterr()
    assert not caplog.records and not printed.out and not printed.err and not os.listdir(tmp_path)


def test_every_kind_has_one_plain_sentence_or_two() -> None:
    for kind in report_reader.KINDS - {"terms"}:
        assert report_reader.MESSAGES[kind].endswith(".") and NAME not in report_reader.MESSAGES[kind]
    assert set(report_reader.MESSAGES) == report_reader.KINDS - {"terms"}


def test_the_terms_of_a_hostile_text_are_found_in_time() -> None:
    start = time.monotonic()
    for text in ("a" * report_reader.MAX_CHARS, "beta-" * (report_reader.MAX_CHARS // 5), "vitamin a, " * (report_reader.MAX_CHARS // 11)):
        report_terms.found(text[:report_reader.MAX_CHARS])
    assert time.monotonic() - start < 15


def test_a_page_that_cannot_be_read_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    from pypdf import PageObject

    whole = PageObject.extract_text
    monkeypatch.setattr(PageObject, "extract_text", lambda self: whole(self) if self.page_number else 1 / 0)
    answer = report_reader._answer(_pdf(["Warfarin"], ["Epilepsy was diagnosed some years ago."]))
    assert answer == {"kind": "terms", "terms": ("epilepsy",), "all_pages": False}
    assert report_reader._answer(_pdf(["Warfarin"])) == {"kind": "damaged"}


def test_a_report_read_in_part_without_a_term_says_that_it_was_read_in_part(monkeypatch: pytest.MonkeyPatch) -> None:
    _answering(monkeypatch, json.dumps({"kind": "no_terms", "all_pages": False}))
    assert report_reader.read(LETTER) == report_reader.Reading("no_terms", all_pages=False)


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="Linux only")
def test_the_reader_process_cannot_read_this_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review MEDIUM-2: the same user may read another process's keys in /proc, unless that process forbids it."""
    monkeypatch.setattr(report_reader, "_COMMAND", (*report_reader._COMMAND[:1], "-c",
                        "import os, json\ntry:\n open(f'/proc/{os.getppid()}/environ', 'rb').read()\n"
                        "except PermissionError:\n print(json.dumps({'kind': 'locked'}))"))
    assert os.getuid() != 0
    assert report_reader.read(LETTER) == report_reader.Reading("locked")
