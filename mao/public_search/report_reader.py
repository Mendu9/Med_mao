"""Read an uploaded PDF for its medical terms, in a process of its own (senior reviewer, 2026-12-25).

`read` takes the file's bytes and gives back a `Reading`: terms of `report_terms`, or one of the fixed reasons why there
are none. The file is opened in a child process that gets none of this app's keys and, on Linux, may not look into this
process, where they are (`_closed_to_others`). It is stopped after `SECONDS`, and ends
with the file and its text in its memory: neither is written, logged, sent or handed back. What the child answers is
checked against `report_terms.every_term` again, so that a file that takes the PDF library over still cannot put a word
of its own on the page.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from mao.public_search import report_terms

ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 10_000_000
MAX_PAGES = 60
MAX_CHARS = 200_000
#: Every upload ends in under 20 seconds; the rest is the page's own time.
SECONDS = 15
#: In the reader process, on Linux: enough for the PDF library and the word lists, not for a file built to fill memory.
MAX_MEMORY = 1_000_000_000
#: A page number or a stamp on a scan is not a text.
_FEW_LETTERS = 20

_TYPE_INSTEAD = "You can type a question in the search box instead."
MESSAGES = {
    "no_terms": f"We found no medical term that we know in this report. {_TYPE_INSTEAD}",
    "no_text": f"This PDF holds no text that can be read. It may be a scan or a photo. {_TYPE_INSTEAD}",
    "locked": f"This PDF is protected, for example with a password, so it could not be opened. {_TYPE_INSTEAD}",
    "damaged": f"This file could not be opened as a PDF. {_TYPE_INSTEAD}",
    "too_large": f"This file is too large. The limit is {MAX_BYTES // 1_000_000} MB. {_TYPE_INSTEAD}",
    "slow": f"Reading this PDF took too long, so it was stopped. {_TYPE_INSTEAD}",
    "busy": "Other reports are being read right now. Please try again in a minute.",
}
KINDS = frozenset(MESSAGES) | {"terms"}
PART_READ = f"Only a part of this report was read: at most {MAX_PAGES} pages, and only pages that can be read."

_COMMAND = (sys.executable, "-m", "mao.public_search.report_reader")
_SLOTS = threading.BoundedSemaphore(2)
#: What a Python process needs to start; everything else of the environment, the keys above all, stays here.
_PASSED_ON = ("PATH", "SYSTEMROOT", "PYTHONPATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL")


@dataclass(frozen=True)
class Reading:
    kind: str
    terms: tuple[str, ...] = ()
    all_pages: bool = True


def _environment() -> dict[str, str]:
    return {name: os.environ[name] for name in _PASSED_ON if name in os.environ} | {
        "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def _checked(answer: bytes) -> Reading:
    try:
        said = json.loads(answer)
        kind, terms, all_pages = said["kind"], said.get("terms", []), said.get("all_pages", True)
        if kind not in KINDS or not isinstance(terms, list):
            return Reading("damaged")
    except (ValueError, TypeError, KeyError):
        return Reading("damaged")
    if kind != "terms":
        return Reading(kind, all_pages=all_pages is not False)
    ours = tuple(term for term in dict.fromkeys(t for t in terms if isinstance(t, str)) if term in report_terms.every_term())
    return Reading("terms", ours, all_pages is True) if ours else Reading("no_terms", all_pages=all_pages is True)


def _closed_to_others() -> None:
    """Linux: no other process of this user may read this one's memory or its environment, and it leaves no memory dump."""
    if sys.platform == "linux":
        import ctypes

        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, no


def read(data: bytes) -> Reading:
    """The terms of the PDF *data*, or why there are none. It always returns, and never raises for a file."""
    if len(data) > MAX_BYTES:
        return Reading("too_large")
    if not _SLOTS.acquire(blocking=False):
        return Reading("busy")
    try:
        _closed_to_others()
        done = subprocess.run(_COMMAND, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=ROOT,
                              env=_environment(), timeout=SECONDS, check=False)
        return _checked(done.stdout)
    except subprocess.TimeoutExpired:
        return Reading("slow")
    except OSError:
        return Reading("damaged")
    finally:
        _SLOTS.release()


def _text(data: bytes) -> tuple[str, bool]:
    """The text of the first pages with what is typed into form fields, and whether that is all of it."""
    from pypdf import PasswordType, PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and reader.decrypt("") == PasswordType.NOT_DECRYPTED:
        raise PermissionError
    parts = [str(field.get("/V") or "") for field in (reader.get_fields() or {}).values()]
    size, pages, unread = sum(map(len, parts)), len(reader.pages), 0
    for number in range(min(pages, MAX_PAGES)):
        if size > MAX_CHARS:
            return "\n".join(parts)[:MAX_CHARS], False
        try:
            parts.append(reader.pages[number].extract_text() or "")
        except Exception:  # noqa: BLE001 - one page that cannot be read does not lose the others
            unread += 1
            continue
        size += len(parts[-1])
    if unread and not size:
        raise ValueError
    return "\n".join(parts)[:MAX_CHARS], pages <= MAX_PAGES and size <= MAX_CHARS and not unread


def _answer(data: bytes) -> dict:
    from pypdf.errors import DependencyError, FileNotDecryptedError

    try:
        text, all_pages = _text(data)
    except (PermissionError, DependencyError, FileNotDecryptedError):  # AES needs a library that may not be installed
        return {"kind": "locked"}
    except Exception:  # noqa: BLE001 - whatever the library says about a broken file, and it may quote the file
        return {"kind": "damaged"}
    if sum(map(str.isalpha, text)) < _FEW_LETTERS:
        return {"kind": "no_text"}
    terms = report_terms.found(text)
    return {"kind": "terms", "terms": terms, "all_pages": all_pages} if terms else {"kind": "no_terms", "all_pages": all_pages}


def _limit_itself() -> None:
    try:
        import resource
    except ImportError:  # Windows: the time limit alone
        return
    resource.setrlimit(resource.RLIMIT_AS, (MAX_MEMORY, MAX_MEMORY))
    resource.setrlimit(resource.RLIMIT_CPU, (SECONDS + 5, SECONDS + 5))  # also if this app is gone
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # no memory dump on disk


if __name__ == "__main__":
    _limit_itself()
    sys.stdout.write(json.dumps(_answer(sys.stdin.buffer.read())))
