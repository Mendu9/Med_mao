"""No test of these folders may open a real `.env`: it holds the owner's keys. A file of that name in the test's own temporary folder is allowed."""
from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Iterator

import pytest

_TEMPORARY = os.path.realpath(tempfile.gettempdir())
_watching = False
_opened: list[str] = []


def _hook(event: str, args: tuple) -> None:
    if not _watching or event != "open" or not isinstance(args[0], str | bytes | os.PathLike):
        return
    path = os.path.realpath(os.fsdecode(args[0]))
    if os.path.basename(path).lower().startswith(".env") and not path.startswith(_TEMPORARY + os.sep):
        _opened.append(path)
        raise PermissionError("a test tried to open a real .env file")


sys.addaudithook(_hook)         # sees open(), Path.read_text() and os.open(), also for a file that is not there


@pytest.fixture(autouse=True)
def no_real_env() -> Iterator[list[str]]:
    """Fails the test also when the code under test swallows the refusal."""
    global _watching
    _opened.clear()
    _watching = True
    yield _opened
    _watching = False
    assert _opened == [], "a test tried to open a real .env file"
