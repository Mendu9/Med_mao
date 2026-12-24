"""A26 (owner ruling, 2026-12-19): the release L4 runs in the lock-exact Linux test container, and the run fails first
if any installed version differs from requirements.lock.txt. scripts/check_lock_exact.py is that check."""
from __future__ import annotations

from pathlib import Path

from scripts.check_lock_exact import constraints, differences, read_lock

ROOT = Path(__file__).resolve().parents[2]

LOCK = """\
# a comment
fastapi==0.165.2 \\
    --hash=sha256:aaa
Pydantic_Core==2.41.0 \\
    --hash=sha256:bbb \\
    --hash=sha256:ccc
streamlit==1.40.0 ; python_version >= "3.9" \\
    --hash=sha256:ddd
torch @ https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl \\
    --hash=sha256:eee
en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl \\
    --hash=sha256:fff
"""


def test_the_lock_is_read_by_canonical_name_and_exact_version(tmp_path: Path) -> None:
    lock = tmp_path / "lock.txt"
    lock.write_text(LOCK, encoding="utf-8")
    assert read_lock(lock) == {"fastapi": "0.165.2", "pydantic-core": "2.41.0", "streamlit": "1.40.0",
                               "torch": "2.15.0+cpu", "en-core-web-sm": "3.8.0"}


def test_the_constraints_pin_every_locked_package_by_name(tmp_path: Path) -> None:
    lock = tmp_path / "lock.txt"
    lock.write_text(LOCK, encoding="utf-8")
    assert constraints(read_lock(lock)).splitlines() == [
        "fastapi==0.165.2", "pydantic-core==2.41.0", "streamlit==1.40.0", "torch==2.15.0+cpu", "en-core-web-sm==3.8.0"]


def test_a_lock_line_in_a_form_it_cannot_read_fails_closed(tmp_path: Path) -> None:
    """Review of the in-image fixes, LOW-1: a skipped line would be a package never checked."""
    import pytest

    for line in ("weird===1.0 \\", "extra[x]==1.0 \\", "pkg @ git+https://example.org/pkg.git \\"):
        lock = tmp_path / "lock.txt"
        lock.write_text(line + "\n    --hash=sha256:aaa\n", encoding="utf-8")
        with pytest.raises(ValueError):
            read_lock(lock)


def test_an_exact_install_has_no_difference() -> None:
    locked = {"fastapi": "0.165.2", "streamlit": "1.40.0"}
    assert differences(locked, {"fastapi": "0.165.2", "streamlit": "1.40.0", "pytest": "9.0.3"}) == []


def test_a_different_version_or_a_missing_package_is_a_difference() -> None:
    locked = {"fastapi": "0.165.2", "streamlit": "1.40.0", "torch": "2.15.0+cpu"}
    found = differences(locked, {"fastapi": "0.165.3", "torch": "2.15.0+cpu"})
    assert found == ["fastapi: locked 0.165.2, installed 0.165.3", "streamlit: locked 1.40.0, not installed"]


def test_a_name_is_compared_in_its_canonical_form() -> None:
    assert differences({"pydantic-core": "2.41.0"}, {"Pydantic_Core": "2.41.0"}) == []


def test_the_committed_lock_reads_every_pin() -> None:
    locked = read_lock(ROOT / "requirements.lock.txt")
    pins = sum(1 for line in (ROOT / "requirements.lock.txt").read_text(encoding="utf-8").splitlines()
               if line and not line[0].isspace() and not line.startswith("#"))
    assert len(locked) == pins > 100
    assert locked["streamlit"] == "1.40.0" and locked["torch"] == "2.15.0+cpu"
