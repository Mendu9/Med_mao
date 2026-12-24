"""D-03 HA s.3.1: the image's replica is root-owned and read-only, and the process is not root.

The staging probe that refuses a writable image copy is proven in the built image (gate 4); this
holds the Dockerfile that makes it true.
"""
from __future__ import annotations

import re
from pathlib import Path

from mao.rag.retrieval.replica import IMAGE_PATH_ENV, WORK_PATH_ENV

TEXT = (Path(__file__).resolve().parents[2] / "deploy" / "huggingface" / "Dockerfile").read_text(encoding="utf-8")


def _env(name: str) -> str:
    found = re.search(rf"\b{name}=(\S+)", TEXT)
    assert found, name
    return found.group(1)


def test_the_last_user_is_not_root() -> None:
    users = re.findall(r"^USER\s+(\S+)", TEXT, flags=re.MULTILINE)
    assert users and users[-1] not in {"root", "0"}


def test_the_image_copy_is_outside_everything_the_user_owns() -> None:
    image = _env(IMAGE_PATH_ENV)
    assert image.startswith("/opt/mao/")
    assert not re.search(r"chown[^\n]*user[^\n]*/opt", TEXT)
    for rule in ("chown -R root:root /opt/mao", "-type d -exec chmod 0555", "-type f -exec chmod 0444"):
        assert rule in TEXT


def test_the_working_copy_is_somewhere_else() -> None:
    assert _env(WORK_PATH_ENV).startswith("/tmp/")


def test_nothing_changes_the_copy_after_it_is_locked_down() -> None:
    after = TEXT[TEXT.index("-type f -exec chmod 0444"):]
    assert "COPY" not in after
