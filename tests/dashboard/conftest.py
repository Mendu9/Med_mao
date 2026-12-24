"""Shared fixtures for the dashboard tests. Offline: the committed bundle and this repository's git objects."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app.dashboard import bundle as bundle_io

REPO = Path(__file__).resolve().parents[2]


def git(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, check=False)


@pytest.fixture(scope="session")
def bundle() -> dict:
    return bundle_io.load()


@pytest.fixture(scope="session")
def build_commit(bundle: dict) -> str:
    """The bundle's source commit; tests that re-read sources skip where that history is absent (public clone)."""
    commit = bundle["source"]["commit"]
    if git("cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        pytest.skip(f"source commit {commit[:12]} is not in this clone (expected in a public candidate)")
    return commit


@pytest.fixture()
def bundle_copy(tmp_path: Path) -> Path:
    target = tmp_path / "data"
    shutil.copytree(bundle_io.DATA_DIR, target)
    return target


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def show_json(commit: str, path: str) -> dict:
    """A tracked record at the bundle's source commit (not the working tree, which a public clone lacks)."""
    return json.loads(git("show", f"{commit}:{path}").stdout.decode("utf-8"))
