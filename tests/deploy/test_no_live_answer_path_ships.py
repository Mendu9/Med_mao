"""D-03 HA T-28: tier 3 is the refusal. Nothing that could answer live from PubMed ships (owner, 2026-12-09)."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
#: What an image installs. requirements-optional.txt lists it for offline ingestion; no image installs that.
INSTALLED = ("requirements.txt", "requirements.lock.txt", "requirements.api.lock.txt")


@pytest.mark.parametrize("name", INSTALLED)
def test_biopython_is_not_installed(name: str) -> None:
    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        assert not line.split("#")[0].strip().lower().startswith("biopython"), line


def test_no_deployment_sets_a_pubmed_contact() -> None:
    files = [p for p in (ROOT / "deploy").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    for path in [*files, ROOT / "Dockerfile"]:
        assert "PUBMED_EMAIL" not in path.read_text(encoding="utf-8", errors="replace"), path
