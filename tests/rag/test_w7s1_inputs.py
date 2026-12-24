"""W7-S1 S10: pinned inputs are refused unless their bytes are the recorded ones."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import w7s1_inputs as inputs


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes) -> Path:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "x.bin").write_bytes(content)
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"schema": "mao.w7s1.inputs/1.0.0", "inputs": {
        "x": {"file": "x.bin", "sha256": inputs._hash(cache / "x.bin", "sha256")}}}), encoding="utf-8")
    monkeypatch.setattr(inputs, "CACHE", cache)
    monkeypatch.setattr(inputs, "MANIFEST", manifest)
    return cache


def test_recorded_bytes_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(tmp_path, monkeypatch, b"pinned")
    assert inputs.verify() == {"verified": ["x"]}


def test_changed_bytes_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = _setup(tmp_path, monkeypatch, b"pinned")
    (cache / "x.bin").write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="do not verify"):
        inputs.verify()


def test_the_committed_manifest_pins_licences_and_checksums() -> None:
    manifest = json.loads(inputs.MANIFEST.read_text(encoding="utf-8"))
    assert manifest["inputs"]["primekg_nodes"]["md5"] == "7f9ab4109c54049e819ecd14e15a6038"
    assert manifest["inputs"]["primekg_nodes"]["license"].startswith("CC0")
    assert manifest["inputs"]["mondo"]["license"].startswith("CC-BY-4.0")
    assert manifest["exports"]["passages"]["chunk_ids_digest"] == inputs.SECTION_AWARE_DIGEST
