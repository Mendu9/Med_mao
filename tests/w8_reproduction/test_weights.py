"""Local weight identity against the candidate manifests (protocol 1.2.8: Local weight identity)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.w8_repro.weights import MANIFESTS, verify_weights

REV = "c" * 40


def _model(tmp_path: Path) -> tuple[Path, dict]:
    d = tmp_path / "model"
    d.mkdir()
    files = {"config.json": b'{"a": 1}', "README.md": b"readme", "model.safetensors": b"\x00" * 64}
    for name, data in files.items():
        (d / name).write_bytes(data)
    (d / "W8_PINNED_REVISION").write_bytes(REV.encode() + b"\r\n")   # stored with CRLF, compared stripped
    (d / ".cache").mkdir()
    manifest = {"local": {"files": {n: {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
                                    for n, b in files.items()}}}
    return d, manifest


def test_a_matching_directory_verifies(tmp_path: Path) -> None:
    d, manifest = _model(tmp_path)
    assert verify_weights(d, manifest, REV) == []


def test_readme_files_are_verified_too(tmp_path: Path) -> None:
    d, manifest = _model(tmp_path)
    (d / "README.md").write_bytes(b"changed")
    assert any("README.md" in p for p in verify_weights(d, manifest, REV))


def test_missing_extra_and_differing_files_and_marker(tmp_path: Path) -> None:
    d, manifest = _model(tmp_path)
    (d / "config.json").unlink()
    (d / "added_tokens.json").write_bytes(b"{}")
    (d / "model.safetensors").write_bytes(b"\x01" * 64)
    (d / "W8_PINNED_REVISION").write_text("d" * 40, encoding="utf-8")
    problems = verify_weights(d, manifest, REV)
    assert any("missing file: config.json" in p for p in problems)
    assert any("unexpected file: added_tokens.json" in p for p in problems)
    assert any("sha256 differs: model.safetensors" in p for p in problems)
    assert any("marker differs" in p for p in problems)


def test_the_pinned_manifests_list_files_with_size_and_sha256() -> None:
    for path in MANIFESTS.values():
        files = json.loads(path.read_text(encoding="utf-8"))["local"]["files"]
        assert files and all({"bytes", "sha256"} <= set(v) for v in files.values())
