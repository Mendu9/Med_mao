"""Local weight identity (protocol 1.2.8: Local weight identity; interpretation 1.2.4/T-9).

Every file the pinned candidate manifest lists (README files included) must have the manifest's size and sha256;
the directory may hold no other file except the ``W8_PINNED_REVISION`` marker and ``.cache/``; the marker, stripped
of surrounding whitespace, must equal the revision. The download-time etags are corroboration only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MARKER = "W8_PINNED_REVISION"
REPO = Path(__file__).resolve().parents[2]
MANIFESTS = {
    "openbmb/MiniCPM5-1B": REPO / "manifests" / "candidates" / "model.openbmb--minicpm5-1b.json",
    "Qwen/Qwen3-0.6B": REPO / "manifests" / "candidates" / "model.qwen--qwen3-0.6b.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_weights(model_dir: Path, manifest: dict[str, Any], revision: str) -> list[str]:
    """Problems (empty list = verified). Never downloads, never repairs."""
    problems: list[str] = []
    if not model_dir.is_dir():
        return [f"model directory missing: {model_dir.name}"]
    marker = model_dir / MARKER
    if not marker.is_file():
        problems.append("revision marker missing")
    elif marker.read_text(encoding="utf-8").strip() != revision:
        problems.append("revision marker differs from the pinned revision")
    listed: dict[str, Any] = manifest["local"]["files"]
    for name, want in sorted(listed.items()):
        path = model_dir / name
        if not path.is_file():
            problems.append(f"missing file: {name}")
            continue
        if path.stat().st_size != int(want["bytes"]):
            problems.append(f"size differs: {name}")
            continue
        if _sha256(path) != want["sha256"]:
            problems.append(f"sha256 differs: {name}")
    allowed = set(listed) | {MARKER, ".cache"}
    extra = sorted(p.name for p in model_dir.iterdir() if p.name not in allowed)
    problems.extend(f"unexpected file: {name}" for name in extra)
    return problems


def verify_candidate(model_id: str, model_dir: Path, revision: str) -> list[str]:
    manifest = json.loads(MANIFESTS[model_id].read_text(encoding="utf-8"))
    return verify_weights(model_dir, manifest, revision)


__all__ = ["MANIFESTS", "MARKER", "verify_candidate", "verify_weights"]
