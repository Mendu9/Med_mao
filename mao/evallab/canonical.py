"""Canonical JSON, digests and source pins for the Evaluation Lab store.

A *source pin* is how the Lab refers to anything it did not make: repository-relative path, the
sha256 of its content and the git blob id of the same content. Content is hashed with line endings
normalised to LF - exactly the bytes git stores - so a pin made on a Windows checkout
(``core.autocrlf``) and one made on Linux agree; the git blob id makes the pin checkable against
``git rev-parse <commit>:<path>``. A source whose content no longer matches its pin is refused
(:class:`SourceTamperedError`); nothing is re-derived from a file the Lab cannot prove is the one it
imported.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


class SourceTamperedError(ValueError):
    """A pinned source's content no longer matches its recorded digest."""


def canonical_json(obj: Any) -> str:
    """sort_keys, compact, UTF-8 (the Group-D canonical form)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_of(obj: Any) -> str:
    """sha256 over the canonical JSON of *obj*."""
    return sha256_text(canonical_json(obj))


def normalised_bytes(path: Path) -> bytes:
    """File content with CRLF -> LF (what git stores for a text file under autocrlf)."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def git_blob_id(content: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


@dataclass(frozen=True)
class SourcePin:
    path: str  # repository-relative, POSIX separators
    sha256: str  # of the LF-normalised content
    git_blob: str
    size: int

    def as_dict(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "git_blob": self.git_blob, "size": self.size}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SourcePin:
        return cls(str(data["path"]), str(data["sha256"]), str(data["git_blob"]), int(data["size"]))


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def pin_source(path: Path | str, root: Path = REPO_ROOT) -> SourcePin:
    full = (root / path) if not Path(path).is_absolute() else Path(path)
    content = normalised_bytes(full)
    return SourcePin(_relative(full, root), hashlib.sha256(content).hexdigest(), git_blob_id(content), len(content))


def read_pinned(pin: SourcePin, root: Path = REPO_ROOT) -> bytes:
    """The pinned content, or :class:`SourceTamperedError` when it is not what was pinned."""
    full = root / pin.path
    if not full.is_file():
        raise SourceTamperedError(f"pinned source {pin.path} is missing")
    content = normalised_bytes(full)
    actual = hashlib.sha256(content).hexdigest()
    if actual != pin.sha256:
        raise SourceTamperedError(f"{pin.path}: sha256 {actual[:12]} != pinned {pin.sha256[:12]}; refusing to import")
    return content


def read_pinned_json(pin: SourcePin, root: Path = REPO_ROOT) -> Any:
    return json.loads(read_pinned(pin, root).decode("utf-8"))


def write_canonical(path: Path, obj: Any) -> None:
    """A stored record: pretty JSON (sort_keys) with LF endings so its digest is platform-free."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                    newline="\n")


__all__ = [
    "REPO_ROOT",
    "SourcePin",
    "SourceTamperedError",
    "canonical_json",
    "digest_of",
    "git_blob_id",
    "normalised_bytes",
    "pin_source",
    "read_pinned",
    "read_pinned_json",
    "sha256_text",
    "write_canonical",
]
