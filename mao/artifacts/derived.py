"""Local derived artifacts: built by an explicit step, verified before every use.

A *derived* artifact is what a build step leaves behind after it has materialized
a pinned *source* artifact — an index, a sparse corpus, a graph build. It is not
downloaded, it is not in Git, and it is not reviewable the way a manifest is. The
only thing that makes it safe to read is the same thing that makes the pinned
source safe to read: a SHA-256 recorded when it was built, re-checked every time
it is loaded.

This module exists as a separate file because of R-18, and the separation is
structural rather than documentary:

* :mod:`mao.artifacts.resolve` can reach the network. It therefore belongs to an
  explicit build/integration entry point and must not be called from a query.
* This module cannot. It opens local files and hashes them; there is no fetcher
  to inject and nothing here that could acquire one. Runtime code verifies
  *here*; only build code resolves *there*.

The descriptor is deliberately minimal — one file, its digest and byte size, and
the pinned source revision it was derived from. Task 7 (C6) formalises the three
index manifests (``index``/``sparse``/``graph``); :data:`DESCRIPTOR_SCHEMA` is
recorded in every sidecar so that reader can tell what wrote an older one instead
of guessing.

One deliberate difference from :mod:`mao.artifacts.resolve`: a failing source
artifact is deleted, because it can be re-fetched for free. A failing *derived*
artifact is kept. Rebuilding it is expensive and the bytes are the only evidence
of what went wrong, so it is refused and left in place for inspection.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from mao.artifacts.manifest import ArtifactError, ArtifactManifest, sha256_file

logger = logging.getLogger(__name__)

#: Version of the sidecar shape written by :func:`write_descriptor`. Task 7
#: replaces this with the formal C6 index manifests.
DESCRIPTOR_SCHEMA = "mao.artifacts.derived/0.1.0"

#: Appended to the artifact's own filename, so the pair is obvious on disk and a
#: descriptor can never be mistaken for the artifact it describes.
DESCRIPTOR_SUFFIX = ".sha256.json"


class DerivedArtifactError(ArtifactError):
    """A local derived artifact cannot be used. Never read it anyway."""


class DerivedArtifactMissing(DerivedArtifactError):
    """Nothing has been built here yet. The caller decides how to degrade."""


class DerivedArtifactIntegrityError(DerivedArtifactError):
    """The bytes on disk are not the bytes the build recorded."""


@dataclass(frozen=True)
class DerivedArtifact:
    """A verified local artifact, and the pinned source it was derived from."""

    path: Path
    sha256: str
    size_bytes: int
    source_artifact_id: str
    source_repo: str
    source_revision: str
    built_utc: str
    schema: str = DESCRIPTOR_SCHEMA


def descriptor_path(path: str | Path) -> Path:
    """The sidecar path for one derived artifact."""
    location = Path(path)
    return location.with_name(location.name + DESCRIPTOR_SUFFIX)


def has_descriptor(path: str | Path) -> bool:
    """True when a build step has claimed this path. Says nothing about integrity."""
    return descriptor_path(path).is_file()


def write_descriptor(
    path: str | Path,
    *,
    source: ArtifactManifest,
    built_utc: str | None = None,
) -> DerivedArtifact:
    """Hash the artifact at ``path`` and record it against its pinned source.

    Call this *after* the artifact bytes are final. The digest is taken from disk
    rather than from whatever the caller thinks it wrote, so the descriptor
    describes the file that actually exists.
    """
    location = Path(path)
    if not location.is_file():
        raise DerivedArtifactMissing(
            f"cannot describe {location}: no such file. Build the artifact before "
            "writing its descriptor."
        )

    digest, size_bytes = sha256_file(location)
    artifact = DerivedArtifact(
        path=location,
        sha256=digest,
        size_bytes=size_bytes,
        source_artifact_id=source.artifact_id,
        source_repo=source.repo,
        source_revision=source.revision,
        built_utc=built_utc or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    payload: dict[str, Any] = {
        "schema": artifact.schema,
        "artifact": location.name,
        "sha256": artifact.sha256,
        "bytes": artifact.size_bytes,
        "built_utc": artifact.built_utc,
        "source": {
            "artifact_id": artifact.source_artifact_id,
            "repo": artifact.source_repo,
            "revision": artifact.source_revision,
        },
    }
    sidecar = descriptor_path(location)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    logger.info(
        "derived artifact %s recorded: sha256 %s (%d bytes) from %s@%s",
        location.name,
        artifact.sha256,
        artifact.size_bytes,
        artifact.source_repo,
        artifact.source_revision,
    )
    return artifact


def _require(payload: Mapping[str, Any], key: str, sidecar: Path) -> Any:
    if key not in payload:
        raise DerivedArtifactError(f"{sidecar}: descriptor field {key!r} is missing")
    return payload[key]


def _read_descriptor(location: Path) -> DerivedArtifact:
    sidecar = descriptor_path(location)
    try:
        raw = json.loads(sidecar.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DerivedArtifactMissing(
            f"no descriptor for {location}: nothing has been built here. "
            f"Expected {sidecar}."
        ) from exc
    except json.JSONDecodeError as exc:
        raise DerivedArtifactError(f"{sidecar} is not valid JSON: {exc}") from exc

    if not isinstance(raw, Mapping):
        raise DerivedArtifactError(f"{sidecar}: descriptor must be a JSON object")

    source = _require(raw, "source", sidecar)
    if not isinstance(source, Mapping):
        raise DerivedArtifactError(f"{sidecar}: descriptor field 'source' must be an object")

    digest = _require(raw, "sha256", sidecar)
    size_bytes = _require(raw, "bytes", sidecar)
    if not isinstance(digest, str) or not isinstance(size_bytes, int) or isinstance(size_bytes, bool):
        raise DerivedArtifactError(
            f"{sidecar}: 'sha256' must be a string and 'bytes' an integer, got "
            f"{digest!r} and {size_bytes!r}"
        )

    return DerivedArtifact(
        path=location,
        sha256=digest,
        size_bytes=size_bytes,
        source_artifact_id=str(_require(source, "artifact_id", sidecar)),
        source_repo=str(_require(source, "repo", sidecar)),
        source_revision=str(_require(source, "revision", sidecar)),
        built_utc=str(raw.get("built_utc", "")),
        schema=str(raw.get("schema", "")),
    )


def _integrity_failure(
    location: Path, recorded: DerivedArtifact, actual_sha: str, actual_bytes: int
) -> DerivedArtifactIntegrityError:
    return DerivedArtifactIntegrityError(
        f"{location}: derived artifact does not match its descriptor — expected sha256 "
        f"{recorded.sha256} ({recorded.size_bytes} bytes), got {actual_sha} "
        f"({actual_bytes} bytes). It was built from {recorded.source_repo}@"
        f"{recorded.source_revision} at {recorded.built_utc}. The file has been left in "
        "place for inspection. Remedy: rebuild it from the pinned source, or delete both "
        "it and its descriptor to degrade to the unbuilt state."
    )


def verify_derived_artifact(path: str | Path) -> DerivedArtifact:
    """Re-hash the artifact at ``path`` and refuse it unless it still matches.

    Raises :class:`DerivedArtifactMissing` when there is nothing built here,
    :class:`DerivedArtifactIntegrityError` when the bytes have drifted, and
    :class:`DerivedArtifactError` when the descriptor itself is unreadable.
    Returns only for an artifact that is exactly what the build recorded.

    Verifies the file *by path*, so a caller that then re-reads it has a window in
    which the bytes can change between the check and the use. When the caller is
    going to read the contents anyway, prefer :func:`read_verified_bytes`, which
    closes that window by construction.
    """
    location = Path(path)
    recorded = _read_descriptor(location)

    try:
        actual_sha, actual_bytes = sha256_file(location)
    except FileNotFoundError as exc:
        raise DerivedArtifactMissing(
            f"{location} has a descriptor but the artifact itself is gone. "
            "Rebuild it, or delete the descriptor so the caller degrades cleanly."
        ) from exc

    if actual_sha == recorded.sha256 and actual_bytes == recorded.size_bytes:
        return recorded

    raise _integrity_failure(location, recorded, actual_sha, actual_bytes)


def read_verified_bytes(path: str | Path) -> tuple[bytes, DerivedArtifact]:
    """Read the artifact once and verify **the bytes returned**, not the path.

    Closes the verify-then-reread window (F4): :func:`verify_derived_artifact`
    hashes the file and the caller then opens it again, so the bytes that were
    checked are not provably the bytes that get used. Here the digest is taken
    over the exact buffer handed back, so there is no interval in which the file
    can be swapped between the check and the use.

    The whole artifact is held in memory, which is what the caller does anyway —
    BM25 materializes the entire corpus to build an index over it.
    """
    location = Path(path)
    recorded = _read_descriptor(location)

    try:
        data = location.read_bytes()
    except FileNotFoundError as exc:
        raise DerivedArtifactMissing(
            f"{location} has a descriptor but the artifact itself is gone. "
            "Rebuild it, or delete the descriptor so the caller degrades cleanly."
        ) from exc

    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha == recorded.sha256 and len(data) == recorded.size_bytes:
        return data, recorded

    raise _integrity_failure(location, recorded, actual_sha, len(data))
