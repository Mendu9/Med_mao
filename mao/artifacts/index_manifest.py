"""C6: the pinned description of an index derived from the pinned corpus.

:mod:`mao.artifacts.manifest` pins a *source* artifact — somebody else's bytes,
at an immutable revision, fetched and checked. This module pins what we build
**from** it: the chunk set, the sparse corpus, the vector index and the entity
graph. The audit's C6 finding is that only the first of those five existed, so
"a corpus and an index derived from it are separate artifacts" (00_RULES) named
one artifact and four things nobody could describe.

Every index manifest pins the same five things, because those are the five that
change the output:

* the **source corpus revision** it was built from, plus the SHA-256 of the file
  the documents actually came from — so an index can be traced to bytes, not to
  a repository name;
* the **chunker id**, in Task 1's ``name@version/key=value`` encoding;
* the **model** id, revision, dimension and normalization, where a model is
  involved at all. Required for a dense index; *refused* for the others, because
  a sparse index that names an embedding model is describing something it did
  not do;
* the **build parameters** that change the output, per kind;
* the **output checksum**.

Reproducibility is declared, never assumed
------------------------------------------
The audit's other half of C6 is that no index is really an artifact yet: BM25 is
rebuilt in process and Qdrant is mutable server state. A manifest that recorded a
checksum for a live collection as though it were a guarantee would be a lie in a
file whose whole job is to be believed. So ``output.integrity`` is an explicit,
validated field with two values:

``content_digest``
    The bytes are fixed and the checksum is a gate. A mismatch is REFUSED.

``point_in_time_observation``
    The artifact is mutable — a server collection, or a file several ingesters
    accrete into. The checksum records what was observed when the manifest was
    written and proves nothing later. A manifest declaring this MUST also state
    ``not_reproducible_because``, so the reason survives in the file rather than
    in somebody's memory. What is still REFUSED for these is the *identity* the
    manifest declares: dimension, distance, edge types, schema. Those do not
    drift with accretion, so a disagreement is a real mismatch.

A collection can never claim ``content_digest``; that combination does not parse.

This module is query-path safe by construction, exactly as
:mod:`mao.artifacts.derived` is: it reads local files and hashes them, there is
no fetcher to inject, and nothing it imports can reach a network (R-18).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from mao.artifacts.manifest import ArtifactError, sha256_file

logger = logging.getLogger(__name__)

#: Shape of the manifests under ``manifests/`` that this module parses.
INDEX_MANIFEST_SCHEMA = "mao.artifacts.index_manifest/1.0.0"

#: The derived artifacts C6 requires, beside ``manifests/corpus.manifest.json``.
INDEX_KINDS: frozenset[str] = frozenset({"chunk", "sparse", "vector", "graph"})

#: Kinds where an embedding model is part of the derivation. A model pin is
#: required for these and refused for the rest — see the module docstring.
MODEL_BEARING_KINDS: frozenset[str] = frozenset({"vector"})

#: Build parameters that change the output, per kind. The audit names these.
REQUIRED_BUILD_PARAMETERS: Mapping[str, tuple[str, ...]] = {
    "chunk": ("granularity", "span_source"),
    "sparse": ("k1", "b", "tokenizer_id"),
    "vector": ("distance", "collection_schema"),
    "graph": ("edge_types", "max_hops"),
}

#: Where the output lives. ``derivation`` is a value computed from another
#: artifact rather than a file of its own — the chunk set is the case that needs
#: it, since chunk ids are minted into the sparse corpus rather than written out
#: beside it, and inventing a second file to describe them would be a worse
#: answer than describing the thing that exists.
OUTPUT_KINDS: frozenset[str] = frozenset({"file", "collection", "derivation"})

CONTENT_DIGEST = "content_digest"
POINT_IN_TIME = "point_in_time_observation"
INTEGRITY_KINDS: frozenset[str] = frozenset({CONTENT_DIGEST, POINT_IN_TIME})

#: A live collection's contents are whatever the server currently holds. No
#: checksum over it can be a guarantee, so this combination does not parse.
_INTEGRITY_FORBIDDEN_FOR_OUTPUT: Mapping[str, frozenset[str]] = {
    "collection": frozenset({CONTENT_DIGEST}),
}

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_REVISION_RE = re.compile(r"\A[0-9a-f]{40}\Z")

#: The encoded ``ChunkerId`` form from :mod:`mao.rag.contracts`:
#: ``name@version`` with an optional ``/key=value,key=value`` tail.
#: Duplicated as a pattern rather than imported so that ``mao.artifacts`` does
#: not depend on ``mao.rag``; ``tests/artifacts/test_index_manifest.py`` asserts
#: the two agree, so the duplication cannot drift silently.
_CHUNKER_ID_RE = re.compile(
    r"\A[a-z0-9][a-z0-9_.-]*@[0-9]+\.[0-9]+\.[0-9]+"
    r"(?:/[a-z][a-z0-9_]*=[A-Za-z0-9._+-]+(?:,[a-z][a-z0-9_]*=[A-Za-z0-9._+-]+)*)?\Z"
)


#: Where the shipped manifests live. Small, reviewable, in Git — the artifacts
#: they describe are not.
MANIFEST_DIR: Path = Path(__file__).resolve().parents[2] / "manifests"

#: Filename under :data:`MANIFEST_DIR` per index kind. ``vector`` is
#: ``index.manifest.json`` because that is the name the audit's C6 finding uses.
MANIFEST_FILENAMES: Mapping[str, str] = {
    "chunk": "chunk.manifest.json",
    "sparse": "sparse.manifest.json",
    "vector": "index.manifest.json",
    "graph": "graph.manifest.json",
}


class IndexManifestError(ArtifactError):
    """An index manifest does not describe something that can be verified."""


class IndexArtifactMissing(IndexManifestError):
    """Nothing has been built here yet. The caller decides how to degrade."""


class IndexIntegrityError(IndexManifestError):
    """What is on disk or on the server is not what the manifest declares."""


@dataclass(frozen=True)
class SourceCorpusPin:
    """The corpus revision an index was built from, down to the file's bytes."""

    artifact_id: str
    repo: str
    revision: str
    file: str
    sha256: str


@dataclass(frozen=True)
class ModelPin:
    """The embedding model, precisely enough that two vector spaces cannot mix."""

    model_id: str
    revision: str
    dimension: int
    normalization: str


@dataclass(frozen=True)
class OutputPin:
    """What was produced, and how much its checksum is worth."""

    kind: str
    name: str
    integrity: str
    sha256: str
    observed_utc: str
    size_bytes: int | None = None
    item_count: int | None = None
    not_reproducible_because: str | None = None

    @property
    def checksum_is_a_guarantee(self) -> bool:
        """False for a mutable artifact. Read this rather than assuming."""
        return self.integrity == CONTENT_DIGEST


@dataclass(frozen=True)
class IndexManifest:
    """One derived artifact, pinned: source, chunker, model, parameters, output."""

    manifest_id: str
    index_kind: str
    schema: str
    source: SourceCorpusPin
    chunker_id: str
    output: OutputPin
    build_parameters: Mapping[str, Any] = field(default_factory=dict)
    model: ModelPin | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# parsing — deliberately unforgiving, like mao/artifacts/manifest.py
# ---------------------------------------------------------------------------


def _require_str(data: Mapping[str, Any], key: str, where: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise IndexManifestError(f"{where}: field {key!r} is missing or not a non-empty string")
    return value.strip()


def _require_mapping(data: Mapping[str, Any], key: str, where: str) -> Mapping[str, Any]:
    value = data.get(key)
    if not isinstance(value, Mapping):
        raise IndexManifestError(f"{where}: field {key!r} must be an object")
    return value


def _parse_source(raw: Mapping[str, Any], where: str) -> SourceCorpusPin:
    revision = _require_str(raw, "revision", f"{where}.source")
    if not _REVISION_RE.match(revision.lower()):
        raise IndexManifestError(
            f"{where}.source: 'revision' must be a full 40-character commit sha, got "
            f"{revision!r}. A branch or tag is mutable and cannot pin what an index was "
            "built from."
        )
    digest = _require_str(raw, "sha256", f"{where}.source")
    if not _SHA256_RE.match(digest.lower()):
        raise IndexManifestError(
            f"{where}.source: 'sha256' must be 64 hex characters, got {digest!r}. Naming a "
            "repository without pinning the file leaves the index traceable to a name "
            "rather than to bytes."
        )
    return SourceCorpusPin(
        artifact_id=_require_str(raw, "artifact_id", f"{where}.source"),
        repo=_require_str(raw, "repo", f"{where}.source"),
        revision=revision.lower(),
        file=_require_str(raw, "file", f"{where}.source"),
        sha256=digest.lower(),
    )


def _parse_model(raw: Mapping[str, Any], where: str) -> ModelPin:
    dimension = raw.get("dimension")
    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
        raise IndexManifestError(
            f"{where}.model: 'dimension' must be a positive integer, got {dimension!r}"
        )
    return ModelPin(
        model_id=_require_str(raw, "model_id", f"{where}.model"),
        revision=_require_str(raw, "revision", f"{where}.model"),
        dimension=dimension,
        normalization=_require_str(raw, "normalization", f"{where}.model"),
    )


def _parse_output(raw: Mapping[str, Any], where: str) -> OutputPin:
    kind = _require_str(raw, "kind", f"{where}.output")
    if kind not in OUTPUT_KINDS:
        raise IndexManifestError(
            f"{where}.output: 'kind' must be one of {sorted(OUTPUT_KINDS)}, got {kind!r}"
        )

    integrity = _require_str(raw, "integrity", f"{where}.output")
    if integrity not in INTEGRITY_KINDS:
        raise IndexManifestError(
            f"{where}.output: 'integrity' must be one of {sorted(INTEGRITY_KINDS)}, got "
            f"{integrity!r}"
        )
    forbidden = _INTEGRITY_FORBIDDEN_FOR_OUTPUT.get(kind, frozenset())
    if integrity in forbidden:
        raise IndexManifestError(
            f"{where}.output: a {kind!r} output cannot declare integrity {integrity!r}. Its "
            "contents are whatever the server currently holds, so no checksum over it is a "
            f"guarantee. Declare {POINT_IN_TIME!r} and say why in "
            "'not_reproducible_because'."
        )

    digest = _require_str(raw, "sha256", f"{where}.output")
    if not _SHA256_RE.match(digest.lower()):
        raise IndexManifestError(
            f"{where}.output: 'sha256' must be 64 hex characters, got {digest!r}"
        )

    reason = raw.get("not_reproducible_because")
    if integrity == POINT_IN_TIME:
        if not isinstance(reason, str) or not reason.strip():
            raise IndexManifestError(
                f"{where}.output: integrity {POINT_IN_TIME!r} requires a non-empty "
                "'not_reproducible_because'. A checksum that is only an observation must "
                "say why, or the next reader will treat it as a guarantee."
            )
        reason = reason.strip()
    elif reason is not None:
        raise IndexManifestError(
            f"{where}.output: 'not_reproducible_because' is set on a {CONTENT_DIGEST!r} "
            "output. Either the artifact is reproducible or it is not; declaring both is "
            "how a manifest stops meaning anything."
        )

    size_bytes = raw.get("bytes")
    if size_bytes is not None and (
        not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes < 0
    ):
        raise IndexManifestError(f"{where}.output: 'bytes' must be a non-negative integer")

    item_count = raw.get("items")
    if item_count is not None and (
        not isinstance(item_count, int) or isinstance(item_count, bool) or item_count < 0
    ):
        raise IndexManifestError(f"{where}.output: 'items' must be a non-negative integer")

    return OutputPin(
        kind=kind,
        name=_require_str(raw, "name", f"{where}.output"),
        integrity=integrity,
        sha256=digest.lower(),
        observed_utc=_require_str(raw, "observed_utc", f"{where}.output"),
        size_bytes=size_bytes,
        item_count=item_count,
        not_reproducible_because=reason,
    )


def parse_index_manifest(data: Mapping[str, Any]) -> IndexManifest:
    """Validate an index-manifest mapping, or raise :class:`IndexManifestError`."""
    if not isinstance(data, Mapping):
        raise IndexManifestError("index manifest must be a JSON object")

    manifest_id = _require_str(data, "manifest_id", "<index manifest>")
    where = manifest_id

    schema = _require_str(data, "schema", where)
    if schema != INDEX_MANIFEST_SCHEMA:
        raise IndexManifestError(
            f"{where}: 'schema' is {schema!r}, not {INDEX_MANIFEST_SCHEMA!r}. A manifest "
            "written to a different shape must not be read as if it were this one."
        )

    index_kind = _require_str(data, "index_kind", where)
    if index_kind not in INDEX_KINDS:
        raise IndexManifestError(
            f"{where}: 'index_kind' must be one of {sorted(INDEX_KINDS)}, got {index_kind!r}"
        )

    chunker_id = _require_str(data, "chunker_id", where)
    if not _CHUNKER_ID_RE.match(chunker_id):
        raise IndexManifestError(
            f"{where}: 'chunker_id' {chunker_id!r} is not a ChunkerId encoding "
            "(name@major.minor.patch, optionally /key=value,key=value). An index whose "
            "chunking cannot be named cannot be compared with another index."
        )

    source = _parse_source(_require_mapping(data, "source", where), where)
    output = _parse_output(_require_mapping(data, "output", where), where)

    raw_model = data.get("model")
    model: ModelPin | None = None
    if index_kind in MODEL_BEARING_KINDS:
        if not isinstance(raw_model, Mapping):
            raise IndexManifestError(
                f"{where}: a {index_kind!r} index is produced by an embedding model, so "
                "'model' (model_id, revision, dimension, normalization) is required"
            )
        model = _parse_model(raw_model, where)
    elif raw_model is not None:
        raise IndexManifestError(
            f"{where}: a {index_kind!r} index involves no embedding model, so 'model' must "
            "be absent. A manifest that names a model it did not use describes a different "
            "artifact."
        )

    build_parameters = _require_mapping(data, "build_parameters", where)
    missing = [
        key for key in REQUIRED_BUILD_PARAMETERS[index_kind] if key not in build_parameters
    ]
    if missing:
        raise IndexManifestError(
            f"{where}: 'build_parameters' for a {index_kind!r} index must declare "
            f"{list(REQUIRED_BUILD_PARAMETERS[index_kind])}; missing {missing}. A parameter "
            "that changes the output and is not recorded makes the index unreproducible."
        )

    known = {
        "manifest_id", "schema", "index_kind", "chunker_id",
        "source", "output", "model", "build_parameters",
    }
    extra = {key: value for key, value in data.items() if key not in known}
    return IndexManifest(
        manifest_id=manifest_id,
        index_kind=index_kind,
        schema=schema,
        source=source,
        chunker_id=chunker_id,
        output=output,
        build_parameters=dict(build_parameters),
        model=model,
        extra=extra,
    )


def load_index_manifest(path: str | Path) -> IndexManifest:
    """Read and validate an index manifest from disk."""
    location = Path(path)
    try:
        data = json.loads(location.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise IndexManifestError(f"index manifest not found: {location}") from exc
    except json.JSONDecodeError as exc:
        raise IndexManifestError(f"index manifest {location} is not valid JSON: {exc}") from exc
    return parse_index_manifest(data)


@lru_cache(maxsize=None)
def shipped_index_manifest(index_kind: str) -> IndexManifest:
    """The manifest for ``index_kind`` as shipped under ``manifests/``.

    Cached: consumers call this on every load and the file does not change under
    a running process. Tests that need a different manifest pass one explicitly
    rather than editing the shipped file.
    """
    try:
        filename = MANIFEST_FILENAMES[index_kind]
    except KeyError as exc:
        raise IndexManifestError(
            f"no shipped manifest for index kind {index_kind!r}; known kinds are "
            f"{sorted(MANIFEST_FILENAMES)}"
        ) from exc
    return load_index_manifest(MANIFEST_DIR / filename)


def manifest_checksums() -> Mapping[str, str]:
    """``index_kind -> output sha256`` for every shipped C6 manifest.

    Audit §5.4 requires a benchmark run record to carry *the* index manifest
    checksum. There are four manifests, not one, and a run record naming a
    single checksum would silently pick a favourite — so this returns all four
    and :func:`combined_manifest_checksum` folds them into the one value the
    record's scalar field holds.

    Read from the shipped manifests rather than typed into the run record, so a
    rebuilt index moves the recorded checksum without anyone remembering to
    update it. That is the difference between a checksum and a caption.
    """
    return MappingProxyType(
        {kind: shipped_index_manifest(kind).output.sha256 for kind in sorted(MANIFEST_FILENAMES)}
    )


def combined_manifest_checksum() -> str:
    """One checksum over all four shipped manifests' outputs.

    ``sha256`` of ``kind=sha256`` lines in sorted kind order: stable, and it
    moves if any one of the four moves, which is the property a run record's
    single ``index_manifest_checksum`` field needs to be worth recording.
    """
    lines = "\n".join(f"{kind}={digest}" for kind, digest in sorted(manifest_checksums().items()))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# verification — the half that makes a manifest a contract rather than a file
# ---------------------------------------------------------------------------


def digest_of_items(items: Iterable[object]) -> str:
    """The canonical digest of a derived item set (e.g. the chunk ids).

    Sorted and newline-joined, so it is independent of the order the build
    happened to emit them in. This is what a ``derivation`` output pins.
    """
    if isinstance(items, (str, bytes)):
        raise IndexManifestError("digest_of_items expects an iterable of item ids, not a string")
    joined = "\n".join(sorted(str(item) for item in items))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _mismatch(manifest: IndexManifest, what: str, expected: object, actual: object) -> str:
    return (
        f"{manifest.manifest_id}: {what} does not match the manifest — expected {expected!r}, "
        f"got {actual!r}. The manifest pins an index built from "
        f"{manifest.source.repo}@{manifest.source.revision} with chunker "
        f"{manifest.chunker_id}. Refusing to use an artifact that is not the one described; "
        "rebuild it from the pinned source, or correct the manifest if the change is intended."
    )


def verify_file_output(manifest: IndexManifest, path: str | Path) -> int:
    """Re-hash a ``file`` output and refuse it unless it matches. Returns its size.

    Raises :class:`IndexArtifactMissing` when nothing has been built, so a fresh
    clone degrades rather than crashing — the same contract
    :func:`mao.artifacts.derived.verify_derived_artifact` offers.
    """
    if manifest.output.kind != "file":
        raise IndexManifestError(
            f"{manifest.manifest_id}: output kind is {manifest.output.kind!r}, not 'file'"
        )
    location = Path(path)
    if not location.is_file():
        raise IndexArtifactMissing(
            f"{manifest.manifest_id}: {location} has not been built. Run the build step that "
            f"produces {manifest.output.name!r}, or degrade without it."
        )

    actual_sha, actual_bytes = sha256_file(location)
    if actual_sha == manifest.output.sha256:
        return actual_bytes

    if not manifest.output.checksum_is_a_guarantee:
        # Declared mutable. The drift is expected and must be visible, but it is
        # not a refusal — refusing here would break an artifact several ingesters
        # accrete into by design. What IS refused for these is the identity the
        # manifest declares; see verify_declared_identity.
        logger.warning(
            "%s: %s has drifted from its recorded observation (manifest %s, on disk %s, "
            "%d bytes). That checksum is a point-in-time observation, not a guarantee: %s",
            manifest.manifest_id,
            location.name,
            manifest.output.sha256,
            actual_sha,
            actual_bytes,
            manifest.output.not_reproducible_because,
        )
        return actual_bytes

    raise IndexIntegrityError(_mismatch(manifest, f"the sha256 of {location.name}", manifest.output.sha256, actual_sha))


def verify_derivation_output(manifest: IndexManifest, items: Iterable[object]) -> None:
    """Re-derive a ``derivation`` output's digest and refuse a mismatch."""
    if manifest.output.kind != "derivation":
        raise IndexManifestError(
            f"{manifest.manifest_id}: output kind is {manifest.output.kind!r}, not 'derivation'"
        )
    actual = digest_of_items(items)
    if actual != manifest.output.sha256:
        raise IndexIntegrityError(
            _mismatch(manifest, f"the digest of {manifest.output.name}", manifest.output.sha256, actual)
        )


def verify_declared_identity(manifest: IndexManifest, observed: Mapping[str, Any]) -> None:
    """Refuse an artifact whose declared identity disagrees with the manifest.

    This is the check that still bites when the checksum cannot. ``observed``
    carries whatever the caller can actually see — a collection's dimension and
    distance, a graph's edge types and schema — and every key present in BOTH the
    observation and the manifest's ``build_parameters``, plus the model fields
    where a model is pinned, must agree.

    Keys the caller cannot observe are skipped rather than assumed equal, so a
    partial observation narrows what is checked instead of silently passing
    everything.
    """
    checks: dict[str, Any] = dict(manifest.build_parameters)
    if manifest.model is not None:
        checks["dimension"] = manifest.model.dimension
        checks["model_id"] = manifest.model.model_id
        checks["normalization"] = manifest.model.normalization
    checks["chunker_id"] = manifest.chunker_id
    checks["corpus_revision"] = manifest.source.revision

    compared = 0
    for key, expected in checks.items():
        if key not in observed:
            continue
        compared += 1
        actual = observed[key]
        if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
            if sorted(map(str, expected)) != sorted(map(str, actual)):
                raise IndexIntegrityError(_mismatch(manifest, key, sorted(map(str, expected)), sorted(map(str, actual))))
            continue
        if expected != actual:
            raise IndexIntegrityError(_mismatch(manifest, key, expected, actual))

    if compared == 0:
        raise IndexManifestError(
            f"{manifest.manifest_id}: verify_declared_identity was given an observation "
            f"({sorted(observed)}) sharing no field with the manifest ({sorted(checks)}). A "
            "check that compares nothing is not a check."
        )
    logger.debug("%s: %d declared field(s) verified", manifest.manifest_id, compared)


__all__ = [
    "CONTENT_DIGEST",
    "INDEX_KINDS",
    "INDEX_MANIFEST_SCHEMA",
    "INTEGRITY_KINDS",
    "MODEL_BEARING_KINDS",
    "OUTPUT_KINDS",
    "POINT_IN_TIME",
    "REQUIRED_BUILD_PARAMETERS",
    "MANIFEST_DIR",
    "MANIFEST_FILENAMES",
    "IndexArtifactMissing",
    "IndexIntegrityError",
    "IndexManifest",
    "IndexManifestError",
    "ModelPin",
    "OutputPin",
    "SourceCorpusPin",
    "combined_manifest_checksum",
    "digest_of_items",
    "load_index_manifest",
    "manifest_checksums",
    "parse_index_manifest",
    "shipped_index_manifest",
    "verify_declared_identity",
    "verify_derivation_output",
    "verify_file_output",
]
