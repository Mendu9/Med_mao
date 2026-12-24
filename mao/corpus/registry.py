"""R7: the source registry — how source text is represented once it leaves Git.

``mao/rag/data/pmc/**/*.txt`` was 900 files and 33 MB of PMC full text tracked as
ordinary source. ``corpus_scaling_contract`` requires it out of Git from V2, and
00_RULES is explicit that Git "is not the primary store for production-size
corpora". The obstacle was never the deletion: ``scripts/build_corpus_v1.py``
read its input from that tree, so removing the bytes removed the build's input.

This module is what replaces the bytes. Per source document it records the
minimum that makes a **re-fetch verifiable rather than trusted**:

``doc_id``       the PMCID — the same join key the rest of the corpus uses
``source_url``   where the text is obtained from
``sha256``       the digest of the source text, so a re-fetch can be CHECKED
``license_id``   the redistribution right, as an SPDX-style id
plus ``category``, ``char_count`` and ``bytes`` for the layout and size the
builder expects.

It is a *registry*, not a second provenance system. The ids come from
``mao/data/pmc_manifest.json`` (already the id list) and the licences come from
the pinned corpus artifact's own ``provenance.json`` — the authoritative NCBI
metadata :mod:`mao.corpus.provenance` already defines. Nothing is re-derived and
nothing is invented; what is added is the one field neither of those carried and
which a verifiable re-fetch cannot do without: the digest of the text itself.

The registry is small, reviewable and belongs in Git — 00_RULES admits "source,
configuration, small fixtures, manifests, and reproducibility metadata". The
33 MB of text it describes does not.

**Build-time only.** Nothing on a query path imports this: the builder reads it,
the query path reads the derived sparse corpus through
:mod:`mao.artifacts.derived` (R-18).
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from mao.artifacts.manifest import ArtifactError

logger = logging.getLogger(__name__)

#: The registry's shape. Recorded in the file so a reader can tell what wrote it.
SOURCE_REGISTRY_SCHEMA = "mao.corpus.registry/1.0.0"

#: In Git: ~900 rows of metadata, not 33 MB of text.
SOURCE_REGISTRY_PATH: Path = (
    Path(__file__).resolve().parents[2] / "mao" / "data" / "source_registry.json"
)

#: Where the source text is expected when a build actually needs the bytes.
#: Overridable with ``MAO_PMC_TEXT_ROOT`` so a build can point at a re-fetch, a
#: mounted volume or an extracted archive without editing code — the files are no
#: longer at a path Git guarantees.
DEFAULT_TEXT_ROOT_ENV = "MAO_PMC_TEXT_ROOT"

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_DOC_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")


class SourceRegistryError(ArtifactError):
    """The source registry, or a source document it names, cannot be trusted."""


class SourceTextMissing(SourceRegistryError):
    """The registry names a document whose text is not present locally."""


@dataclass(frozen=True)
class SourceRecord:
    """One source document: what it is, where it comes from, and its digest."""

    doc_id: str
    source_url: str
    sha256: str
    license_id: str
    category: str
    size_bytes: int
    char_count: int

    @property
    def relative_path(self) -> str:
        """Where this document sits under a text root, layout included.

        The category subdirectory is part of the identity: the domain vocabulary
        is derived from it (``mao/domains.py``), so a flat re-fetch would be a
        different corpus.
        """
        return f"{self.category}/{self.doc_id}.txt"


@dataclass(frozen=True)
class SourceRegistry:
    """Every source document the corpus build may draw on."""

    schema: str
    generated_utc: str
    records: Mapping[str, SourceRecord]

    def __len__(self) -> int:
        return len(self.records)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self.records

    def get(self, doc_id: str) -> SourceRecord | None:
        return self.records.get(doc_id)

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted({record.category for record in self.records.values()}))


def _require_str(raw: Mapping[str, Any], key: str, where: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SourceRegistryError(f"{where}: field {key!r} is missing or not a non-empty string")
    return value.strip()


def _require_int(raw: Mapping[str, Any], key: str, where: str) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SourceRegistryError(f"{where}: field {key!r} must be a non-negative integer")
    return value


def parse_source_record(raw: Any, index: int) -> SourceRecord:
    """Validate one registry row, or raise :class:`SourceRegistryError`."""
    if not isinstance(raw, Mapping):
        raise SourceRegistryError(f"source registry row {index} must be an object")
    where = f"source registry row {index}"

    doc_id = _require_str(raw, "doc_id", where)
    if not _DOC_ID_RE.match(doc_id):
        raise SourceRegistryError(
            f"{where}: doc_id {doc_id!r} is not a safe identifier. It becomes a filename, "
            "so a value that can traverse directories is refused."
        )

    digest = _require_str(raw, "sha256", where)
    if not _SHA256_RE.match(digest.lower()):
        raise SourceRegistryError(
            f"{where} ({doc_id}): 'sha256' must be 64 hex characters, got {digest!r}. Without "
            "it a re-fetch could only be trusted, and trusting a re-fetch is the thing this "
            "registry exists to avoid."
        )

    category = _require_str(raw, "category", where)
    if "/" in category or "\\" in category or category in (".", ".."):
        raise SourceRegistryError(
            f"{where} ({doc_id}): category {category!r} must be a single safe directory name"
        )

    return SourceRecord(
        doc_id=doc_id,
        source_url=_require_str(raw, "source_url", where),
        sha256=digest.lower(),
        license_id=_require_str(raw, "license_id", where),
        category=category,
        size_bytes=_require_int(raw, "bytes", where),
        char_count=_require_int(raw, "char_count", where),
    )


def parse_source_registry(data: Any) -> SourceRegistry:
    """Validate a registry mapping, or raise :class:`SourceRegistryError`."""
    if not isinstance(data, Mapping):
        raise SourceRegistryError("source registry must be a JSON object")

    schema = data.get("schema")
    if schema != SOURCE_REGISTRY_SCHEMA:
        raise SourceRegistryError(
            f"source registry 'schema' is {schema!r}, not {SOURCE_REGISTRY_SCHEMA!r}. A "
            "registry written to a different shape must not be read as if it were this one."
        )

    rows = data.get("documents")
    if not isinstance(rows, (list, tuple)) or not rows:
        raise SourceRegistryError(
            "source registry needs a non-empty 'documents' list. An empty registry would "
            "make the corpus build produce an empty corpus and call it a result."
        )

    records: dict[str, SourceRecord] = {}
    for index, raw in enumerate(rows):
        record = parse_source_record(raw, index)
        if record.doc_id in records:
            raise SourceRegistryError(
                f"source registry: duplicate doc_id {record.doc_id!r}. Two rows for one "
                "document cannot both be the source of truth for its digest."
            )
        records[record.doc_id] = record

    return SourceRegistry(
        schema=SOURCE_REGISTRY_SCHEMA,
        generated_utc=str(data.get("generated_utc", "")),
        records=records,
    )


def load_source_registry(path: str | Path | None = None) -> SourceRegistry:
    """Read and validate the source registry from disk."""
    location = Path(SOURCE_REGISTRY_PATH if path is None else path)
    try:
        data = json.loads(location.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SourceRegistryError(f"source registry not found: {location}") from exc
    except json.JSONDecodeError as exc:
        raise SourceRegistryError(f"source registry {location} is not valid JSON: {exc}") from exc
    registry = parse_source_registry(data)
    logger.info(
        "source registry: %d documents across %s", len(registry), list(registry.categories)
    )
    return registry


def text_root(explicit: str | Path | None = None) -> Path | None:
    """Where source text is expected, or ``None`` when no root is configured.

    Order: an explicit argument, then ``MAO_PMC_TEXT_ROOT``. There is no built-in
    default any more — the files are not in Git, so guessing a path would make an
    absent corpus look like an empty one.
    """
    import os

    if explicit is not None:
        return Path(explicit)
    configured = os.getenv(DEFAULT_TEXT_ROOT_ENV)
    return Path(configured) if configured else None


def read_verified_source_text(record: SourceRecord, root: str | Path) -> str:
    """Read one source document and refuse it unless its digest matches.

    This is the half that makes the registry worth having. Removing the bytes
    from Git removes Git's guarantee that they are the reviewed bytes; the digest
    puts an equivalent guarantee back, and it survives the text being re-fetched
    from NCBI, restored from an archive or mounted from a volume.

    The digest is taken over the bytes returned, not over the path, so there is
    no window in which the file can be swapped between the check and the use —
    the same rule :func:`mao.artifacts.derived.read_verified_bytes` follows.
    """
    import hashlib

    location = Path(root) / record.relative_path
    try:
        raw = location.read_bytes()
    except FileNotFoundError as exc:
        raise SourceTextMissing(
            f"{record.doc_id}: no source text at {location}. The registry says it is "
            f"obtainable from {record.source_url}. Fetch it, or point "
            f"{DEFAULT_TEXT_ROOT_ENV} at a root that has it."
        ) from exc

    actual = hashlib.sha256(raw).hexdigest()
    if actual != record.sha256:
        raise SourceRegistryError(
            f"{record.doc_id}: the text at {location} has sha256 {actual}, but the registry "
            f"records {record.sha256}. This is not the source document the corpus was built "
            "from. Refusing it: a corpus silently built from different text would make every "
            "measurement taken against it unattributable. Remedy: re-fetch from "
            f"{record.source_url}, or regenerate the registry if the change is intended."
        )
    return raw.decode("utf-8", errors="replace")


def resolve_source_texts(
    registry: SourceRegistry, root: str | Path
) -> dict[str, str]:
    """Read and verify every source document the registry names, or refuse.

    A digest mismatch raises. A *missing* document does not: the registry lists
    900 candidates of which 584 were admitted, and a build working from a partial
    re-fetch should report what it has rather than abort. The count is logged so
    a shortfall is visible rather than silent.
    """
    texts: dict[str, str] = {}
    missing: list[str] = []
    for doc_id, record in registry.records.items():
        try:
            texts[doc_id] = read_verified_source_text(record, root)
        except SourceTextMissing:
            missing.append(doc_id)

    logger.info(
        "resolved %d/%d source documents from %s (%d absent)",
        len(texts), len(registry), root, len(missing),
    )
    if missing:
        logger.warning(
            "%d source document(s) named by the registry are absent from %s, e.g. %s. The "
            "corpus built from this root will be SMALLER than the one the registry describes.",
            len(missing), root, missing[:5],
        )
    return texts


__all__ = [
    "DEFAULT_TEXT_ROOT_ENV",
    "SOURCE_REGISTRY_PATH",
    "SOURCE_REGISTRY_SCHEMA",
    "SourceRecord",
    "SourceRegistry",
    "SourceRegistryError",
    "SourceTextMissing",
    "load_source_registry",
    "parse_source_record",
    "parse_source_registry",
    "read_verified_source_text",
    "resolve_source_texts",
    "text_root",
]
