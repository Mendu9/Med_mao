"""Dataset / manifest versioning: every dataset the Lab scores against is a versioned, pinned record.

A dataset version is immutable: ``<dataset_id>@<version>`` names exactly one content digest.
Registering the same id and version with a different digest is refused - a changed dataset is a
new version, never an edit. Datasets that already live elsewhere in the repository (the Phase-1
adversarial corpora under ``tests/``, the W7-S1 evaluation set) are registered *by reference*:
the record pins their files; the files are neither moved nor copied.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from mao.evallab.canonical import SourcePin, digest_of
from mao.evallab.identity import DatasetIdentity, format_identity, parse_dataset

DATASET_SCHEMA = "mao.evallab.dataset/1.0.0"
DATASET_KINDS = frozenset({"evaluation", "benchmark", "adversarial", "gold", "judgments"})


class DatasetError(ValueError):
    """A dataset record is incomplete or conflicts with a registered version."""


@dataclass(frozen=True)
class DatasetRecord:
    dataset_id: str
    version: str
    sha256: str  # content digest (declared by the dataset's own canonical rule, see ``digest_rule``)
    kind: str
    digest_rule: str
    provenance: str
    licence: str
    sources: tuple[SourcePin, ...]
    splits: Mapping[str, int] = field(default_factory=dict)
    categories: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    limitations: tuple[str, ...] = ()
    arenas: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in DATASET_KINDS:
            raise DatasetError(f"dataset kind {self.kind!r} is not one of {sorted(DATASET_KINDS)}")
        for name in ("provenance", "licence", "digest_rule"):
            if not str(getattr(self, name)).strip():
                raise DatasetError(f"dataset {self.dataset_id}: {name} is required")
        if not self.sources:
            raise DatasetError(f"dataset {self.dataset_id}: at least one pinned source is required")
        self.identity()  # validates id, version and digest through IDENT-1

    def identity(self, split: str | None = None) -> str:
        return format_identity(DatasetIdentity(self.dataset_id, self.version, self.sha256, split))

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": DATASET_SCHEMA, "identity": self.identity(), "dataset_id": self.dataset_id,
            "version": self.version, "sha256": self.sha256, "kind": self.kind, "digest_rule": self.digest_rule,
            "provenance": self.provenance, "licence": self.licence,
            "sources": [s.as_dict() for s in self.sources], "splits": dict(self.splits),
            "categories": {k: dict(v) for k, v in self.categories.items()},
            "limitations": list(self.limitations), "arenas": list(self.arenas),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetRecord:
        if data.get("schema") != DATASET_SCHEMA:
            raise DatasetError(f"not a {DATASET_SCHEMA} record")
        record = cls(
            dataset_id=data["dataset_id"], version=data["version"], sha256=data["sha256"], kind=data["kind"],
            digest_rule=data["digest_rule"], provenance=data["provenance"], licence=data["licence"],
            sources=tuple(SourcePin.from_dict(s) for s in data["sources"]), splits=dict(data.get("splits") or {}),
            categories={k: dict(v) for k, v in (data.get("categories") or {}).items()},
            limitations=tuple(data.get("limitations") or ()), arenas=tuple(data.get("arenas") or ()),
        )
        if data.get("identity") != record.identity():
            raise DatasetError(f"stored identity {data.get('identity')!r} != derived {record.identity()!r}")
        return record


class DatasetRegistry:
    """id@version -> record; a version is written once."""

    def __init__(self, records: Iterable[DatasetRecord] = ()) -> None:
        self._records: dict[tuple[str, str], DatasetRecord] = {}
        for record in records:
            self.register(record)

    def register(self, record: DatasetRecord) -> DatasetRecord:
        key = (record.dataset_id, record.version)
        existing = self._records.get(key)
        if existing is not None and existing.sha256 != record.sha256:
            raise DatasetError(
                f"{record.dataset_id}@{record.version} is already registered with digest {existing.sha256[:12]}; "
                "a changed dataset is a new version"
            )
        self._records[key] = record
        return record

    def get(self, identity: str) -> DatasetRecord:
        parsed = parse_dataset(identity)
        record = self._records.get((parsed.dataset_id, parsed.version))
        if record is None or record.sha256 != parsed.sha256:
            raise DatasetError(f"{identity} is not registered")
        if parsed.split is not None and record.splits and parsed.split not in record.splits:
            raise DatasetError(f"{identity}: split {parsed.split!r} is not one of {sorted(record.splits)}")
        return record

    def all(self) -> list[DatasetRecord]:
        return [self._records[k] for k in sorted(self._records)]

    def fingerprint(self) -> str:
        return digest_of([r.as_dict() for r in self.all()])


__all__ = ["DATASET_KINDS", "DATASET_SCHEMA", "DatasetError", "DatasetRecord", "DatasetRegistry"]
