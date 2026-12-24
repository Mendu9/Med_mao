"""BenchmarkRegistry: which benchmark (dataset + protocol + metrics) an experiment is scored on.

A benchmark entry binds a dataset identity to the metric family and the declared comparison
protocol. Its IDENT-1 identity is ``benchmark:<benchmark_id>#<fingerprint>`` where the fingerprint
is the sha256 of the entry's canonical JSON, so two runs that claim the same benchmark scored the
same dataset digest under the same protocol - or they carry different identities.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from mao.evallab.canonical import digest_of
from mao.evallab.identity import BenchmarkIdentity, format_identity, parse_benchmark, parse_dataset
from mao.evallab.metrics import MetricRegistry, default_registry


class BenchmarkRegistryError(ValueError):
    """Unknown, conflicting or malformed benchmark entry."""


@dataclass(frozen=True)
class BenchmarkEntry:
    benchmark_id: str
    dataset: str  # IDENT-1 dataset identity (no split: the entry covers every split)
    metric_family: str
    metrics: tuple[str, ...]
    deciding_split: str
    protocol: str
    arenas: tuple[str, ...]
    notes: Mapping[str, Any] = field(default_factory=dict)

    def body(self) -> dict[str, Any]:
        return {"benchmark_id": self.benchmark_id, "dataset": self.dataset, "metric_family": self.metric_family,
                "metrics": list(self.metrics), "deciding_split": self.deciding_split, "protocol": self.protocol,
                "arenas": list(self.arenas), "notes": dict(self.notes)}

    def fingerprint(self) -> str:
        return digest_of(self.body())

    def identity(self) -> str:
        return format_identity(BenchmarkIdentity(self.benchmark_id, self.fingerprint()))

    def as_dict(self) -> dict[str, Any]:
        return {**self.body(), "identity": self.identity()}


class BenchmarkRegistry:
    def __init__(self, entries: Iterable[BenchmarkEntry] = (), metrics: MetricRegistry | None = None) -> None:
        self.metrics = metrics or default_registry()
        self._entries: dict[str, BenchmarkEntry] = {}
        for entry in entries:
            self.register(entry)

    def register(self, entry: BenchmarkEntry) -> str:
        dataset = parse_dataset(entry.dataset)
        if dataset.split is not None:
            raise BenchmarkRegistryError("a benchmark covers the whole dataset; name the split in the experiment")
        for name in entry.metrics:
            spec = self.metrics.get(name)
            if spec.family != entry.metric_family:
                raise BenchmarkRegistryError(f"{name} is family {spec.family!r}, entry declares {entry.metric_family!r}")
        existing = self._entries.get(entry.benchmark_id)
        if existing is not None and existing.fingerprint() != entry.fingerprint():
            raise BenchmarkRegistryError(f"benchmark {entry.benchmark_id} is registered with another fingerprint")
        self._entries[entry.benchmark_id] = entry
        return entry.identity()

    def get(self, identity: str) -> BenchmarkEntry:
        parsed = parse_benchmark(identity)
        entry = self._entries.get(parsed.benchmark_id)
        if entry is None or entry.fingerprint() != parsed.fingerprint:
            raise BenchmarkRegistryError(f"{identity} is not registered (or its fingerprint changed)")
        return entry

    def all(self) -> list[BenchmarkEntry]:
        return [self._entries[k] for k in sorted(self._entries)]


__all__ = ["BenchmarkEntry", "BenchmarkRegistry", "BenchmarkRegistryError"]
