"""P2-8 (Wave 6, C1): a fusion configuration as a value - declared, digested and frozen.

A :class:`FusionConfig` says exactly how two leg lists become one candidate list:
the method, its parameters, how deep each leg is read, how the dense leg is
searched, and which leg artifacts it was measured over. Its :meth:`digest` is a
sha256 over a canonical JSON form, so "the frozen candidate" is one value that a
later task can recompute and refuse to use if it moved.

Wave 6 freezes ONE such value - ``manifests/candidates/fusion.candidate.json`` -
after C1 and before any reranker is scored (S4: fusion is not re-tuned after a
reranker result). :func:`load_frozen` re-derives the digest from the fields and
refuses a file whose recorded digest disagrees. Nothing on the request path
reads this module: the production pipeline keeps its incumbent RRF until P2-12.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mao.rag.contracts import RetrievalResult
from mao.rag.retrieval.fusion import MINMAX, ZSCORE, FusionError, normalized_fusion, weighted_rrf

FUSION_CONFIG_SCHEMA = "mao.rag.fusion_config/1.0.0"
FROZEN_SCHEMA = "mao.rag.fusion_candidate/1.0.0"

RRF_METHOD = "rrf"
MINMAX_METHOD = MINMAX
ZSCORE_METHOD = ZSCORE
NATIVE_RRF_METHOD = "native_rrf"
NATIVE_DBSF_METHOD = "native_dbsf"
CLIENT_METHODS: frozenset[str] = frozenset({RRF_METHOD, MINMAX_METHOD, ZSCORE_METHOD})
NATIVE_METHODS: frozenset[str] = frozenset({NATIVE_RRF_METHOD, NATIVE_DBSF_METHOD})
METHODS: frozenset[str] = CLIENT_METHODS | NATIVE_METHODS

DENSE = "dense"
SPARSE = "sparse"
LEGS: tuple[str, ...] = (DENSE, SPARSE)


class FusionConfigError(ValueError):
    """A fusion configuration that is malformed, or a frozen file that no longer matches itself."""


@dataclass(frozen=True)
class FusionConfig:
    """One fusion candidate. Frozen; construct it, digest it, never mutate it."""

    method: str
    depth: int
    weights: Mapping[str, float]
    rrf_k: int | None = None
    dense_search: Mapping[str, Any] = field(default_factory=lambda: {"mode": "exact"})
    legs: Mapping[str, str] = field(default_factory=dict)
    chunker_id: str = ""

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise FusionConfigError(f"unknown method {self.method!r}; declared: {sorted(METHODS)}")
        if isinstance(self.depth, bool) or not isinstance(self.depth, int) or self.depth < 1:
            raise FusionConfigError(f"depth must be a positive int, got {self.depth!r}")
        if set(self.weights) != set(LEGS):
            raise FusionConfigError(f"weights must name exactly {list(LEGS)}, got {sorted(self.weights)}")
        for leg, weight in self.weights.items():
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight < 0:
                raise FusionConfigError(f"weight for {leg} must be a non-negative number, got {weight!r}")
        if not any(self.weights[leg] > 0 for leg in LEGS):
            raise FusionConfigError("at least one leg must carry weight")
        uses_k = self.method in {RRF_METHOD, NATIVE_RRF_METHOD}
        if self.method == RRF_METHOD and (isinstance(self.rrf_k, bool) or not isinstance(self.rrf_k, int) or self.rrf_k < 0):
            raise FusionConfigError(f"rrf needs a non-negative int rrf_k, got {self.rrf_k!r}")
        if not uses_k and self.rrf_k is not None:
            raise FusionConfigError(f"{self.method} takes no rrf_k")
        object.__setattr__(self, "weights", MappingProxyType({leg: float(self.weights[leg]) for leg in LEGS}))
        object.__setattr__(self, "dense_search", MappingProxyType(dict(self.dense_search)))
        object.__setattr__(self, "legs", MappingProxyType(dict(self.legs)))

    @property
    def label(self) -> str:
        w = f"w{self.weights[DENSE]:g}:{self.weights[SPARSE]:g}"
        k = f"k{self.rrf_k}" if self.rrf_k is not None else ""
        return "|".join(p for p in (self.method, k, w, f"d{self.depth}") if p)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": FUSION_CONFIG_SCHEMA,
            "method": self.method,
            "rrf_k": self.rrf_k,
            "weights": dict(self.weights),
            "depth": self.depth,
            "dense_search": dict(self.dense_search),
            "legs": dict(self.legs),
            "chunker_id": self.chunker_id,
        }

    def digest(self) -> str:
        canonical = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FusionConfig:
        if data.get("schema") != FUSION_CONFIG_SCHEMA:
            raise FusionConfigError(f"schema {data.get('schema')!r} is not {FUSION_CONFIG_SCHEMA!r}")
        return cls(
            method=data["method"], depth=data["depth"], weights=data["weights"], rrf_k=data.get("rrf_k"),
            dense_search=data.get("dense_search", {}), legs=data.get("legs", {}), chunker_id=data.get("chunker_id", ""),
        )


def fuse(
    config: FusionConfig,
    dense: Sequence[RetrievalResult],
    sparse: Sequence[RetrievalResult],
) -> tuple[RetrievalResult, ...]:
    """The candidate list *config* makes from the two legs' lists (each read to ``config.depth``).

    Client-side methods only. The native methods run inside Qdrant (a prefetch per
    leg and a server-side fusion query) and are measured by the benchmark harness
    against a local-mode collection; there is no pure-function form of them.
    """
    if config.method in NATIVE_METHODS:
        raise FusionConfigError(f"{config.method} runs inside Qdrant; it has no client-side fuse()")
    legs = [(tuple(dense[: config.depth]), config.weights[DENSE]), (tuple(sparse[: config.depth]), config.weights[SPARSE])]
    legs = [(results, weight) for results, weight in legs if weight > 0]
    try:
        if config.method == RRF_METHOD:
            assert config.rrf_k is not None  # __post_init__ guarantees it
            return weighted_rrf(legs, k=config.rrf_k)
        return normalized_fusion(legs, method=config.method)
    except FusionError as exc:
        raise FusionConfigError(f"{config.label}: {exc}") from exc


def frozen_payload(config: FusionConfig, **record: Any) -> dict[str, Any]:
    """The frozen-candidate file's content: the config, its digest, and the record of why."""
    return {"schema": FROZEN_SCHEMA, "config": config.as_dict(), "config_digest": config.digest(), **record}


def load_frozen(path: Path, *, expected_digest: str | None = None) -> tuple[FusionConfig, dict[str, Any]]:
    """Read a frozen candidate, re-derive its digest from the fields, and refuse any disagreement."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != FROZEN_SCHEMA:
        raise FusionConfigError(f"{path}: schema {data.get('schema')!r} is not {FROZEN_SCHEMA!r}")
    config = FusionConfig.from_dict(data["config"])
    if config.digest() != data.get("config_digest"):
        raise FusionConfigError(
            f"{path}: the recorded digest {data.get('config_digest')} is not the digest of the recorded "
            f"config ({config.digest()}); the frozen candidate was edited after it was frozen"
        )
    if expected_digest is not None and config.digest() != expected_digest:
        raise FusionConfigError(f"{path}: frozen config {config.digest()} is not the expected {expected_digest}")
    return config, data


__all__ = [
    "DENSE",
    "FROZEN_SCHEMA",
    "FUSION_CONFIG_SCHEMA",
    "FusionConfig",
    "FusionConfigError",
    "METHODS",
    "NATIVE_METHODS",
    "SPARSE",
    "frozen_payload",
    "fuse",
    "load_frozen",
]
