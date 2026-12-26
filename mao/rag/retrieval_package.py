"""P2-12: a retrieval package - one promotable strategy named by immutable component identities.

Why this exists
---------------
Before Wave 7 "the retrieval strategy" was whatever a set of free-floating names
said at import time: ``EMBED_MODEL``, ``RERANKER_MODEL``, a hard-coded RRF ``k``,
whichever collection ``QDRANT_COLLECTION`` named. P2-12 requires that "a promoted
retrieval strategy points to compatible immutable manifest IDs rather than
free-floating model names/config dictionaries". A :class:`RetrievalPackage` is
that pointer set:

``corpus``     the pinned source artifact (id, revision, documents sha256)
``chunking``   the chunker id and the chunk manifest's chunk-id digest
``sparse``     the sparse manifest (id, output sha256) and its BM25 parameters
``dense``      the dense-index artifact identity (model, revision, chunk set) and
               how the served replay must be searched
``fusion``     a :class:`~mao.rag.retrieval.fusion_config.FusionConfig` and its digest
``reranker``   a pinned reranker, or ``None`` (the deterministic R-15 fallback)
``graph``      a graph manifest reference, or ``None`` (no graph step)
``ontology``   the query-expansion function and the ontology manifest reference
``benchmark``  the benchmark identity the package was selected on
``serving``    the alias the request path reads and the collection behind it
``rollback``   what the previous package was and where it is served from

:func:`parse_package` re-derives the package digest and the fusion digest and
refuses any disagreement between components (a chunker the legs do not share, a
fusion config measured over another dense artifact, an unpinned model). The
module is pure: no torch, no network, no Qdrant client - the request path may
import it (R-18), and it imports nothing from ``mao.control``.

The RetrievalStrategyRegistry is the set of package files this module can load:
the promoted package (``manifests/retrieval_package.manifest.json``) and any
candidate package under ``manifests/candidates/package.*.json``. The other P2-12
registries already exist and are referenced, not duplicated: EmbeddingRegistry
(:mod:`mao.rag.embedding_registry`), RerankerRegistry
(:mod:`mao.rag.reranker_registry`), OntologyRegistry
(:mod:`mao.rag.ontology_registry`), the tokenizer registry
(:mod:`mao.rag.retrieval.tokenize`) and the C6 index manifests
(:mod:`mao.artifacts.index_manifest`).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mao.rag.retrieval.fusion_config import FusionConfig, FusionConfigError

PACKAGE_SCHEMA = "mao.rag.retrieval_package/1.0.0"
REGISTRY_VERSION = "mao.rag.retrieval_strategy_registry/1.0.0"

MANIFEST_DIR: Path = Path(__file__).resolve().parents[2] / "manifests"
PROMOTED_PACKAGE_PATH: Path = MANIFEST_DIR / "retrieval_package.manifest.json"
CANDIDATE_GLOB = "candidates/package.*.json"
#: P08B B1.9: packages promoted for a surface other than chat (contract MAO-CORPUS-V2@0.1.0 s.6.1).
PACKAGES_GLOB = "packages/retrieval_package.*.manifest.json"

COMPONENTS: tuple[str, ...] = (
    "corpus", "chunking", "sparse", "dense", "fusion", "reranker", "graph", "ontology", "benchmark",
    "serving", "rollback",
)
#: Components that may be ``None``: "no reranker" and "no graph step" are decisions, not omissions.
OPTIONAL_COMPONENTS: frozenset[str] = frozenset({"reranker", "graph"})

DENSE_SEARCH_MODES: frozenset[str] = frozenset({"exact", "hnsw"})

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_REVISION_RE = re.compile(r"\A[0-9a-f]{40}\Z")


class RetrievalPackageError(ValueError):
    """A package file is malformed, edited after it was digested, or internally incompatible."""


def _require(data: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in data or data[key] is None or data[key] == "":
        raise RetrievalPackageError(f"{where}: missing {key!r}")
    return data[key]


def _require_sha256(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise RetrievalPackageError(f"{where}: {value!r} is not a 64-hex sha256")
    return value


def _require_revision(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _REVISION_RE.match(value):
        raise RetrievalPackageError(f"{where}: {value!r} is not an exact 40-hex revision (a floating name is refused)")
    return value


def canonical_digest(body: Mapping[str, Any]) -> str:
    """sha256 over the canonical JSON of *body* without its ``package_digest``."""
    payload = {k: v for k, v in body.items() if k != "package_digest"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DenseSearch:
    """How the served replay is searched so that it reproduces the evaluated lists."""

    mode: str
    hnsw_ef: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in DENSE_SEARCH_MODES:
            raise RetrievalPackageError(f"dense search mode {self.mode!r} is not one of {sorted(DENSE_SEARCH_MODES)}")
        if self.mode == "hnsw" and (isinstance(self.hnsw_ef, bool) or not isinstance(self.hnsw_ef, int)
                                    or self.hnsw_ef < 1):
            raise RetrievalPackageError(f"hnsw search needs a positive int hnsw_ef, got {self.hnsw_ef!r}")
        if self.mode == "exact" and self.hnsw_ef is not None:
            raise RetrievalPackageError("exact search takes no hnsw_ef")


@dataclass(frozen=True)
class RetrievalPackage:
    """One parsed, digest-verified package. Construct through :func:`parse_package`."""

    package_id: str
    version: str
    status: str
    components: Mapping[str, Any]
    fusion: FusionConfig
    dense_search: DenseSearch
    digest: str

    @property
    def chunker_id(self) -> str:
        return str(self.components["chunking"]["chunker_id"])

    @property
    def reranker(self) -> Mapping[str, Any] | None:
        return self.components["reranker"]

    @property
    def graph(self) -> Mapping[str, Any] | None:
        return self.components["graph"]

    @property
    def alias(self) -> str:
        return str(self.components["serving"]["alias"])

    @property
    def collection(self) -> str:
        return str(self.components["serving"]["collection"])

    @property
    def dense_identity(self) -> str:
        return str(self.components["dense"]["identity"])

    @property
    def sparse_parameters(self) -> Mapping[str, Any]:
        return self.components["sparse"]

    @property
    def top_n(self) -> int:
        return int(self.components["serving"]["top_n"])

    @property
    def label(self) -> str:
        return f"{self.package_id}@{self.version}"


def _check_components(components: Mapping[str, Any]) -> None:
    missing = [c for c in COMPONENTS if c not in components]
    if missing:
        raise RetrievalPackageError(f"package names no {missing}; every component is declared, 'none' explicitly")
    for name in COMPONENTS:
        if components[name] is None and name not in OPTIONAL_COMPONENTS:
            raise RetrievalPackageError(f"component {name!r} cannot be none")

    corpus = components["corpus"]
    _require(corpus, "artifact_id", "corpus")
    _require_revision(_require(corpus, "revision", "corpus"), "corpus.revision")
    _require_sha256(_require(corpus, "documents_sha256", "corpus"), "corpus.documents_sha256")

    chunking = components["chunking"]
    _require(chunking, "manifest_id", "chunking")
    chunker = _require(chunking, "chunker_id", "chunking")
    _require_sha256(_require(chunking, "chunk_ids_digest", "chunking"), "chunking.chunk_ids_digest")

    sparse = components["sparse"]
    for key in ("manifest_id", "tokenizer_id", "implementation", "k1", "b", "chunker_id"):
        _require(sparse, key, "sparse")
    _require_sha256(_require(sparse, "output_sha256", "sparse"), "sparse.output_sha256")

    dense = components["dense"]
    for key in ("manifest_id", "model_id", "chunker_id", "collection_contract"):
        _require(dense, key, "dense")
    _require_revision(_require(dense, "model_revision", "dense"), "dense.model_revision")
    _require_sha256(_require(dense, "identity", "dense"), "dense.identity")
    _require_sha256(_require(dense, "vectors_sha256", "dense"), "dense.vectors_sha256")

    disagree = {name: comp["chunker_id"] for name, comp in (("sparse", sparse), ("dense", dense))
                if comp["chunker_id"] != chunker}
    if disagree:
        raise RetrievalPackageError(
            f"the legs do not index the package's chunk set {chunker!r}: {disagree}; fusing them joins nothing"
        )

    reranker = components["reranker"]
    if reranker is not None:
        for key in ("spec_id", "model_id"):
            _require(reranker, key, "reranker")
        _require_revision(_require(reranker, "revision", "reranker"), "reranker.revision")
        _require_sha256(_require(reranker, "weights_sha256", "reranker"), "reranker.weights_sha256")

    graph = components["graph"]
    if graph is not None:
        _require(graph, "manifest_id", "graph")
        _require_sha256(_require(graph, "sha256", "graph"), "graph.sha256")

    ontology = components["ontology"]
    _require(ontology, "query_expansion", "ontology")
    _require(ontology, "manifest_id", "ontology")

    benchmark = components["benchmark"]
    _require(benchmark, "benchmark_id", "benchmark")
    _require_sha256(_require(benchmark, "fingerprint", "benchmark"), "benchmark.fingerprint")

    serving = components["serving"]
    for key in ("alias", "collection", "top_n"):
        _require(serving, key, "serving")
    if serving["alias"] == serving["collection"]:
        raise RetrievalPackageError("serving.alias and serving.collection must differ: the alias is the switch")
    top_n = serving["top_n"]
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise RetrievalPackageError(f"serving.top_n must be a positive int, got {top_n!r}")

    rollback = components["rollback"]
    _require(rollback, "previous", "rollback")
    _require(rollback, "collection", "rollback")


def parse_package(data: Mapping[str, Any]) -> RetrievalPackage:
    """Parse a package document, re-derive its digests, and refuse anything that does not hold together."""
    if data.get("schema") != PACKAGE_SCHEMA:
        raise RetrievalPackageError(f"schema {data.get('schema')!r} is not {PACKAGE_SCHEMA!r}")
    package_id = _require(data, "package_id", "package")
    version = _require(data, "version", "package")
    status = _require(data, "status", "package")
    components = _require(data, "components", "package")
    if not isinstance(components, Mapping):
        raise RetrievalPackageError("components must be a mapping")
    _check_components(components)

    recorded = data.get("package_digest")
    derived = canonical_digest(data)
    if recorded != derived:
        raise RetrievalPackageError(
            f"package digest {recorded} is not the digest of its content ({derived}); the package was edited "
            "after it was digested"
        )

    fusion_block = components["fusion"]
    try:
        fusion = FusionConfig.from_dict(_require(fusion_block, "config", "fusion"))
    except (FusionConfigError, KeyError, TypeError) as exc:
        raise RetrievalPackageError(f"fusion: {exc}") from exc
    if fusion.digest() != fusion_block.get("config_digest"):
        raise RetrievalPackageError(
            f"fusion config digest {fusion_block.get('config_digest')} is not the digest of the recorded config "
            f"({fusion.digest()})"
        )
    if fusion.chunker_id != components["chunking"]["chunker_id"]:
        raise RetrievalPackageError(
            f"fusion was measured over {fusion.chunker_id!r}, the package serves {components['chunking']['chunker_id']!r}"
        )
    if fusion.legs.get("dense") != components["dense"]["identity"]:
        raise RetrievalPackageError("fusion was measured over another dense artifact than the package serves")

    raw_search = _require(components["dense"], "search", "dense")
    dense_search = DenseSearch(mode=_require(raw_search, "mode", "dense.search"), hnsw_ef=raw_search.get("hnsw_ef"))

    return RetrievalPackage(
        package_id=str(package_id), version=str(version), status=str(status),
        components=MappingProxyType(dict(components)), fusion=fusion, dense_search=dense_search, digest=derived,
    )


def verify_against_shipped_manifests(package: RetrievalPackage, manifest_dir: Path | None = None) -> None:
    """Refuse a package that disagrees with the shipped C6 manifests it names (local files only).

    The package adds content identity (artifact digests) on top of the C6 manifests; it may never
    contradict them: the chunk-id digest, the sparse corpus bytes and parameters, the dense model
    and revision, and the corpus revision must be the ones the shipped manifests pin.
    """
    from mao.artifacts.index_manifest import load_index_manifest, shipped_index_manifest

    def shipped(kind: str) -> Any:
        if manifest_dir is None:
            return shipped_index_manifest(kind)
        from mao.artifacts.index_manifest import MANIFEST_FILENAMES

        return load_index_manifest(manifest_dir / MANIFEST_FILENAMES[kind])

    c = package.components
    chunk, sparse, vector = shipped("chunk"), shipped("sparse"), shipped("vector")
    problems: list[str] = []
    checks = (
        ("chunking.manifest_id", c["chunking"]["manifest_id"], chunk.manifest_id),
        ("chunking.chunker_id", c["chunking"]["chunker_id"], chunk.chunker_id),
        ("chunking.chunk_ids_digest", c["chunking"]["chunk_ids_digest"], chunk.output.sha256),
        ("sparse.manifest_id", c["sparse"]["manifest_id"], sparse.manifest_id),
        ("sparse.output_sha256", c["sparse"]["output_sha256"], sparse.output.sha256),
        ("sparse.tokenizer_id", c["sparse"]["tokenizer_id"], sparse.build_parameters.get("tokenizer_id")),
        ("sparse.k1", float(c["sparse"]["k1"]), float(sparse.build_parameters.get("k1"))),
        ("sparse.b", float(c["sparse"]["b"]), float(sparse.build_parameters.get("b"))),
        ("dense.manifest_id", c["dense"]["manifest_id"], vector.manifest_id),
        ("dense.model_id", c["dense"]["model_id"], vector.model.model_id if vector.model else None),
        ("dense.model_revision", c["dense"]["model_revision"], vector.model.revision if vector.model else None),
        ("dense.chunker_id", c["dense"]["chunker_id"], vector.chunker_id),
        ("corpus.revision", c["corpus"]["revision"], chunk.source.revision),
        ("corpus.documents_sha256", c["corpus"]["documents_sha256"], chunk.source.sha256),
    )
    for where, declared, pinned in checks:
        if declared != pinned:
            problems.append(f"{where}: package {declared!r}, shipped manifest {pinned!r}")
    if problems:
        raise RetrievalPackageError(f"{package.label} contradicts the shipped C6 manifests: " + "; ".join(problems))


def with_digest(body: Mapping[str, Any]) -> dict[str, Any]:
    """*body* with its ``package_digest`` set - how a package file is written."""
    out = {k: v for k, v in body.items() if k != "package_digest"}
    out["package_digest"] = canonical_digest(out)
    return out


def load_package(path: str | Path) -> RetrievalPackage:
    location = Path(path)
    try:
        data = json.loads(location.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RetrievalPackageError(f"{location}: no package file") from exc
    except json.JSONDecodeError as exc:
        raise RetrievalPackageError(f"{location}: not JSON ({exc})") from exc
    try:
        return parse_package(data)
    except RetrievalPackageError as exc:
        raise RetrievalPackageError(f"{location}: {exc}") from exc


def strategy_registry(manifest_dir: Path = MANIFEST_DIR) -> Mapping[str, RetrievalPackage]:
    """The RetrievalStrategyRegistry: every package file this repository ships, keyed by label.

    Refuses (rather than skips) a file that does not verify, and two files claiming one label.
    """
    paths = sorted(manifest_dir.glob(CANDIDATE_GLOB)) + sorted(manifest_dir.glob(PACKAGES_GLOB))
    promoted = manifest_dir / PROMOTED_PACKAGE_PATH.name
    if promoted.exists():
        paths.insert(0, promoted)
    registry: dict[str, RetrievalPackage] = {}
    for path in paths:
        package = load_package(path)
        if package.label in registry:
            raise RetrievalPackageError(f"{path}: {package.label} is declared twice")
        registry[package.label] = package
    return MappingProxyType(registry)


__all__ = [
    "CANDIDATE_GLOB",
    "COMPONENTS",
    "DenseSearch",
    "PACKAGES_GLOB",
    "PACKAGE_SCHEMA",
    "PROMOTED_PACKAGE_PATH",
    "REGISTRY_VERSION",
    "RetrievalPackage",
    "RetrievalPackageError",
    "canonical_digest",
    "load_package",
    "parse_package",
    "strategy_registry",
    "with_digest",
]
