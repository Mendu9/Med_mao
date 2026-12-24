"""P2-7: the declared Qdrant collection contract, and replaying a dense-index artifact into it.

Why this exists
---------------
Before Wave 5 the vector index was only ever *server state*: whatever a history of
ingestion writes left in ``mao_knowledge``. ``index.manifest.json`` could check
the model name and the vector dimension, and nothing else — so a collection
embedded by another model of the same dimension, or cut by another chunker, or
holding documents the pinned corpus excludes, passes. (The served collection is
in fact such a case; ``scripts/audit_vector_collection.py`` records it.)

This module makes a collection a **replay of an artifact**
(:mod:`mao.rag.dense_index`) under a declared :class:`CollectionContract`:

* **identity-addressed name** — ``<qualified base>__dx_<identity[:12]>``. The base
  comes from :func:`mao.rag.vector_store.collection_name`, so the per-worktree
  suffix of audit §7.1 (R-52) applies unchanged; the identity suffix means two
  artifacts can never share a collection, and the served, unsuffixed name can
  never be written by this path.
* **declared topology** — one unnamed dense vector (size, cosine, float32), HNSW
  ``m``/``ef_construct``, no quantization, on-disk payload, one shard, one
  replica, a payload schema carrying the C2 identity of every point, and keyword
  payload indexes on ``doc_id`` and ``index_identity``. These are the values the
  live cluster already uses, recorded rather than re-chosen: Qdrant is the
  incumbent and is challenged only by a measured requirement (HNSW recall against
  exact search, measured at J2).
* **replay + verification** — create or verify, upsert deterministic point ids,
  then check config, point count, the identity on every point, and exact vector
  and payload equality on a seeded sample. A second replay is a verified no-op.

P2-12 (Wave 7) adds the hybrid collection the promoted package serves from (the
dense artifact plus the native sparse vectors of :mod:`mao.rag.hybrid_index`) and
the alias switch (:func:`point_alias`) that makes a verified replay the request
path's target without rewriting any collection in place. Nothing in this module
is on the request path.
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from mao.rag.contracts import ChunkRef, is_chunk_id
from mao.rag.dense_index import DTYPE, DenseIndexArtifact, DenseIndexIdentity
from mao.rag.hybrid_index import DENSE_VECTOR, PAYLOAD_HYBRID_IDENTITY, PAYLOAD_ROW, SPARSE_VECTOR
from mao.rag.local_qdrant import local_qdrant_client
from mao.rag.payload_fields import (
    HYBRID_PAYLOAD_FIELDS,
    PAYLOAD_CHUNKER_ID,
    PAYLOAD_DOC_SHA256,
    PAYLOAD_FIELDS,
    PAYLOAD_INDEX_IDENTITY,
    PAYLOAD_SECTION,
    PAYLOAD_SPAN_END,
    PAYLOAD_SPAN_START,
)
from mao.rag.vector_store import (
    PAYLOAD_CHUNK_ID,
    PAYLOAD_DOC_ID,
    PAYLOAD_SOURCE,
    PAYLOAD_TEXT,
    QDRANT,
    collection_name,
    point_id_for,
)

CONTRACT_VERSION = "mao.rag.vector_topology/1.0.0"
IDENTITY_SEPARATOR = "__dx_"

DEFAULT_BATCH_SIZE = 256
DEFAULT_SAMPLE = 256
#: Qdrant re-normalises cosine vectors in float32 on insert; a stored unit vector
#: may move in its last bits. Anything near 1e-4 is a different vector.
VECTOR_TOLERANCE = 1e-6


class TopologyError(ValueError):
    """A collection is not, or cannot be made, the declared replay of its artifact."""


@dataclass(frozen=True)
class CollectionContract:
    """The declared collection for one dense-index artifact."""

    identity_digest: str
    dimension: int
    distance: str = "Cosine"
    datatype: str = DTYPE
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100
    full_scan_threshold: int = 10000
    quantization: str | None = None
    on_disk_payload: bool = True
    shard_number: int = 1
    replication_factor: int = 1
    payload_fields: tuple[str, ...] = PAYLOAD_FIELDS
    payload_indexes: Mapping[str, str] = field(
        default_factory=lambda: {PAYLOAD_DOC_ID: "keyword", PAYLOAD_INDEX_IDENTITY: "keyword"}
    )
    contract_version: str = CONTRACT_VERSION

    @classmethod
    def for_identity(cls, identity: DenseIndexIdentity) -> CollectionContract:
        return cls(identity_digest=identity.digest, dimension=identity.embedding.dimension)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["payload_fields"] = list(self.payload_fields)
        data["payload_indexes"] = dict(self.payload_indexes)
        return data

    def expected_config(self) -> dict[str, Any]:
        """The fields a collection's reported config is compared on."""
        return {
            "vector_size": self.dimension,
            "distance": self.distance,
            "datatype": self.datatype,
            "hnsw_m": self.hnsw_m,
            "hnsw_ef_construct": self.hnsw_ef_construct,
            "full_scan_threshold": self.full_scan_threshold,
            "quantization": self.quantization,
            "on_disk_payload": self.on_disk_payload,
            "shard_number": self.shard_number,
            "replication_factor": self.replication_factor,
            "sparse_vectors": None,
        }


# ---------------------------------------------------------------------------
# naming — the isolation rule
# ---------------------------------------------------------------------------


def candidate_collection_name(identity: DenseIndexIdentity, *, base: str | None = None) -> str:
    """``<qualified base>__dx_<identity[:12]>`` — the only names this module writes."""
    qualified = collection_name(QDRANT) if base is None else base
    return f"{qualified}{IDENTITY_SEPARATOR}{identity.short}"


def require_candidate_name(name: str, identity: DenseIndexIdentity, *, served: str | None = None) -> None:
    """Refuse the served collection, any unsuffixed name, and another identity's name."""
    served_name = collection_name(QDRANT) if served is None else served
    if name == served_name or IDENTITY_SEPARATOR not in name:
        raise TopologyError(
            f"refusing to write {name!r}: only identity-addressed candidate collections "
            f"('<base>{IDENTITY_SEPARATOR}<identity>') are written by a replay. The served collection "
            f"({served_name!r}) is read-only until P2-12 promotes a verified candidate."
        )
    if not name.endswith(f"{IDENTITY_SEPARATOR}{identity.short}"):
        raise TopologyError(f"{name!r} does not name identity {identity.short}; one collection per artifact")


# ---------------------------------------------------------------------------
# observing a collection
# ---------------------------------------------------------------------------


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def observed_config(client: Any, name: str) -> dict[str, Any]:
    """The collection's reported config, flattened. ``None`` where the backend reports nothing."""
    info = client.get_collection(name)
    params = info.config.params
    vectors = params.vectors
    hnsw = info.config.hnsw_config
    quantization = info.config.quantization_config
    return {
        "vector_size": getattr(vectors, "size", None),
        "distance": _enum_value(getattr(vectors, "distance", None)),
        "datatype": _enum_value(getattr(vectors, "datatype", None)),
        "hnsw_m": getattr(hnsw, "m", None),
        "hnsw_ef_construct": getattr(hnsw, "ef_construct", None),
        "full_scan_threshold": getattr(hnsw, "full_scan_threshold", None),
        "quantization": None if quantization is None else type(quantization).__name__,
        "on_disk_payload": params.on_disk_payload,
        "shard_number": params.shard_number,
        "replication_factor": params.replication_factor,
        "sparse_vectors": None if not params.sparse_vectors else sorted(params.sparse_vectors),
        "points": info.points_count,
        "payload_schema": {k: str(_enum_value(v.data_type)) for k, v in (info.payload_schema or {}).items()},
    }


#: Fields a backend may leave unreported (``None``) without that being a mismatch:
#: Qdrant local mode reports neither the datatype default, the payload placement
#: nor sharding. They are listed as unreported, never silently passed.
_MAY_BE_UNREPORTED = frozenset({"datatype", "on_disk_payload", "shard_number", "replication_factor"})
_DEFAULTS_WHEN_UNREPORTED = {"datatype": DTYPE}


def compare_config(contract: CollectionContract, observed: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """``(mismatches, unreported)`` of a reported config against the contract."""
    mismatches: list[str] = []
    unreported: list[str] = []
    for key, expected in contract.expected_config().items():
        actual = observed.get(key)
        if actual is None and key in _MAY_BE_UNREPORTED:
            if expected != _DEFAULTS_WHEN_UNREPORTED.get(key, object()):
                unreported.append(key)
            continue
        if actual != expected:
            mismatches.append(f"{key}: expected {expected!r}, collection reports {actual!r}")
    return mismatches, unreported


def _existing(client: Any) -> set[str]:
    return {c.name for c in client.get_collections().collections}


def _count(client: Any, name: str, *, identity: str | None = None) -> int:
    if identity is None:
        return int(client.count(name, exact=True).count)
    from qdrant_client import models

    flt = models.Filter(must=[models.FieldCondition(key=PAYLOAD_INDEX_IDENTITY, match=models.MatchValue(value=identity))])
    return int(client.count(name, count_filter=flt, exact=True).count)


# ---------------------------------------------------------------------------
# creating and replaying
# ---------------------------------------------------------------------------


def create_collection(client: Any, name: str, contract: CollectionContract) -> None:
    from qdrant_client import models

    client.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(
            size=contract.dimension, distance=models.Distance.COSINE, datatype=models.Datatype.FLOAT32
        ),
        hnsw_config=models.HnswConfigDiff(
            m=contract.hnsw_m, ef_construct=contract.hnsw_ef_construct,
            full_scan_threshold=contract.full_scan_threshold,
        ),
        on_disk_payload=contract.on_disk_payload,
        shard_number=contract.shard_number,
        replication_factor=contract.replication_factor,
    )
    for key, kind in contract.payload_indexes.items():
        if kind != "keyword":  # pragma: no cover - the contract declares keyword only
            raise TopologyError(f"unsupported payload index kind {kind!r}")
        client.create_payload_index(name, key, models.PayloadSchemaType.KEYWORD)


def point_key(ref: ChunkRef) -> str:
    """The point's key: a C2 id is shared by byte-identical documents, so the doc id joins it."""
    return f"{ref.chunk_id}|{ref.doc_id}"


def point_ids(refs: Sequence[ChunkRef]) -> list[int]:
    """Deterministic Qdrant ids (``vector_store.point_id_for`` over :func:`point_key`), refused on collision."""
    ids = [point_id_for(point_key(ref)) for ref in refs]
    if len(set(ids)) != len(ids):
        raise TopologyError("two chunks derive the same point id; refusing a replay that would overwrite one")
    return ids


def payload_for(ref: ChunkRef, text: str, identity_digest: str) -> dict[str, Any]:
    return {
        PAYLOAD_CHUNK_ID: ref.chunk_id,
        PAYLOAD_DOC_ID: ref.doc_id,
        PAYLOAD_SOURCE: ref.doc_id,
        PAYLOAD_TEXT: text,
        PAYLOAD_CHUNKER_ID: ref.chunker_id,
        PAYLOAD_DOC_SHA256: ref.doc_sha256,
        PAYLOAD_SPAN_START: ref.span[0],
        PAYLOAD_SPAN_END: ref.span[1],
        PAYLOAD_SECTION: ref.section,
        PAYLOAD_INDEX_IDENTITY: identity_digest,
    }


@dataclass(frozen=True)
class VerificationReport:
    collection: str
    identity_digest: str
    contract: Mapping[str, Any]
    observed: Mapping[str, Any]
    unreported: tuple[str, ...]
    points: int
    points_with_identity: int
    sampled: int
    sample_seed: int
    max_abs_vector_diff: float
    payload_mismatches: int

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["unreported"] = list(self.unreported)
        return data


@dataclass(frozen=True)
class ReplayReport:
    collection: str
    created: bool
    upserted: int
    verification: VerificationReport

    def as_dict(self) -> dict[str, Any]:
        return {"collection": self.collection, "created": self.created, "upserted": self.upserted,
                "verification": self.verification.as_dict()}


TextFor = Callable[[ChunkRef], str]


def verify_collection(
    client: Any,
    name: str,
    artifact: DenseIndexArtifact,
    text_for: TextFor | None = None,
    *,
    sample: int = DEFAULT_SAMPLE,
    seed: int = 20260924,
) -> VerificationReport:
    """Refuse (:class:`TopologyError`) unless *name* is exactly the replay of *artifact*.

    Checked: the collection exists; every reported config field equals the
    contract; the point count equals the artifact's rows; every point carries this
    artifact's identity (which is what refuses a collection built from another
    model revision or chunk set at the same dimension); and on a seeded sample of
    rows the stored vector equals the artifact's row within ``VECTOR_TOLERANCE``
    and the stored payload equals the row's C2 identity (and text, if given).
    """
    identity = artifact.identity
    contract = CollectionContract.for_identity(identity)
    if name not in _existing(client):
        raise TopologyError(f"collection {name!r} does not exist")
    observed = observed_config(client, name)
    mismatches, unreported = compare_config(contract, observed)
    problems = list(mismatches)
    points = _count(client, name)
    with_identity = _count(client, name, identity=identity.digest)
    if points != artifact.n_rows:
        problems.append(f"{points} points, the artifact has {artifact.n_rows} rows")
    if with_identity != points:
        problems.append(
            f"{points - with_identity} of {points} points do not carry identity {identity.short}: the "
            "collection mixes, or is, another embedding space or chunk set"
        )
    rows = sorted(random.Random(seed).sample(range(artifact.n_rows), min(sample, artifact.n_rows)))
    ids = point_ids(artifact.refs)
    records = {r.id: r for r in client.retrieve(name, ids=[ids[i] for i in rows], with_payload=True, with_vectors=True)}
    worst, payload_bad = 0.0, 0
    for row in rows:
        record = records.get(ids[row])
        if record is None:
            problems.append(f"row {row} ({artifact.refs[row].chunk_id[:15]}…) is missing")
            continue
        stored = np.asarray(record.vector, dtype=np.float32)
        if stored.shape != artifact.vectors[row].shape:
            problems.append(f"row {row}: stored vector has shape {stored.shape}")
            continue
        worst = max(worst, float(np.max(np.abs(stored - artifact.vectors[row]))))
        expected = payload_for(artifact.refs[row], text_for(artifact.refs[row]) if text_for else "", identity.digest)
        stored_payload = dict(record.payload or {})
        if text_for is None:
            expected.pop(PAYLOAD_TEXT)
            stored_payload.pop(PAYLOAD_TEXT, None)
        payload_bad += stored_payload != expected
    if worst > VECTOR_TOLERANCE:
        problems.append(f"a sampled vector differs from its artifact row by {worst:.3g} (> {VECTOR_TOLERANCE})")
    if payload_bad:
        problems.append(f"{payload_bad} sampled payload(s) differ from the artifact's rows")
    if problems:
        raise TopologyError(f"{name!r} is not the replay of {identity.short}: " + "; ".join(problems))
    return VerificationReport(
        collection=name, identity_digest=identity.digest, contract=contract.as_dict(), observed=observed,
        unreported=tuple(unreported), points=points, points_with_identity=with_identity, sampled=len(rows),
        sample_seed=seed, max_abs_vector_diff=worst, payload_mismatches=payload_bad,
    )


def replay(
    artifact: DenseIndexArtifact,
    client: Any,
    name: str,
    text_for: TextFor,
    *,
    served: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    sample: int = DEFAULT_SAMPLE,
) -> ReplayReport:
    """Make *name* the verified replay of *artifact*. Idempotent; never touches another collection.

    A collection that already verifies is left untouched (``upserted == 0``). Any
    other existing collection is accepted only if its config matches the contract
    and every point already in it carries this identity (an interrupted replay is
    resumed); a foreign collection is refused before any write.
    """
    identity = artifact.identity
    require_candidate_name(name, identity, served=served)
    contract = CollectionContract.for_identity(identity)
    created = name not in _existing(client)
    if created:
        create_collection(client, name, contract)
    else:
        try:
            # Already the verified replay: write nothing. Re-upserting identical
            # points would still create new point versions and send the HNSW index
            # back through optimisation, so "no-op" must mean no writes.
            report = verify_collection(client, name, artifact, text_for, sample=sample)
            return ReplayReport(collection=name, created=False, upserted=0, verification=report)
        except TopologyError:
            pass  # incomplete (an interrupted replay) or foreign: checked below
        mismatches, _ = compare_config(contract, observed_config(client, name))
        foreign = _count(client, name) - _count(client, name, identity=identity.digest)
        if mismatches or foreign:
            raise TopologyError(
                f"{name!r} exists and is not this artifact's collection "
                f"(config mismatches {mismatches}, {foreign} foreign point(s)); refusing to write into it"
            )
    from qdrant_client import models

    ids = point_ids(artifact.refs)
    upserted = 0
    for start in range(0, artifact.n_rows, batch_size):
        stop = min(start + batch_size, artifact.n_rows)
        client.upsert(
            collection_name=name,
            wait=True,
            points=[
                models.PointStruct(
                    id=ids[row],
                    vector=artifact.vectors[row].tolist(),
                    payload=payload_for(artifact.refs[row], text_for(artifact.refs[row]), identity.digest),
                )
                for row in range(start, stop)
            ],
        )
        upserted += stop - start
    report = verify_collection(client, name, artifact, text_for, sample=sample)
    return ReplayReport(collection=name, created=created, upserted=upserted, verification=report)


# ---------------------------------------------------------------------------
# ANN against exact — the one backend-challenge measurement
# ---------------------------------------------------------------------------


def ann_recall_against_exact(
    client: Any,
    name: str,
    artifact: DenseIndexArtifact,
    query_vectors: Sequence[np.ndarray],
    *,
    ks: Sequence[int] = (10, 50),
    hnsw_ef: int | None = None,
) -> dict[str, Any]:
    """Mean recall@k of the collection's (HNSW) search against exact cosine over the artifact."""
    from qdrant_client import models

    ids = point_ids(artifact.refs)
    top = max(ks)
    recalls: dict[int, list[float]] = {k: [] for k in ks}
    params = None if hnsw_ef is None else models.SearchParams(hnsw_ef=hnsw_ef)
    for vector in query_vectors:
        exact = [ids[row] for row, _ in artifact.exact_top_k(vector, top)]
        hits = client.query_points(name, query=np.asarray(vector, dtype=np.float32).tolist(), limit=top,
                                   search_params=params, with_payload=False).points
        found = [h.id for h in hits]
        for k in ks:
            recalls[k].append(len(set(found[:k]) & set(exact[:k])) / k)
    return {
        "queries": len(query_vectors),
        "hnsw_ef": hnsw_ef,
        **{f"recall_at_{k}": {"mean": float(np.mean(v)), "min": float(np.min(v)),
                              "queries_below_1": int(sum(x < 1.0 for x in v))} for k, v in recalls.items()},
    }


# ---------------------------------------------------------------------------
# auditing an existing collection (read-only)
# ---------------------------------------------------------------------------


def _normalise_source(value: str) -> str:
    return value.split(":", 1)[1] if value.lower().startswith("pmc:") else value


def audit_collection(
    client: Any,
    name: str,
    *,
    admitted_doc_ids: Iterable[str],
    declared: Mapping[str, Any],
    page: int = 5000,
) -> dict[str, Any]:
    """Read-only census of a collection against what its manifest declares. No vectors fetched."""
    admitted = set(admitted_doc_ids)
    keys: Counter[str] = Counter()
    docs: Counter[str] = Counter()
    c2 = 0
    points = 0
    offset = None
    while True:
        batch, offset = client.scroll(name, limit=page, offset=offset, with_payload=True, with_vectors=False)
        for point in batch:
            payload = point.payload or {}
            keys.update(k for k in payload if k != PAYLOAD_TEXT)
            doc = str(payload.get(PAYLOAD_DOC_ID) or payload.get(PAYLOAD_SOURCE) or "")
            docs[_normalise_source(doc)] += 1
            c2 += is_chunk_id(payload.get(PAYLOAD_CHUNK_ID))
            points += 1
        if offset is None:
            break
    in_corpus = {d for d in docs if d in admitted}
    observed = observed_config(client, name)
    findings = []
    if c2 < points:
        findings.append(f"{points - c2} of {points} points carry no C2 chunk id; the manifest declares "
                        f"chunker {declared.get('chunker_id')!r}, whose ids are all C2")
    if set(docs) - admitted:
        findings.append(f"{len(set(docs) - admitted)} of {len(docs)} distinct documents are not in the "
                        f"pinned corpus ({declared.get('corpus_revision', '')[:12]}); "
                        f"{sum(n for d, n in docs.items() if d not in admitted)} points")
    if admitted - in_corpus:
        findings.append(f"{len(admitted - in_corpus)} of {len(admitted)} admitted corpus documents are absent")
    return {
        "collection": name,
        "declared": dict(declared),
        "observed_config": observed,
        "points": points,
        "payload_key_coverage": {k: round(n / points, 6) for k, n in sorted(keys.items())} if points else {},
        "c2_chunk_id_points": c2,
        "distinct_documents": len(docs),
        "documents_in_pinned_corpus": len(in_corpus),
        "points_in_pinned_corpus": sum(n for d, n in docs.items() if d in admitted),
        "admitted_documents_absent": len(admitted - in_corpus),
        "top_documents_by_points": docs.most_common(10),
        "matches_declared_identity": not findings,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# the hybrid collection (P2-12, Wave 7): dense artifact + native sparse vectors
# ---------------------------------------------------------------------------
#
# The promoted fusion is Qdrant-native DBSF over a dense and a native-sparse prefetch, so the
# served collection holds BOTH vectors of every point. It is still a replay of accepted
# artifacts - the dense-index artifact and the sparse derivation of mao.rag.hybrid_index -
# under a declared contract, written only by this module, never under the served name.

HYBRID_CONTRACT_VERSION = "mao.rag.vector_topology.hybrid/1.0.0"
HYBRID_SEPARATOR = "__hx_"
#: Qdrant stores sparse values as float32; a derived float64 weight round-trips within this.
SPARSE_TOLERANCE = 1e-5


@dataclass(frozen=True)
class HybridCollectionContract:
    """The declared collection for one (dense artifact, sparse derivation) pair."""

    hybrid_identity: str
    dense_identity: str
    dimension: int
    distance: str = "Cosine"
    datatype: str = DTYPE
    sparse_modifier: str = "idf"
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100
    full_scan_threshold: int = 10000
    on_disk_payload: bool = True
    shard_number: int = 1
    replication_factor: int = 1
    payload_fields: tuple[str, ...] = HYBRID_PAYLOAD_FIELDS
    payload_indexes: Mapping[str, str] = field(default_factory=lambda: {
        PAYLOAD_DOC_ID: "keyword", PAYLOAD_INDEX_IDENTITY: "keyword", PAYLOAD_HYBRID_IDENTITY: "keyword"})
    contract_version: str = HYBRID_CONTRACT_VERSION

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["payload_fields"] = list(self.payload_fields)
        data["payload_indexes"] = dict(self.payload_indexes)
        return data


def hybrid_collection_name(hybrid_identity_digest: str, *, base: str | None = None) -> str:
    """``<qualified base>__hx_<hybrid identity[:12]>`` - the only hybrid names this module writes."""
    qualified = collection_name(QDRANT) if base is None else base
    return f"{qualified}{HYBRID_SEPARATOR}{hybrid_identity_digest[:12]}"


def require_hybrid_name(name: str, hybrid_identity_digest: str, *, served: str | None = None) -> None:
    served_name = collection_name(QDRANT) if served is None else served
    if name == served_name or not name.endswith(f"{HYBRID_SEPARATOR}{hybrid_identity_digest[:12]}"):
        raise TopologyError(
            f"refusing to write {name!r}: a hybrid replay writes only '<base>{HYBRID_SEPARATOR}"
            f"{hybrid_identity_digest[:12]}', never the served collection ({served_name!r})"
        )


def observed_hybrid_config(client: Any, name: str) -> dict[str, Any]:
    info = client.get_collection(name)
    params = info.config.params
    vectors = params.vectors if isinstance(params.vectors, Mapping) else {}
    dense = vectors.get(DENSE_VECTOR)
    sparse = (params.sparse_vectors or {}).get(SPARSE_VECTOR)
    hnsw = info.config.hnsw_config
    return {
        "vector_names": sorted(vectors),
        "sparse_names": sorted(params.sparse_vectors or {}),
        "vector_size": getattr(dense, "size", None),
        "distance": _enum_value(getattr(dense, "distance", None)),
        "datatype": _enum_value(getattr(dense, "datatype", None)),
        "sparse_modifier": _enum_value(getattr(sparse, "modifier", None)),
        "hnsw_m": getattr(hnsw, "m", None),
        "hnsw_ef_construct": getattr(hnsw, "ef_construct", None),
        "full_scan_threshold": getattr(hnsw, "full_scan_threshold", None),
        "quantization": None if info.config.quantization_config is None else type(info.config.quantization_config).__name__,
        "on_disk_payload": params.on_disk_payload,
        "shard_number": params.shard_number,
        "replication_factor": params.replication_factor,
        "points": info.points_count,
    }


def compare_hybrid_config(contract: HybridCollectionContract, observed: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    expected = {
        "vector_names": [DENSE_VECTOR], "sparse_names": [SPARSE_VECTOR], "vector_size": contract.dimension,
        "distance": contract.distance, "datatype": contract.datatype, "sparse_modifier": contract.sparse_modifier,
        "hnsw_m": contract.hnsw_m, "hnsw_ef_construct": contract.hnsw_ef_construct,
        "full_scan_threshold": contract.full_scan_threshold, "quantization": None,
        "on_disk_payload": contract.on_disk_payload, "shard_number": contract.shard_number,
        "replication_factor": contract.replication_factor,
    }
    mismatches: list[str] = []
    unreported: list[str] = []
    for key, value in expected.items():
        actual = observed.get(key)
        if actual is None and key in _MAY_BE_UNREPORTED:
            if value != _DEFAULTS_WHEN_UNREPORTED.get(key, object()):
                unreported.append(key)
            continue
        if actual != value:
            mismatches.append(f"{key}: expected {value!r}, collection reports {actual!r}")
    return mismatches, unreported


def create_hybrid_collection(client: Any, name: str, contract: HybridCollectionContract) -> None:
    from qdrant_client import models

    client.create_collection(
        collection_name=name,
        vectors_config={DENSE_VECTOR: models.VectorParams(size=contract.dimension, distance=models.Distance.COSINE,
                                                          datatype=models.Datatype.FLOAT32)},
        sparse_vectors_config={SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        hnsw_config=models.HnswConfigDiff(m=contract.hnsw_m, ef_construct=contract.hnsw_ef_construct,
                                          full_scan_threshold=contract.full_scan_threshold),
        on_disk_payload=contract.on_disk_payload,
        shard_number=contract.shard_number,
        replication_factor=contract.replication_factor,
    )
    for key in contract.payload_indexes:
        client.create_payload_index(name, key, models.PayloadSchemaType.KEYWORD)


def hybrid_payload_for(ref: ChunkRef, text: str, row: int, dense_identity: str, hybrid_identity: str) -> dict[str, Any]:
    return {**payload_for(ref, text, dense_identity), PAYLOAD_ROW: row, PAYLOAD_HYBRID_IDENTITY: hybrid_identity}


def _count_hybrid(client: Any, name: str, hybrid_identity: str) -> int:
    from qdrant_client import models

    flt = models.Filter(must=[models.FieldCondition(key=PAYLOAD_HYBRID_IDENTITY,
                                                    match=models.MatchValue(value=hybrid_identity))])
    return int(client.count(name, count_filter=flt, exact=True).count)


def verify_hybrid_collection(
    client: Any,
    name: str,
    artifact: DenseIndexArtifact,
    hybrid_identity: str,
    sparse_vectors: Sequence[Any],
    text_for: TextFor,
    *,
    sample: int = DEFAULT_SAMPLE,
    seed: int = 20260925,
) -> dict[str, Any]:
    """Refuse unless *name* is exactly the hybrid replay: config, count, identity, dense+sparse+payload on a sample."""
    identity = artifact.identity
    contract = HybridCollectionContract(hybrid_identity=hybrid_identity, dense_identity=identity.digest,
                                        dimension=identity.embedding.dimension)
    if name not in _existing(client):
        raise TopologyError(f"collection {name!r} does not exist")
    if len(sparse_vectors) != artifact.n_rows:
        raise TopologyError(f"{len(sparse_vectors)} sparse vectors for {artifact.n_rows} artifact rows")
    observed = observed_hybrid_config(client, name)
    mismatches, unreported = compare_hybrid_config(contract, observed)
    problems = list(mismatches)
    points = _count(client, name)
    with_identity = _count_hybrid(client, name, hybrid_identity)
    if points != artifact.n_rows:
        problems.append(f"{points} points, the artifact has {artifact.n_rows} rows")
    if with_identity != points:
        problems.append(f"{points - with_identity} of {points} points do not carry hybrid identity {hybrid_identity[:12]}")
    rows = sorted(random.Random(seed).sample(range(artifact.n_rows), min(sample, artifact.n_rows)))
    ids = point_ids(artifact.refs)
    records = {r.id: r for r in client.retrieve(name, ids=[ids[i] for i in rows], with_payload=True, with_vectors=True)}
    worst_dense, worst_sparse, payload_bad = 0.0, 0.0, 0
    for row in rows:
        record = records.get(ids[row])
        if record is None:
            problems.append(f"row {row} is missing")
            continue
        vectors = record.vector if isinstance(record.vector, Mapping) else {}
        dense = np.asarray(vectors.get(DENSE_VECTOR, []), dtype=np.float32)
        if dense.shape != artifact.vectors[row].shape:
            problems.append(f"row {row}: stored dense vector has shape {dense.shape}")
            continue
        worst_dense = max(worst_dense, float(np.max(np.abs(dense - artifact.vectors[row]))))
        stored_sparse = vectors.get(SPARSE_VECTOR)
        expected_sparse = sparse_vectors[row]
        if stored_sparse is None or tuple(stored_sparse.indices) != tuple(expected_sparse.indices):
            problems.append(f"row {row}: stored sparse indices differ from the derivation")
            continue
        if expected_sparse.values:
            worst_sparse = max(worst_sparse, max(abs(a - b) for a, b in zip(stored_sparse.values,
                                                                             expected_sparse.values, strict=True)))
        expected = hybrid_payload_for(artifact.refs[row], text_for(artifact.refs[row]), row, identity.digest,
                                      hybrid_identity)
        payload_bad += dict(record.payload or {}) != expected
    if worst_dense > VECTOR_TOLERANCE:
        problems.append(f"a sampled dense vector differs from its artifact row by {worst_dense:.3g}")
    if worst_sparse > SPARSE_TOLERANCE:
        problems.append(f"a sampled sparse value differs from its derivation by {worst_sparse:.3g}")
    if payload_bad:
        problems.append(f"{payload_bad} sampled payload(s) differ from the artifact's rows")
    if problems:
        raise TopologyError(f"{name!r} is not the hybrid replay {hybrid_identity[:12]}: " + "; ".join(problems))
    return {
        "collection": name, "contract": contract.as_dict(), "observed": observed, "unreported": unreported,
        "points": points, "points_with_hybrid_identity": with_identity, "sampled": len(rows), "sample_seed": seed,
        "max_abs_dense_diff": worst_dense, "max_abs_sparse_diff": worst_sparse, "payload_mismatches": payload_bad,
    }


def replay_hybrid(
    artifact: DenseIndexArtifact,
    hybrid_identity: str,
    sparse_vectors: Sequence[Any],
    client: Any,
    name: str,
    text_for: TextFor,
    *,
    served: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    sample: int = DEFAULT_SAMPLE,
) -> dict[str, Any]:
    """Make *name* the verified hybrid replay. Idempotent; refuses a foreign collection before any write."""
    from qdrant_client import models

    require_hybrid_name(name, hybrid_identity, served=served)
    identity = artifact.identity
    contract = HybridCollectionContract(hybrid_identity=hybrid_identity, dense_identity=identity.digest,
                                        dimension=identity.embedding.dimension)
    created = name not in _existing(client)
    if created:
        create_hybrid_collection(client, name, contract)
    else:
        try:
            report = verify_hybrid_collection(client, name, artifact, hybrid_identity, sparse_vectors, text_for,
                                              sample=sample)
            return {"collection": name, "created": False, "upserted": 0, "verification": report}
        except TopologyError:
            pass
        mismatches, _ = compare_hybrid_config(contract, observed_hybrid_config(client, name))
        foreign = _count(client, name) - _count_hybrid(client, name, hybrid_identity)
        if mismatches or foreign:
            raise TopologyError(f"{name!r} exists and is not this hybrid replay ({mismatches}, {foreign} foreign "
                                "point(s)); refusing to write into it")
    ids = point_ids(artifact.refs)
    upserted = 0
    for start in range(0, artifact.n_rows, batch_size):
        stop = min(start + batch_size, artifact.n_rows)
        client.upsert(collection_name=name, wait=True, points=[
            models.PointStruct(
                id=ids[row],
                vector={DENSE_VECTOR: artifact.vectors[row].tolist(),
                        SPARSE_VECTOR: models.SparseVector(indices=list(sparse_vectors[row].indices),
                                                           values=list(sparse_vectors[row].values))},
                payload=hybrid_payload_for(artifact.refs[row], text_for(artifact.refs[row]), row, identity.digest,
                                           hybrid_identity),
            )
            for row in range(start, stop)
        ])
        upserted += stop - start
    report = verify_hybrid_collection(client, name, artifact, hybrid_identity, sparse_vectors, text_for, sample=sample)
    return {"collection": name, "created": created, "upserted": upserted, "verification": report}


# ---------------------------------------------------------------------------
# the alias - the promotion switch
# ---------------------------------------------------------------------------


def alias_target(client: Any, alias: str) -> str | None:
    """The collection *alias* points to on the cluster, or ``None``."""
    for description in client.get_aliases().aliases:
        if description.alias_name == alias:
            return str(description.collection_name)
    return None


def point_alias(client: Any, alias: str, collection: str, *, served: str | None = None) -> str | None:
    """Atomically (re)point *alias* at *collection*; returns the previous target.

    Refuses an alias that would shadow a real collection name (Qdrant shares one namespace)
    and a target that is the served legacy collection or not an identity-addressed replay.
    The CALLER verifies the target first; this only switches.
    """
    from qdrant_client import models

    served_name = collection_name(QDRANT) if served is None else served
    existing = _existing(client)
    if alias in existing:
        raise TopologyError(f"{alias!r} is a collection; an alias of that name would shadow it")
    if collection not in existing:
        raise TopologyError(f"{collection!r} does not exist")
    if collection == served_name or not (HYBRID_SEPARATOR in collection or IDENTITY_SEPARATOR in collection):
        raise TopologyError(f"{collection!r} is not an identity-addressed replay; the alias only points at one")
    previous = alias_target(client, alias)
    operations: list[Any] = []
    if previous is not None:
        operations.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    operations.append(models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=collection,
                                                                                   alias_name=alias)))
    client.update_collection_aliases(change_aliases_operations=operations)
    if alias_target(client, alias) != collection:
        raise TopologyError(f"alias {alias!r} does not resolve to {collection!r} after the switch")
    return previous


__all__ = [
    "CONTRACT_VERSION",
    "DENSE_VECTOR",
    "HYBRID_CONTRACT_VERSION",
    "HYBRID_SEPARATOR",
    "HybridCollectionContract",
    "SPARSE_VECTOR",
    "alias_target",
    "compare_hybrid_config",
    "hybrid_collection_name",
    "observed_hybrid_config",
    "point_alias",
    "replay_hybrid",
    "require_hybrid_name",
    "verify_hybrid_collection",
    "IDENTITY_SEPARATOR",
    "PAYLOAD_FIELDS",
    "CollectionContract",
    "ReplayReport",
    "TopologyError",
    "VerificationReport",
    "ann_recall_against_exact",
    "audit_collection",
    "candidate_collection_name",
    "compare_config",
    "create_collection",
    "observed_config",
    "local_qdrant_client",
    "payload_for",
    "point_ids",
    "replay",
    "require_candidate_name",
    "verify_collection",
]
