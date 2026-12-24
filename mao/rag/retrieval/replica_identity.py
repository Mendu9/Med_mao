"""What makes a local store THE promoted package: the content digest and the identity checks (D-03 HA).

The replica may serve only what its digest binds (owner rule c). The digest binds all twelve payload
keys a replay writes, the dense vector and the sparse vector, and ``replica_search`` serves exactly
those payload keys; ``tests/rag/test_replica_identity.py`` holds the two sets equal.

``EXPECTED_CONTENT_DIGEST`` is None until the owner pins the digest of a replica whose top-10 lists
were shown to match the cloud's (``scripts/check_replica_equivalence.py``). **None means no replica
may serve**: tier 2 is inert by construction.
"""
from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mao.core.config import cfg
from mao.rag.embedder import pinned_model_revision
from mao.rag.hybrid_index import DENSE_VECTOR, PAYLOAD_ROW, SPARSE_VECTOR
from mao.rag.payload_fields import (
    DENSE_DATATYPE_MAY_BE_UNREPORTED,
    DENSE_DATATYPE_WHEN_UNREPORTED,
    HYBRID_PAYLOAD_FIELDS,
)
from mao.rag.retrieval import hybrid
from mao.rag.retrieval_package import RetrievalPackage, RetrievalPackageError
from mao.rag.vector_store import PAYLOAD_CHUNK_ID

#: The pin (owner, after gate 3). None: no replica may serve.
EXPECTED_CONTENT_DIGEST: str | None = None
#: The promoted package's points: 584 whole documents, 768 dimensions.
EXPECTED_POINTS = 584
EXPECTED_DIMENSION = 768

IDENTITY_FILE = "replica_identity.json"
IDENTITY_SCHEMA = "mao.rag.retrieval_replica/2.0.0"

#: Hashed INTO the digest as its first line, so a pin made under an earlier spec never matches.
CONTENT_DIGEST_VERSION = "3.0.0"
#: Payload keys first, then the two vectors, in the order of each per-point line.
CONTENT_DIGEST_FIELDS: tuple[str, ...] = (*HYBRID_PAYLOAD_FIELDS, DENSE_VECTOR, SPARSE_VECTOR)
#: The payload keys a served chunk may carry: exactly the bound ones.
SERVED_PAYLOAD_FIELDS: tuple[str, ...] = tuple(f for f in CONTENT_DIGEST_FIELDS
                                               if f not in (DENSE_VECTOR, SPARSE_VECTOR))
_VERBATIM = frozenset({PAYLOAD_CHUNK_ID, PAYLOAD_ROW})
CONTENT_DIGEST_SPEC = (
    f"mao.rag.retrieval_replica.content_digest/{CONTENT_DIGEST_VERSION}: sha256 over the version line and the "
    f"sorted per-point lines '{'|'.join(CONTENT_DIGEST_FIELDS)}'; {', '.join(sorted(_VERBATIM))} verbatim; other "
    f"payload values sha256 of their JSON; {DENSE_VECTOR} sha256 of its little-endian float32 bytes; "
    f"{SPARSE_VECTOR} sha256 of '<index>:<little-endian float32>' sorted by index"
)


class ReplicaRefused(RetrievalPackageError):
    """The replica may not serve. The message is a closed reason token: no content, no path."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dense_digest(vector: Any) -> str:
    values = [float(x) for x in vector]
    return _sha(struct.pack(f"<{len(values)}f", *values))


def _sparse_digest(vector: Any) -> str:
    pairs = sorted(zip(vector.indices, vector.values, strict=True))
    return _sha(b"".join(f"{int(i)}:".encode("ascii") + struct.pack("<f", float(v)) for i, v in pairs))


def _content_line(point: Any) -> str:
    payload = point.payload or {}
    vectors = point.vector if isinstance(point.vector, Mapping) else {}
    if set(payload) != set(SERVED_PAYLOAD_FIELDS):
        raise ReplicaRefused("check 9: payload keys")
    parts: list[str] = []
    for name in SERVED_PAYLOAD_FIELDS:
        if name in _VERBATIM:
            value = str(payload[name])
            if "|" in value or "\n" in value:
                raise ReplicaRefused("check 9: payload value")
            parts.append(value)
        else:
            parts.append(_sha(json.dumps(payload[name], ensure_ascii=False, sort_keys=True).encode("utf-8")))
    if vectors.get(DENSE_VECTOR) is None or vectors.get(SPARSE_VECTOR) is None:
        raise ReplicaRefused("check 9: vectors")
    parts += [_dense_digest(vectors[DENSE_VECTOR]), _sparse_digest(vectors[SPARSE_VECTOR])]
    return "|".join(parts)


def content_digest(client: Any, collection: str) -> str:
    """The digest of what the store actually holds (:data:`CONTENT_DIGEST_SPEC`). Read-only."""
    lines: list[str] = []
    offset: Any = None
    while True:
        points, offset = client.scroll(collection_name=collection, limit=256, offset=offset,
                                       with_payload=True, with_vectors=True)
        lines += [_content_line(p) for p in points]
        if offset is None:
            break
    return _sha("\n".join([CONTENT_DIGEST_VERSION, *sorted(lines)]).encode("utf-8"))


def read_identity(root: Path) -> dict[str, Any]:
    """The identity the build recorded. A claim, checked against the package and the store."""
    body = json.loads((root / IDENTITY_FILE).read_text(encoding="utf-8"))
    if not isinstance(body, dict) or body.get("schema") != IDENTITY_SCHEMA:
        raise ReplicaRefused("check 2: identity schema")
    return body


def _value(value: Any) -> Any:
    return getattr(value, "value", value)


def _check_topology(info: Any, package: RetrievalPackage) -> None:
    params = info.config.params
    vectors = params.vectors if isinstance(params.vectors, Mapping) else {}
    dense = vectors.get(DENSE_VECTOR)
    if set(vectors) != {DENSE_VECTOR} or dense is None or dense.size != EXPECTED_DIMENSION \
            or _value(dense.distance) != "Cosine" or package.dense_search.mode != "exact":
        raise ReplicaRefused("check 5: dense")
    datatype = _value(getattr(dense, "datatype", None))
    if datatype is None:
        if not DENSE_DATATYPE_MAY_BE_UNREPORTED:
            raise ReplicaRefused("check 5: datatype")
    elif str(datatype).lower() != DENSE_DATATYPE_WHEN_UNREPORTED:
        raise ReplicaRefused("check 5: datatype")
    sparse = params.sparse_vectors or {}
    if set(sparse) != {SPARSE_VECTOR} or _value(sparse[SPARSE_VECTOR].modifier) != "idf":
        raise ReplicaRefused("check 6: sparse")
    # Local mode reports nothing here for the package's own configuration; anything it does report
    # is a difference. Gate 3's list comparison is the evidence for the unreportable remainder.
    if info.config.quantization_config is not None or getattr(dense, "quantization_config", None) is not None \
            or getattr(dense, "multivector_config", None) is not None or getattr(dense, "on_disk", None):
        raise ReplicaRefused("check 7: quantization or on-disk")


def _check_this_process(package: RetrievalPackage) -> None:
    """Check 8: the query this process would send is the package's: its vocabulary and its encoder."""
    hybrid._package_vocabulary(package)  # derives, or raises unless it hashes to the package's
    dense = package.components["dense"]
    revision = pinned_model_revision()
    if revision is None or revision != dense["model_revision"] or cfg.embed_model != dense["model_id"]:
        raise ReplicaRefused("check 8: embedder")


def verify_replica(client: Any, package: RetrievalPackage, identity: Mapping[str, Any], *,
                   require_pinned_digest: bool = True) -> str:
    """The store's content digest, if the open *client* IS the promoted package; else :class:`ReplicaRefused`.

    ``require_pinned_digest=False`` is for the equivalence gate only (it produces the pin); nothing
    under ``mao/`` passes it. It waives "a pin must exist", never a pin that exists and differs.
    """
    if require_pinned_digest and EXPECTED_CONTENT_DIGEST is None:
        raise ReplicaRefused("check 0: no digest is pinned")
    if identity.get("package_digest") != package.digest:
        raise ReplicaRefused("check 2: package digest")
    if identity.get("collection") != package.collection:
        raise ReplicaRefused("check 3: collection")
    info = client.get_collection(package.collection)
    if info.points_count != EXPECTED_POINTS:
        raise ReplicaRefused("check 4: points")
    _check_topology(info, package)
    _check_this_process(package)
    observed = content_digest(client, package.collection)
    if EXPECTED_CONTENT_DIGEST is not None and observed != EXPECTED_CONTENT_DIGEST:
        raise ReplicaRefused("check 9: content digest")
    return observed


__all__ = ["CONTENT_DIGEST_FIELDS", "CONTENT_DIGEST_SPEC", "IDENTITY_FILE", "IDENTITY_SCHEMA", "ReplicaRefused",
           "SERVED_PAYLOAD_FIELDS", "content_digest", "read_identity", "verify_replica"]
