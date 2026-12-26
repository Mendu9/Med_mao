"""
mao/rag/vector_store.py
-----------------------
The one vector write path, and the one place read and write agree on a target.

Why this module exists (audit blocker B4)
-----------------------------------------
Before W3.4 the write path and the read path were different databases. All three
ingestion modules opened their own ``chromadb.HttpClient`` and carried their own
copy of an upsert, while ``cfg.vector_backend`` defaults to ``"qdrant"`` and the
read leg in :mod:`mao.rag.retrieval.dense` honours it. A benchmark run against
Qdrant and an ingestion run against Chroma measured two different corpora while
appearing to measure one, and nothing detected it.

The standing ruling (R-5) is that **ingestion writes the CONFIGURED backend
directly**. The Chroma->Qdrant bridge, :mod:`mao.data.mirror_to_qdrant`, is
retained as an explicitly-invoked one-way migration for pre-existing Chroma
data. It is not a synchronisation step and it is not on the steady-state path.
Automating it would keep two databases and add a step to keep them equal;
writing the configured backend removes the second database from the invariant.

What is declared here, and why each piece is here rather than at a call site
---------------------------------------------------------------------------
* :func:`resolve_backend` — **the only reading of ``cfg.vector_backend`` on the
  evidence-corpus path.** The dense read leg, the graph read leg, the health
  probe and every writer call it, so they cannot be configured apart. It refuses
  an unrecognised value instead of falling through to Chroma: a
  ``VECTOR_BACKEND`` typo that silently selects the local fallback is precisely
  how B4 stayed invisible. (``mao.memory.mem0_handler`` reads the setting too,
  for the ``mao_memory`` collection — a different store for a different purpose,
  recorded in the census in ``tests/rag/test_one_vector_write_path.py`` rather
  than folded in here.)
* :func:`collection_name` — **the only mapping from backend to collection.**
  Every call site that names a collection goes through it. The per-worktree
  suffix of audit §7.1 is applied one layer below, to the ``cfg`` fields this
  function selects between (:mod:`mao.core.workspace`,
  :mod:`mao.core.config`), so it reaches this path and every other reader of a
  collection name without either of them having to remember it.
* :func:`payload_for` and the ``PAYLOAD_*`` constants — **the read/write join
  contract.** A read and a write that disagree about the payload key for
  ``chunk_id`` would re-create B4 one level down, so the keys are named once and
  :mod:`mao.rag.retrieval.dense` reads the same names this module writes.
* :class:`VectorWriter` and its two implementations — provider-specific code
  behind one interface, per ``00_RULES.md`` Engineering Rules.

The chunk id is the join key for every later benchmark, so a record with no
explicit ``chunk_id`` or no resolvable ``doc_id`` is refused rather than
written. The incumbent read path tolerates a missing ``chunk_id`` by falling
back to the store's own point id; that tolerance stays, for data written before
this module existed, but nothing new is written without one.

Scope note: this declares the payload contract. Adopting C2 *ids*
(:func:`mao.rag.contracts.chunk_id_for`) in the chunker is Wave 4 and is
deliberately not done here — ``chunk_id`` is carried through as whatever the
producer minted.

Failure policy
--------------
A malformed record and an unreachable store are different things and are
handled differently on purpose:

* A record missing ``chunk_id``, ``doc_id``/``source`` or ``text`` raises
  :class:`VectorStoreError`. That is a bug in the caller, and silently dropping
  the chunk would be exactly the invisible divergence B4 is about.
* A transport failure is logged and the run continues with the next batch,
  which is what the three ingestion modules did before and what keeps a long
  ingestion from losing everything to one flaky call. The returned count is the
  number of chunks actually written, so a caller can see the shortfall.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from mao.core.config import cfg

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

#: The cloud store. ``cfg.vector_backend`` defaults to this.
QDRANT = "qdrant"
#: The local/offline fallback. Audit §3.4 keeps it; a configured fallback is not
#: a second write target, because only one of the two is ever written.
CHROMADB = "chromadb"

VECTOR_BACKENDS: frozenset[str] = frozenset({QDRANT, CHROMADB})

# ---------------------------------------------------------------------------
# The payload contract — the keys both sides agree on
# ---------------------------------------------------------------------------

#: The chunk id, as minted by the producer. The join key for every benchmark.
PAYLOAD_CHUNK_ID = "chunk_id"
#: The C1 document join key. Falls back to ``source`` when the producer does not
#: name it separately, which is the same chain :meth:`RetrievalResult.from_chunk_dict`
#: uses, so the two cannot disagree about what a document is.
PAYLOAD_DOC_ID = "doc_id"
#: Where the chunk came from — a filename, a topic, ``pubmed:<pmid>``.
PAYLOAD_SOURCE = "source"
#: The chunk text. Chroma stores it in ``documents``; Qdrant has no separate
#: document field, so it goes in the payload. Both read it back under this name.
PAYLOAD_TEXT = "text"

#: Every key the read leg in `mao.rag.retrieval.dense` addresses by name. A test
#: pins these to their literal spellings, because data already written uses them.
PAYLOAD_KEYS: tuple[str, ...] = (
    PAYLOAD_CHUNK_ID,
    PAYLOAD_DOC_ID,
    PAYLOAD_SOURCE,
    PAYLOAD_TEXT,
)

#: Wikipedia batched 64 at a time, PubMed batched per article, and the
#: Alzheimer's path went one at a time to bound embedder memory. 64 is the
#: default; a caller that needs the tighter bound passes ``batch_size=1``.
DEFAULT_BATCH_SIZE = 64


class VectorStoreError(RuntimeError):
    """The configured vector target is unusable, or a record cannot be written."""


class ProtectedTargetError(VectorStoreError):
    """W7-R9: a write that would land in a served or identity-addressed collection. Refused before any write."""


# ---------------------------------------------------------------------------
# W7-R9 - the served replay is not an ingestion target, whatever it is called
# ---------------------------------------------------------------------------
#
# The promoted package is served through the alias ``mao_retrieval`` from an identity-addressed
# replay (``mao_knowledge__hx_*``), written only by :mod:`mao.rag.vector_topology` and verified
# against its artifacts. Before W10 the ingestion write path refused none of that: it wrote
# whatever ``QDRANT_COLLECTION`` named, so ``QDRANT_COLLECTION=mao_retrieval`` would have written
# through the alias into the verified replay. The guard below resolves the target first and
# refuses, with a typed error and before any write, a name that is
#
# * an alias (Qdrant shares one namespace between aliases and collections), or the served alias
#   ``mao_retrieval`` in its plain or workspace-qualified spelling;
# * an identity-addressed replay (``__dx_`` / ``__hx_``);
# * the target of any alias - a collection something is served from.

#: The alias the promoted retrieval package is served through (``serving.alias`` in
#: ``manifests/retrieval_package.manifest.json``; a test pins the two together).
SERVED_ALIAS = "mao_retrieval"
#: P08B B1.11 (MAO-CORPUS-V2@0.1.0): the alias the corpus-v2 package is served to the slice through. A second
#: constant, not a set, so ``SERVED_ALIAS`` keeps naming the promoted (chat) package alone.
SLICE_V2_ALIAS = "mao_retrieval_v2"
#: The name markers of identity-addressed replays (``mao.rag.vector_topology``).
IDENTITY_ADDRESSED_MARKERS: tuple[str, ...] = ("__dx_", "__hx_")
#: The legacy incumbent (W7-R4), the full-rollback target; guarded only under MAO_LEGACY_READ_ONLY=1 (O3 option B).
LEGACY_COLLECTION = "mao_knowledge"


def protected_name_reason(name: str) -> str | None:
    """Why *name* may never be written by ingestion, judged on the name alone; ``None`` if it may."""
    from mao.core.workspace import qualify_collection

    if name in {SERVED_ALIAS, qualify_collection(SERVED_ALIAS)}:
        return f"{name!r} is the served alias of the promoted retrieval package"
    if name in {SLICE_V2_ALIAS, qualify_collection(SLICE_V2_ALIAS)}:
        return f"{name!r} is the served alias of the corpus-v2 retrieval package"
    if any(marker in name for marker in IDENTITY_ADDRESSED_MARKERS):
        return f"{name!r} is an identity-addressed replay, written only by mao.rag.vector_topology"
    # O3 option B (opt-in): the legacy incumbent is the full-rollback target. Frozen only when the operator sets
    # MAO_LEGACY_READ_ONLY=1 (after the verified snapshot); off by default, so it is NOT globally read-only.
    if os.getenv("MAO_LEGACY_READ_ONLY", "") == "1" and name in {LEGACY_COLLECTION, qualify_collection(LEGACY_COLLECTION)}:
        return f"{name!r} is the legacy incumbent and full-rollback target, read-only under MAO_LEGACY_READ_ONLY=1 (O3)"
    return None


def alias_map(client: Any) -> dict[str, str] | None:
    """``{alias: collection}`` on *client*'s cluster; ``None`` for a client with no alias listing.

    Every ``qdrant_client`` client lists aliases. A store double without ``get_aliases`` models a
    backend that has none, so there is nothing to resolve. A listing that FAILS raises: a target
    that cannot be resolved cannot be shown not to be served.
    """
    listing = getattr(client, "get_aliases", None)
    if listing is None:
        return None
    try:
        return {str(a.alias_name): str(a.collection_name) for a in listing().aliases}
    except Exception as exc:  # noqa: BLE001
        raise ProtectedTargetError(
            f"could not resolve aliases before writing ({type(exc).__name__}); refusing rather than "
            "risk writing a served collection"
        ) from exc


def protected_target_reason(client: Any, name: str) -> str | None:
    """Why *name* may not be written on *client*'s cluster (name AND alias resolution); ``None`` if it may."""
    reason = protected_name_reason(name)
    if reason is not None:
        return reason
    aliases = alias_map(client)
    if not aliases:
        return None
    if name in aliases:
        return f"{name!r} is an alias (of {aliases[name]!r}); a write would land in the collection it serves"
    if name in aliases.values():
        served_by = sorted(alias for alias, target in aliases.items() if target == name)
        return f"{name!r} is served through alias(es) {served_by}"
    return None


def require_writable_target(client: Any, name: str) -> str:
    """*name*, resolved and admitted as an ingestion write target; :class:`ProtectedTargetError` otherwise."""
    reason = protected_target_reason(client, name)
    if reason is not None:
        raise ProtectedTargetError(f"refusing to write {name!r}: {reason} (W7-R9)")
    return name


def refuse_protected_name(name: str) -> None:
    """The name-only form of :func:`require_writable_target`, for callers with no client (the API)."""
    reason = protected_name_reason(name)
    if reason is not None:
        raise ProtectedTargetError(f"refusing to write {name!r}: {reason} (W7-R9)")


@dataclass(frozen=True)
class BackendOverride:
    """A declaration that this write deliberately targets a NON-configured backend.

    W3.4/F1. The injectable ``writer=`` parameter on :func:`write_chunks` exists so
    tests can drive a store double, and it is the reason the tests in
    ``tests/rag/test_one_vector_write_path.py`` can round-trip a write into a read
    through one object. But a public writer class plus an injectable seam is also a
    way to re-create B4 exactly::

        write_chunks(chunks, writer=ChromaVectorWriter())   # under VECTOR_BACKEND=qdrant

    That construction needs no client construction and no reading of
    ``cfg.vector_backend``, so it passes every census and every round trip while
    ingestion writes Chroma and retrieval reads Qdrant — which is the whole defect.

    The seam is kept and the silence is removed: a writer whose backend disagrees
    with :func:`resolve_backend` is REFUSED unless the caller hands over one of
    these, and constructing one requires stating a reason, which is then logged at
    WARNING every time it takes effect. No ingestion path can reach this by
    accident: it is keyword-only, it is typed, and it cannot be spelled ``True``.
    """

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise VectorStoreError(
                "a backend override must state a reason; an unexplained override is "
                "indistinguishable from the B4 defect it is allowed to look like"
            )


# ---------------------------------------------------------------------------
# Target resolution — read and write both come through here
# ---------------------------------------------------------------------------


def resolve_backend(backend: str | None = None) -> str:
    """The configured (or explicitly named) vector backend, normalised.

    This is the single reading of ``cfg.vector_backend`` on the evidence-corpus
    path. The dense read leg calls it, the graph read leg calls it, the health
    probe calls it and the writers call it, so read and write cannot select
    different databases from one config.

    An unrecognised value raises rather than falling through to Chroma. The old
    dispatch was ``if cfg.vector_backend == "qdrant": ... else: chroma``, which
    turns ``VECTOR_BACKEND=qdrnat`` into a silent switch to the local store.
    """
    value = cfg.vector_backend if backend is None else backend
    normalised = (value or "").strip().lower()
    if normalised not in VECTOR_BACKENDS:
        raise VectorStoreError(
            f"vector_backend {value!r} is not one of {sorted(VECTOR_BACKENDS)}. "
            "Falling back to the local store on an unrecognised value is how a "
            "read and a write come to address different databases (B4)."
        )
    return normalised


def collection_name(backend: str | None = None) -> str:
    """The collection the given (or configured) backend reads and writes.

    The only mapping from backend to collection name. The per-worktree suffix of
    audit §7.1 is NOT applied here: it is applied once, by
    :func:`mao.core.workspace.qualify_collection`, to the two ``cfg`` fields this
    function selects between — see :mod:`mao.core.config`. Both names arrive here
    already qualified, so this function stays a pure selection and every other
    reader of ``cfg.*_collection`` (the health probe, the mirror, the eval
    audit) is isolated by the same act.
    """
    chosen = resolve_backend(backend)
    if chosen == QDRANT:
        return cfg.qdrant_collection
    return cfg.chroma_collection


@dataclass(frozen=True)
class VectorTarget:
    """Which database, which collection, which endpoint — as one printable thing.

    Ingestion logs it before it writes and the dense leg logs it when it opens a
    client, so "which corpus did this run touch?" is answerable from a log
    rather than from reading two modules and an ``.env``.
    """

    backend: str
    collection: str
    endpoint: str

    def __str__(self) -> str:
        return f"{self.backend}:{self.collection} @ {self.endpoint}"


def describe_target(backend: str | None = None) -> VectorTarget:
    """The resolved write/read target for the given (or configured) backend."""
    chosen = resolve_backend(backend)
    if chosen == QDRANT:
        return VectorTarget(QDRANT, collection_name(QDRANT), cfg.qdrant_url or "<unconfigured>")
    return VectorTarget(CHROMADB, collection_name(CHROMADB), f"{cfg.chroma_host}:{cfg.chroma_port}")


# ---------------------------------------------------------------------------
# Records — one shape, both backends
# ---------------------------------------------------------------------------


def _coerce_metadata_value(value: Any) -> str | int | float | bool | None:
    """Chroma metadata must be ``str``/``int``/``float``/``bool``; Qdrant is laxer.

    One coercion is applied for both so the two stores hold the same values.
    ``None`` is dropped rather than stringified: Chroma rejects it, and
    ``"None"`` is a value the read side cannot tell from a real string.
    """
    if value is None:
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _require_text(chunk: Mapping[str, Any]) -> str:
    text = chunk.get(PAYLOAD_TEXT)
    if not isinstance(text, str) or not text.strip():
        raise VectorStoreError(
            f"chunk {chunk.get(PAYLOAD_CHUNK_ID)!r} has no usable {PAYLOAD_TEXT!r}; "
            "an empty chunk embeds to noise and cannot be cited"
        )
    return text


def payload_for(chunk: Mapping[str, Any]) -> dict[str, Any]:
    """The metadata both backends store for *chunk*, text excluded.

    Everything the producer put on the chunk is carried through, coerced to a
    Chroma-legal scalar, with ``chunk_id``, ``doc_id`` and ``source``
    guaranteed present — those three are what the read leg addresses by name.
    """
    chunk_id = chunk.get(PAYLOAD_CHUNK_ID)
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise VectorStoreError(
            f"chunk has no usable {PAYLOAD_CHUNK_ID!r} ({chunk_id!r}). It is the join "
            "key every later benchmark needs; a write without one cannot be joined "
            "back to anything."
        )
    raw_doc_id = chunk.get(PAYLOAD_DOC_ID) or chunk.get(PAYLOAD_SOURCE)
    if not isinstance(raw_doc_id, str) or not raw_doc_id.strip():
        raise VectorStoreError(
            f"chunk {chunk_id!r} has neither {PAYLOAD_DOC_ID!r} nor {PAYLOAD_SOURCE!r}; "
            "C3 needs the C1 document join key"
        )
    payload: dict[str, Any] = {}
    for key, value in chunk.items():
        if key == PAYLOAD_TEXT:
            continue
        coerced = _coerce_metadata_value(value)
        if coerced is None:
            continue
        payload[key] = coerced
    payload[PAYLOAD_CHUNK_ID] = chunk_id
    payload[PAYLOAD_DOC_ID] = raw_doc_id
    payload.setdefault(PAYLOAD_SOURCE, raw_doc_id)
    return payload


@dataclass(frozen=True)
class VectorRecord:
    """One embedded chunk, in the shape both writers accept."""

    chunk_id: str
    doc_id: str
    text: str
    embedding: tuple[float, ...]
    payload: Mapping[str, Any]

    @classmethod
    def build(cls, chunk: Mapping[str, Any], embedding: Sequence[float]) -> VectorRecord:
        payload = payload_for(chunk)
        text = _require_text(chunk)
        vector = tuple(float(value) for value in embedding)
        if not vector:
            raise VectorStoreError(
                f"chunk {payload[PAYLOAD_CHUNK_ID]!r} has an empty embedding"
            )
        return cls(
            chunk_id=str(payload[PAYLOAD_CHUNK_ID]),
            doc_id=str(payload[PAYLOAD_DOC_ID]),
            text=text,
            embedding=vector,
            payload=payload,
        )

    def qdrant_payload(self) -> dict[str, Any]:
        """Qdrant has no separate document field, so the text rides in the payload."""
        return {**self.payload, PAYLOAD_TEXT: self.text}


def point_id_for(chunk_id: str) -> int:
    """Qdrant point id for a chunk id: a 63-bit positive integer.

    Qdrant accepts only an unsigned integer or a UUID as a point id, and the
    incumbent chunk ids are md5 hex. This derivation is the one
    :mod:`mao.data.mirror_to_qdrant` already used, and the mirror now imports it
    from here — so migrating pre-existing Chroma data and then ingesting fresh
    data address the same points instead of duplicating every chunk.
    """
    return int(hashlib.md5(chunk_id.encode()).hexdigest(), 16) % (2**63)


def ensure_qdrant_collection(client: Any, name: str, dim: int) -> None:
    """Create *name* with cosine distance at *dim*, or verify the existing one.

    A dimension mismatch raises: silently writing 768-dim vectors into a
    384-dim collection is the same class of undetected divergence as B4.

    A protected target (the served alias, any alias or aliased collection, an
    identity-addressed replay) is refused first, resolved on *client*'s cluster:
    every caller that creates or verifies a collection here is about to write it
    (Phase-3 entry E4 / GD-R7: the Chroma mirror reached this without the W7-R9 guard).
    """
    from qdrant_client.models import Distance, VectorParams

    require_writable_target(client, name)
    existing = [collection.name for collection in client.get_collections().collections]
    if name in existing:
        info = client.get_collection(name)
        existing_dim = info.config.params.vectors.size
        if existing_dim != dim:
            raise VectorStoreError(
                f"Qdrant collection {name!r} exists with dim={existing_dim}, but this "
                f"write carries dim={dim}. Delete the collection or re-embed; writing "
                "anyway would mix two embedding spaces in one index."
            )
        logger.info("Qdrant '%s' already exists: %d points", name, client.count(name).count)
        return
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    logger.info("Created Qdrant collection '%s' (dim=%d, cosine)", name, dim)


# ---------------------------------------------------------------------------
# The writers — provider-specific code behind one interface
# ---------------------------------------------------------------------------


def build_chroma_client() -> Any:
    """The one way this module opens a ChromaDB connection."""
    import chromadb
    from chromadb.config import Settings

    return chromadb.HttpClient(
        host=cfg.chroma_host,
        port=cfg.chroma_port,
        settings=Settings(anonymized_telemetry=False),
    )


def build_qdrant_client() -> Any:
    """The one way this module opens a Qdrant connection."""
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:  # pragma: no cover - environment guard
        raise VectorStoreError(
            "qdrant-client not installed. Run: pip install qdrant-client"
        ) from exc
    if not cfg.qdrant_url or not cfg.qdrant_api_key:
        raise VectorStoreError(
            "VECTOR_BACKEND=qdrant requires QDRANT_CLUSTER_ENDPOINT and "
            "QDRANT_API_KEY in .env"
        )
    return QdrantClient(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key, prefer_grpc=False)


class VectorWriter(Protocol):
    """The single interface ingestion writes through."""

    @property
    def target(self) -> VectorTarget:
        """Which database and collection this writer addresses."""
        ...

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        """Write *records*, returning how many were written."""
        ...

    def drop_collection(self) -> bool:
        """Delete the whole collection. True if it was there and is now gone."""
        ...


class ChromaVectorWriter:
    """Writes the local ChromaDB collection.

    Behaviour-equivalent to the three private upserts it replaces: same
    collection, same ``hnsw:space=cosine`` metadata, same ``ids``/``documents``/
    ``metadatas``/``embeddings`` call.
    """

    def __init__(self, collection: Any | None = None, client: Any | None = None) -> None:
        self._collection = collection
        self._client = client
        self._target = describe_target(CHROMADB)

    @property
    def target(self) -> VectorTarget:
        return self._target

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = build_chroma_client()
        return self._client

    def _get_collection(self) -> Any:
        if self._collection is None:
            self._collection = self._get_client().get_or_create_collection(
                name=self._target.collection,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        if not records:
            return 0
        refuse_protected_name(self._target.collection)  # W7-R9 (Chroma has no aliases)
        collection = self._get_collection()
        collection.upsert(
            ids=[record.chunk_id for record in records],
            documents=[record.text for record in records],
            metadatas=[dict(record.payload) for record in records],
            embeddings=[list(record.embedding) for record in records],
        )
        return len(records)

    def drop_collection(self) -> bool:
        # W3.4/F3: "absent" and "failed" must not share a return value. The caller
        # re-ingests next, so reporting a failed drop as "nothing was there" is the
        # C1 defect coming back through the error path — the operator reads a
        # reassuring line while new vectors layer over stale ones.
        refuse_protected_name(self._target.collection)  # W7-R9
        client = self._get_client()
        try:
            listed = client.list_collections()
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"could not reach {self._target} to drop it: {exc}"
            ) from exc
        existing = {item.name if hasattr(item, "name") else str(item) for item in listed}
        if self._target.collection not in existing:
            logger.info("Nothing to drop at %s", self._target)
            return False
        try:
            client.delete_collection(self._target.collection)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"failed to drop {self._target}: {exc}") from exc
        self._collection = None
        logger.info("Dropped %s", self._target)
        return True


class QdrantVectorWriter:
    """Writes the configured Qdrant collection, creating it on first use."""

    def __init__(self, client: Any | None = None) -> None:
        self._client = client
        self._target = describe_target(QDRANT)
        self._collection_ready = False

    @property
    def target(self) -> VectorTarget:
        return self._target

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = build_qdrant_client()
        return self._client

    def drop_collection(self) -> bool:
        # Same split as the Chroma writer — see W3.4/F3 there.
        client = self._get_client()
        require_writable_target(client, self._target.collection)  # W7-R9: resolved before any delete
        try:
            existing = {item.name for item in client.get_collections().collections}
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"could not reach {self._target} to drop it: {exc}"
            ) from exc
        if self._target.collection not in existing:
            logger.info("Nothing to drop at %s", self._target)
            return False
        try:
            client.delete_collection(collection_name=self._target.collection)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"failed to drop {self._target}: {exc}") from exc
        self._collection_ready = False
        logger.info("Dropped %s", self._target)
        return True

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        if not records:
            return 0
        from qdrant_client.models import PointStruct

        client = self._get_client()
        if not self._collection_ready:
            # W7-R9: resolve the target (aliases included) before the create-or-verify and the write.
            require_writable_target(client, self._target.collection)
            ensure_qdrant_collection(
                client, self._target.collection, len(records[0].embedding)
            )
            self._collection_ready = True
        client.upsert(
            collection_name=self._target.collection,
            points=[
                PointStruct(
                    id=point_id_for(record.chunk_id),
                    vector=list(record.embedding),
                    payload=record.qdrant_payload(),
                )
                for record in records
            ],
        )
        return len(records)


def _authorise_backend(
    chosen: str, override: BackendOverride | None, what: str
) -> None:
    """Refuse a non-configured backend unless the caller declared an override (F1)."""
    configured = resolve_backend()
    if chosen == configured:
        return
    if override is None:
        raise VectorStoreError(
            f"{what} targets {chosen!r} but VECTOR_BACKEND names {configured!r}. "
            "Writing one backend while retrieval reads another is audit blocker B4. "
            "If the mismatch is deliberate, pass "
            "override=BackendOverride('why') — it is logged."
        )
    logger.warning(
        "BACKEND OVERRIDE: %s targets %r while VECTOR_BACKEND names %r. Reason: %s",
        what,
        chosen,
        configured,
        override.reason,
    )


def get_vector_writer(
    backend: str | None = None, *, override: BackendOverride | None = None
) -> VectorWriter:
    """The writer for the configured backend.

    Naming a *different* backend requires an explicit :class:`BackendOverride`.
    """
    chosen = resolve_backend(backend)
    _authorise_backend(chosen, override, "get_vector_writer")
    if chosen == QDRANT:
        return QdrantVectorWriter()
    return ChromaVectorWriter()


def drop_collection(
    backend: str | None = None, *, override: BackendOverride | None = None
) -> bool:
    """Delete the configured backend's collection. Destructive, and explicit.

    Added for W3.4/C1. ``mao.data.reingest_all`` used to delete the **ChromaDB**
    collection unconditionally before re-running the ingesters. Once ingestion
    started writing the backend ``cfg.vector_backend`` names, that dropped a store
    nobody writes and left the real collection in place, so a re-ingest after an
    embedding-model change layered a new embedding generation over the old one in
    a single index — and a benchmark over that index would measure two
    generations as one, which is B4's own definition of undetected divergence.

    Returns ``False`` when there was nothing to drop, which is not an error: a
    first run has no collection yet. A drop that was ATTEMPTED and FAILED raises
    :class:`VectorStoreError` instead (W3.4/F3) — the two must not share a return
    value, because the caller's next act is to re-ingest.
    """
    return get_vector_writer(backend, override=override).drop_collection()


# ---------------------------------------------------------------------------
# Reading the corpus as a corpus — for the benchmark path, not for a query
# ---------------------------------------------------------------------------
#
# `mao.rag.retrieval.dense` owns *querying*. These two answer "what is in the
# collection", which a query cannot: the eval stack samples the corpus to build a
# golden dataset, and it must sample the SAME collection the product serves.
# `mao/eval/retrieval_metrics.py` opened its own ChromaDB client for this, so
# under VECTOR_BACKEND=qdrant every retrieval benchmark measured a different
# database from the one retrieval reads (W3.4/C2).


def _require_chroma_collection(client: Any, name: str) -> Any:
    """Open an EXISTING Chroma collection, or raise. Never create one (F6).

    ``get_or_create_collection`` on the benchmark path silently creates an absent
    collection, and the benchmark then measures an empty corpus and reports the
    zero as a result. Absent must be an error here.
    """
    try:
        return client.get_collection(name)
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(
            f"ChromaDB collection {name!r} does not exist or is unreachable: {exc}. "
            "The benchmark path does not create collections — measuring one this call "
            "just created would report an empty corpus as a result."
        ) from exc


def _require_qdrant_collection(client: Any, name: str) -> None:
    """Assert an EXISTING Qdrant collection, or raise. Never create one (F6)."""
    try:
        existing = {item.name for item in client.get_collections().collections}
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(f"Qdrant is unreachable: {exc}") from exc
    if name not in existing:
        raise VectorStoreError(
            f"Qdrant collection {name!r} does not exist. The benchmark path does not "
            "create collections — measuring one this call just created would report an "
            "empty corpus as a result."
        )


def corpus_size(backend: str | None = None, *, override: BackendOverride | None = None) -> int:
    """How many points the configured collection holds. Raises if it is absent.

    R-33b: the scan path used to honour a named *backend* with no authorisation
    at all, so ``corpus_size("chromadb")`` under ``VECTOR_BACKEND=qdrant``
    measured a database retrieval does not read — B4's own shape, on the
    benchmark path. It now goes through the same check the writers do.
    """
    chosen = resolve_backend(backend)
    _authorise_backend(chosen, override, "corpus_size")
    if chosen == QDRANT:
        client = build_qdrant_client()
        name = collection_name(QDRANT)
        _require_qdrant_collection(client, name)
        return int(client.count(name).count)
    collection = _require_chroma_collection(build_chroma_client(), collection_name(CHROMADB))
    return int(collection.count())


def sample_corpus(
    limit: int,
    *,
    backend: str | None = None,
    override: BackendOverride | None = None,
) -> list[dict[str, Any]]:
    """Up to *limit* stored chunks, in the declared payload shape.

    A scan, not a similarity query — the caller wants a slice of the corpus, not
    the neighbours of some vector. Vectors are deliberately not fetched: the
    benchmark needs text and ids, and pulling 768 floats per chunk for a 750-chunk
    oversample is the difference between a fast scan and an OOM.

    Each item carries ``chunk_id``, ``doc_id``, ``source`` and ``text`` — the same
    keys :func:`payload_for` writes and the same keys the dense read leg returns —
    plus the stored metadata under ``"metadata"``.

    Like :func:`corpus_size`, a named *backend* that disagrees with the
    configured one is refused unless declared (R-33b).
    """
    if limit < 1:
        return []
    chosen = resolve_backend(backend)
    _authorise_backend(chosen, override, "sample_corpus")
    if chosen == QDRANT:
        return _sample_qdrant(limit)
    return _sample_chroma(limit)


def _as_chunk(chunk_id: str, text: str, metadata: Mapping[str, Any]) -> dict[str, Any]:
    source = metadata.get(PAYLOAD_SOURCE, "")
    return {
        PAYLOAD_CHUNK_ID: metadata.get(PAYLOAD_CHUNK_ID, chunk_id),
        PAYLOAD_DOC_ID: metadata.get(PAYLOAD_DOC_ID) or source,
        PAYLOAD_SOURCE: source,
        PAYLOAD_TEXT: text,
        "metadata": dict(metadata),
    }


def _sample_chroma(limit: int) -> list[dict[str, Any]]:
    collection = _require_chroma_collection(build_chroma_client(), collection_name(CHROMADB))
    result = collection.get(limit=limit, include=["documents", "metadatas"])
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    return [
        _as_chunk(point_id, document or "", metadata or {})
        for point_id, document, metadata in zip(ids, documents, metadatas, strict=False)
    ]


def _sample_qdrant(limit: int) -> list[dict[str, Any]]:
    client = build_qdrant_client()
    _require_qdrant_collection(client, collection_name(QDRANT))
    points, _ = client.scroll(
        collection_name=collection_name(QDRANT),
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )
    chunks = []
    for point in points:
        payload = dict(point.payload or {})
        text = payload.pop(PAYLOAD_TEXT, "")
        chunks.append(_as_chunk(str(point.id), text, payload))
    return chunks


# ---------------------------------------------------------------------------
# The single entry point ingestion calls
# ---------------------------------------------------------------------------


def _default_embed(texts: list[str]) -> Sequence[Sequence[float]]:
    """Deferred so this module stays cheap to import from the read leg."""
    from mao.rag.embedder import embed_texts

    return embed_texts(texts)


def write_chunks(
    chunks: Sequence[Mapping[str, Any]],
    *,
    writer: VectorWriter | None = None,
    embed: Callable[[list[str]], Sequence[Sequence[float]]] | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    override: BackendOverride | None = None,
) -> int:
    """Embed *chunks* and write them to the configured vector backend.

    The only route ingestion takes to a vector store. Returns the number of
    chunks actually written, which is below ``len(chunks)`` when a batch failed
    in transport — see the module docstring on the malformed/unreachable split.

    An injected *writer* must address the configured backend. One that does not is
    refused unless the caller declares a :class:`BackendOverride`; see F1 there for
    why an injectable seam without that check is B4 with extra steps.
    """
    if batch_size < 1:
        raise VectorStoreError(f"batch_size must be at least 1, got {batch_size}")
    items = list(chunks)
    if not items:
        return 0

    if writer is None:
        active: VectorWriter = get_vector_writer(override=override)
    else:
        _authorise_backend(writer.target.backend, override, "the injected writer")
        active = writer
    embed_fn = _default_embed if embed is None else embed
    logger.info("Vector write: %d chunks -> %s", len(items), active.target)

    written = 0
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        # Contract checks run OUTSIDE the transport guard: a chunk with no id is
        # a caller bug and must not be swallowed into a silent shortfall.
        texts = [_require_text(chunk) for chunk in batch]
        try:
            records = [
                VectorRecord.build(chunk, embedding)
                for chunk, embedding in zip(batch, embed_fn(texts), strict=True)
            ]
            written += active.upsert(records)
        except VectorStoreError:
            raise
        except Exception as exc:  # noqa: BLE001 - one flaky call must not lose a run
            logger.error(
                "Vector write failed for batch at offset %d (%s): %s",
                start,
                active.target,
                exc,
            )
    if written != len(items):
        logger.warning(
            "Vector write shortfall: %d of %d chunks reached %s",
            written,
            len(items),
            active.target,
        )
    return written
