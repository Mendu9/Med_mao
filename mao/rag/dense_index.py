"""The dense-index artifact: one embedding space over one C2 chunk set, as files.

Why this exists (Wave 5, J2)
----------------------------
The served vector index is a live Qdrant collection, and ``index.manifest.json``
says so honestly: its checksum is a point-in-time observation, because a
collection's contents are whatever the server holds. That leaves nothing that
can be rebuilt, compared or replayed. This module makes the dense index an
*artifact* first and a collection second:

* :class:`DenseIndexIdentity` names everything that decides the vectors — the
  embedding model **and its exact revision** (query encoder too, for asymmetric
  models), pooling, formatting, normalization, dimension, dtype, the weight
  file's sha256, and the chunk set (chunker id, the digest of its sorted C2
  chunk ids, the corpus revision and document bytes). Its canonical digest is
  the artifact's identity.
* An artifact is a directory named ``dx_<identity digest>`` holding
  ``identity.json``, ``vectors.f32.npy`` (row *i* is chunk *i*) and
  ``chunks.jsonl``. The directory name, the identity file and the two content
  digests are checked against each other on every load, so a model swap at
  equal dimension — the mismatch a dimension check cannot see — is refused.
* A collection is then a *replay* of an artifact (``mao.rag.vector_topology``),
  checked back against it, rather than an unrepeatable history of writes.

This module is the interface Wave-5 B1 (which builds artifacts) and B2 (which
replays them) share. It is frozen for their parallel window: neither changes it.
It imports no model and no vector-store client, and reads only local files.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mao.artifacts.index_manifest import digest_of_items
from mao.rag.contracts import ChunkRef, is_chunk_id

#: Shape of ``identity.json`` and of the identity itself.
SCHEMA = "mao.rag.dense_index/1.0.0"
IDENTITY_FILE = "identity.json"
VECTORS_FILE = "vectors.f32.npy"
CHUNKS_FILE = "chunks.jsonl"
#: Directory-name prefix: ``dx_<64-hex identity digest>``.
DIR_PREFIX = "dx_"
#: Length of the identity prefix carried in collection names and payloads.
SHORT_LENGTH = 12

#: How far a stored vector's L2 norm may sit from 1 when normalization is ``l2``.
#: float32 rounding over 768 dims is ~1e-7; anything near 1e-3 is a real defect.
UNIT_NORM_TOLERANCE = 1e-4

NORMALIZATION_L2 = "l2"
DTYPE = "float32"
POOLINGS: frozenset[str] = frozenset({"mean", "cls"})
TEXT_RENDERING = "ChunkRef.text_from(canonical C1 text); no normalisation"

_REVISION_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_DIR_RE = re.compile(r"\Adx_[0-9a-f]{64}\Z")


class DenseIndexError(ValueError):
    """A dense-index artifact is malformed, or is not the one it claims to be."""


def _require_revision(value: str, what: str) -> str:
    if not isinstance(value, str) or not _REVISION_RE.match(value):
        raise DenseIndexError(
            f"{what} must be an exact 40-hex commit sha, got {value!r}. A branch, tag or "
            "'unpinned' is mutable, and an index built from a mutable model has no identity."
        )
    return value


def _require_sha256(value: str, what: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise DenseIndexError(f"{what} must be 64 lowercase hex characters, got {value!r}")
    return value


def _require_text(value: str, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DenseIndexError(f"{what} must be a non-empty string")
    return value


@dataclass(frozen=True)
class EmbeddingIdentity:
    """Everything about the encoder(s) that changes a vector.

    A symmetric model names itself twice (``query_model_id == model_id``). An
    asymmetric dual encoder (a query encoder and a document encoder) names both,
    because a query embedded by the wrong tower lands in the wrong space at the
    right dimension. ``document_format`` / ``query_format`` are ``str.format``
    templates over ``{text}``: an instruction prefix is part of the identity.
    """

    model_id: str
    revision: str
    weights_sha256: str
    query_model_id: str
    query_revision: str
    query_weights_sha256: str
    pooling: str
    normalization: str
    dimension: int
    max_seq_length: int
    document_format: str
    query_format: str
    dtype: str = DTYPE

    def __post_init__(self) -> None:
        _require_text(self.model_id, "model_id")
        _require_text(self.query_model_id, "query_model_id")
        _require_revision(self.revision, "revision")
        _require_revision(self.query_revision, "query_revision")
        _require_sha256(self.weights_sha256, "weights_sha256")
        _require_sha256(self.query_weights_sha256, "query_weights_sha256")
        if self.pooling not in POOLINGS:
            raise DenseIndexError(f"pooling must be one of {sorted(POOLINGS)}, got {self.pooling!r}")
        if self.normalization != NORMALIZATION_L2:
            raise DenseIndexError(
                f"normalization must be {NORMALIZATION_L2!r}; an unnormalised space makes "
                "cosine and dot disagree and the collection distance meaningless"
            )
        for name in ("dimension", "max_seq_length"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise DenseIndexError(f"{name} must be a positive int, got {value!r}")
        for name in ("document_format", "query_format"):
            template = getattr(self, name)
            if not isinstance(template, str) or "{text}" not in template:
                raise DenseIndexError(f"{name} must be a template containing '{{text}}', got {template!r}")
        if self.dtype != DTYPE:
            raise DenseIndexError(f"dtype must be {DTYPE!r}, got {self.dtype!r}")

    @property
    def symmetric(self) -> bool:
        return (self.query_model_id, self.query_revision) == (self.model_id, self.revision)


@dataclass(frozen=True)
class ChunkSetIdentity:
    """The C2 chunk set an index embeds, pinned to the corpus bytes it cuts."""

    chunker_id: str
    chunk_digest: str
    n_chunks: int
    corpus_revision: str
    documents_sha256: str
    text_rendering: str = TEXT_RENDERING

    def __post_init__(self) -> None:
        _require_text(self.chunker_id, "chunker_id")
        _require_sha256(self.chunk_digest, "chunk_digest")
        _require_revision(self.corpus_revision, "corpus_revision")
        _require_sha256(self.documents_sha256, "documents_sha256")
        if not isinstance(self.n_chunks, int) or isinstance(self.n_chunks, bool) or self.n_chunks <= 0:
            raise DenseIndexError(f"n_chunks must be a positive int, got {self.n_chunks!r}")
        _require_text(self.text_rendering, "text_rendering")

    @classmethod
    def from_refs(
        cls, refs: Sequence[ChunkRef], *, corpus_revision: str, documents_sha256: str
    ) -> ChunkSetIdentity:
        """The identity of *refs* — one chunker, C2 ids, digest over the sorted ids."""
        if not refs:
            raise DenseIndexError("a chunk set needs at least one chunk")
        chunkers = {ref.chunker_id for ref in refs}
        if len(chunkers) != 1:
            raise DenseIndexError(f"a chunk set has exactly one chunker, got {sorted(chunkers)}")
        return cls(
            chunker_id=next(iter(chunkers)),
            chunk_digest=digest_of_items(ref.chunk_id for ref in refs),
            n_chunks=len(refs),
            corpus_revision=corpus_revision,
            documents_sha256=documents_sha256,
        )


@dataclass(frozen=True)
class DenseIndexIdentity:
    """The identity of one dense index: an embedding space over a chunk set."""

    embedding: EmbeddingIdentity
    chunks: ChunkSetIdentity
    schema: str = SCHEMA

    def canonical(self) -> dict[str, Any]:
        return {"schema": self.schema, "embedding": asdict(self.embedding), "chunks": asdict(self.chunks)}

    @property
    def digest(self) -> str:
        """sha256 over the canonical JSON (sorted keys, no whitespace). Stable."""
        text = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @property
    def short(self) -> str:
        return self.digest[:SHORT_LENGTH]

    @property
    def directory_name(self) -> str:
        return DIR_PREFIX + self.digest

    @classmethod
    def from_canonical(cls, data: Mapping[str, Any]) -> DenseIndexIdentity:
        if not isinstance(data, Mapping) or data.get("schema") != SCHEMA:
            raise DenseIndexError(f"identity schema is {data.get('schema') if isinstance(data, Mapping) else data!r}, not {SCHEMA!r}")
        try:
            return cls(
                embedding=EmbeddingIdentity(**data["embedding"]),
                chunks=ChunkSetIdentity(**data["chunks"]),
            )
        except (KeyError, TypeError) as exc:
            raise DenseIndexError(f"identity does not have the {SCHEMA} shape: {exc}") from exc


@dataclass(frozen=True)
class DenseIndexArtifact:
    """A verified artifact on disk. Construct only through :func:`load_artifact` / :func:`write_artifact`."""

    identity: DenseIndexIdentity
    directory: Path
    refs: tuple[ChunkRef, ...]
    vectors: np.ndarray
    vectors_sha256: str
    chunks_sha256: str

    @property
    def n_rows(self) -> int:
        return len(self.refs)

    def exact_top_k(self, query_vector: Sequence[float] | np.ndarray, k: int) -> tuple[tuple[int, float], ...]:
        """Exact cosine search: ``(row, score)`` by descending score, ties by row order.

        The vectors are unit-norm (verified), so cosine is a dot product with the
        normalised query. Deterministic: a stable sort over a fixed row order.
        """
        if k < 1:
            raise DenseIndexError(f"k must be at least 1, got {k}")
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.identity.embedding.dimension:
            raise DenseIndexError(
                f"query has dimension {query.shape[0]}, the index {self.identity.embedding.dimension}"
            )
        norm = float(np.linalg.norm(query))
        if not np.isfinite(norm) or norm == 0.0:
            raise DenseIndexError("query vector is zero or non-finite")
        scores = self.vectors @ (query / norm)
        order = np.argsort(-scores, kind="stable")[:k]
        return tuple((int(row), float(scores[row])) for row in order)


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------


def artifact_root(env: Mapping[str, str] | None = None) -> Path:
    """Where dense artifacts live: ``<artifact cache root>/mao-dense``.

    Identity-addressed, so worktrees may share it: two builds of one identity are
    the same bytes, and two identities can never share a directory.
    """
    from mao.artifacts.resolve import artifact_cache_root

    return artifact_cache_root(env) / "mao-dense"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _chunk_line(row: int, ref: ChunkRef) -> str:
    record = {
        "row": row,
        "chunk_id": ref.chunk_id,
        "doc_id": ref.doc_id,
        "doc_sha256": ref.doc_sha256,
        "span": list(ref.span),
        "section": ref.section,
        "chunker_id": ref.chunker_id,
    }
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"


def _check_rows(identity: DenseIndexIdentity, refs: Sequence[ChunkRef], vectors: np.ndarray) -> None:
    emb, chunks = identity.embedding, identity.chunks
    if vectors.ndim != 2 or vectors.shape != (len(refs), emb.dimension):
        raise DenseIndexError(
            f"vectors have shape {vectors.shape}; the identity requires ({len(refs)}, {emb.dimension})"
        )
    if vectors.dtype != np.float32:
        raise DenseIndexError(f"vectors are {vectors.dtype}, not float32")
    if len(refs) != chunks.n_chunks:
        raise DenseIndexError(f"{len(refs)} chunks, the identity declares {chunks.n_chunks}")
    for row, ref in enumerate(refs):
        if not is_chunk_id(ref.chunk_id):
            raise DenseIndexError(f"row {row} carries {ref.chunk_id!r}, not a C2 chunk id")
        if ref.chunker_id != chunks.chunker_id:
            raise DenseIndexError(f"row {row} was cut by {ref.chunker_id!r}, not {chunks.chunker_id!r}")
    pairs = {(ref.chunk_id, ref.doc_id) for ref in refs}
    if len(pairs) != len(refs):
        raise DenseIndexError("the chunk set repeats a (chunk_id, doc_id) pair")
    actual_digest = digest_of_items(ref.chunk_id for ref in refs)
    if actual_digest != chunks.chunk_digest:
        raise DenseIndexError(
            f"the chunk ids digest to {actual_digest}, the identity declares {chunks.chunk_digest}; "
            "these are not the chunks this index claims to embed"
        )
    if not np.isfinite(vectors).all():
        raise DenseIndexError("vectors contain NaN or inf")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    worst = float(np.max(np.abs(norms - 1.0))) if len(norms) else 0.0
    if worst > UNIT_NORM_TOLERANCE:
        raise DenseIndexError(
            f"a vector's L2 norm is off unit by {worst:.3g} (> {UNIT_NORM_TOLERANCE}); the identity "
            "declares l2 normalization"
        )


def _identity_document(identity: DenseIndexIdentity, n_rows: int, vectors_sha: str, chunks_sha: str) -> bytes:
    document = {
        "schema": SCHEMA,
        "identity": identity.canonical(),
        "identity_digest": identity.digest,
        "n_rows": n_rows,
        "dimension": identity.embedding.dimension,
        "vectors_file": VECTORS_FILE,
        "vectors_sha256": vectors_sha,
        "chunks_file": CHUNKS_FILE,
        "chunks_sha256": chunks_sha,
    }
    return (json.dumps(document, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def write_artifact(
    root: str | Path,
    identity: DenseIndexIdentity,
    refs: Sequence[ChunkRef],
    vectors: np.ndarray,
) -> DenseIndexArtifact:
    """Write the artifact under ``root/dx_<digest>`` atomically, or verify the one there.

    Idempotent: an existing directory for this identity is verified and returned,
    never overwritten — two builds of one identity must be the same artifact, and
    if they are not (different rows or vector bytes) the second is REFUSED rather
    than silently deduplicated. The write goes to a private sibling directory first and is
    renamed into place, so a reader never sees a half-written artifact.
    """
    refs = tuple(refs)
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    _check_rows(identity, refs, matrix)
    base = Path(root)
    final = base / identity.directory_name
    if final.exists():
        existing = load_artifact(final, expected=identity)
        if existing.refs != refs or not np.array_equal(existing.vectors, matrix):
            raise DenseIndexError(
                f"{final.name[:15]}… already holds different rows for this identity: the build is "
                "not reproducible under the declared identity (a parameter that changes the "
                "vectors is missing from it, or the environment differs). Refusing to overwrite."
            )
        return existing
    base.mkdir(parents=True, exist_ok=True)
    staging = base / f".staging-{identity.digest[:16]}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        np.save(staging / VECTORS_FILE, matrix, allow_pickle=False)
        chunk_bytes = "".join(_chunk_line(row, ref) for row, ref in enumerate(refs)).encode("utf-8")
        (staging / CHUNKS_FILE).write_bytes(chunk_bytes)
        vectors_sha = _sha256_path(staging / VECTORS_FILE)
        (staging / IDENTITY_FILE).write_bytes(
            _identity_document(identity, len(refs), vectors_sha, _sha256_bytes(chunk_bytes))
        )
        try:
            os.replace(staging, final)
        except OSError:
            if not final.exists():
                raise
            # A concurrent writer of the same identity won the rename; theirs must verify.
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return load_artifact(final, expected=identity)


def _read_refs(path: Path) -> tuple[ChunkRef, ...]:
    refs: list[ChunkRef] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        record = json.loads(line)
        if record.get("row") != line_no:
            raise DenseIndexError(f"{path.name} line {line_no} declares row {record.get('row')!r}")
        refs.append(
            ChunkRef(
                chunk_id=record["chunk_id"],
                doc_id=record["doc_id"],
                doc_sha256=record["doc_sha256"],
                span=tuple(record["span"]),
                section=record["section"],
                chunker_id=record["chunker_id"],
            )
        )
    return tuple(refs)


def load_artifact(directory: str | Path, *, expected: DenseIndexIdentity | None = None) -> DenseIndexArtifact:
    """Read and verify an artifact directory, or raise :class:`DenseIndexError`.

    Refused: a directory not named ``dx_<its identity digest>``; an identity file
    whose recorded digest is not the digest of its identity; a vectors or chunks
    file whose sha256 differs from the recorded one; a row/chunk-count mismatch;
    a non-C2 id or a foreign chunker; a chunk digest that is not the identity's;
    non-finite or non-unit vectors; and, when *expected* is given, any identity
    other than it — which is what catches another model revision at equal dimension.
    """
    location = Path(directory)
    if not _DIR_RE.match(location.name):
        raise DenseIndexError(f"{location.name!r} is not a dense-index directory name (dx_<sha256>)")
    try:
        document = json.loads((location / IDENTITY_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DenseIndexError(f"{location} has no {IDENTITY_FILE}; it was never completely written") from exc
    identity = DenseIndexIdentity.from_canonical(document.get("identity"))
    if document.get("identity_digest") != identity.digest:
        raise DenseIndexError(
            f"{IDENTITY_FILE} records digest {document.get('identity_digest')!r} but its identity "
            f"digests to {identity.digest!r}"
        )
    if location.name != identity.directory_name:
        raise DenseIndexError(
            f"directory {location.name!r} holds identity {identity.digest}; an artifact lives only "
            "under its own identity"
        )
    if expected is not None and expected.digest != identity.digest:
        raise DenseIndexError(
            f"the artifact is {identity.digest[:12]}, the caller expects {expected.digest[:12]}: "
            f"{_first_difference(expected, identity)}"
        )
    vectors_path, chunks_path = location / VECTORS_FILE, location / CHUNKS_FILE
    vectors_sha, chunks_sha = _sha256_path(vectors_path), _sha256_path(chunks_path)
    if vectors_sha != document.get("vectors_sha256"):
        raise DenseIndexError(f"{VECTORS_FILE} hashes to {vectors_sha}, recorded {document.get('vectors_sha256')}")
    if chunks_sha != document.get("chunks_sha256"):
        raise DenseIndexError(f"{CHUNKS_FILE} hashes to {chunks_sha}, recorded {document.get('chunks_sha256')}")
    vectors = np.load(vectors_path, allow_pickle=False)
    refs = _read_refs(chunks_path)
    if document.get("n_rows") != len(refs):
        raise DenseIndexError(f"{IDENTITY_FILE} records {document.get('n_rows')} rows, {CHUNKS_FILE} has {len(refs)}")
    _check_rows(identity, refs, vectors)
    vectors.setflags(write=False)
    return DenseIndexArtifact(
        identity=identity,
        directory=location,
        refs=refs,
        vectors=vectors,
        vectors_sha256=vectors_sha,
        chunks_sha256=chunks_sha,
    )


def verify_artifact(directory: str | Path, *, expected: DenseIndexIdentity | None = None) -> str:
    """Verify an artifact and return its identity digest."""
    return load_artifact(directory, expected=expected).identity.digest


def _first_difference(left: DenseIndexIdentity, right: DenseIndexIdentity) -> str:
    a, b = left.canonical(), right.canonical()
    for section in ("embedding", "chunks"):
        for key in sorted(set(a[section]) | set(b[section])):
            if a[section].get(key) != b[section].get(key):
                return f"{section}.{key}: expected {a[section].get(key)!r}, found {b[section].get(key)!r}"
    return "schema differs"


def iter_artifacts(root: str | Path) -> Iterable[Path]:
    """Every completed artifact directory under *root* (staging directories excluded)."""
    base = Path(root)
    if not base.is_dir():
        return ()
    return tuple(sorted(p for p in base.iterdir() if p.is_dir() and _DIR_RE.match(p.name)))


__all__ = [
    "CHUNKS_FILE",
    "DIR_PREFIX",
    "DTYPE",
    "IDENTITY_FILE",
    "NORMALIZATION_L2",
    "SCHEMA",
    "SHORT_LENGTH",
    "TEXT_RENDERING",
    "UNIT_NORM_TOLERANCE",
    "VECTORS_FILE",
    "ChunkSetIdentity",
    "DenseIndexArtifact",
    "DenseIndexError",
    "DenseIndexIdentity",
    "EmbeddingIdentity",
    "artifact_root",
    "iter_artifacts",
    "load_artifact",
    "verify_artifact",
    "write_artifact",
]
