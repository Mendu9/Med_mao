"""P2-5: the EmbeddingRegistry — every candidate dense encoder, pinned exactly.

A deliberately small set, per ``02_IMPLEMENTATION_PLAN.md`` P2-5:

``pubmedbert-base``  the incumbent. NeuML/pubmedbert-base-embeddings, the model
                     the served collection was embedded with (R-49 verified).
``bge-base``         a strong modern general retrieval embedding. BAAI/bge-base-en-v1.5.
``medcpt``           a biomedical retrieval embedding. ncbi/MedCPT, an asymmetric
                     dual encoder (query tower + article tower) trained on PubMed
                     search logs.

All three are BERT-base (110M parameters, 768 dimensions), so the comparison is
between training objectives at one cost class, not between model sizes — and so
the three spaces are *indistinguishable by dimension*, which is exactly why a
dense index's identity must carry the model and its revision
(:class:`mao.rag.dense_index.EmbeddingIdentity`).

Every entry pins the model **and the query model** at an exact 40-hex revision
plus the sha256 the hub publishes for the weight file at that revision.
:func:`verified_snapshot` resolves the files from the local cache only (no
download on this path), checks the weight file's bytes, and refuses on any
difference. The encoders themselves live in ``scripts/dense_encoders.py``, so
that ``torch`` is never named on the serving surface. Nothing here is on the
request path: production still embeds through :mod:`mao.rag.embedder`, whose
``embed_query`` contract Wave 5 does not change (R-22). Each entry states
whether promoting it would require changing that contract.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np

from mao.rag.dense_index import NORMALIZATION_L2, EmbeddingIdentity

REGISTRY_VERSION = "mao.rag.embedding_registry/1.0.0"
WEIGHTS_FILE = "model.safetensors"

LOADER_SENTENCE_TRANSFORMERS = "sentence-transformers"
LOADER_TRANSFORMERS_CLS = "transformers-cls"
LOADERS: frozenset[str] = frozenset({LOADER_SENTENCE_TRANSFORMERS, LOADER_TRANSFORMERS_CLS})

ROLE_INCUMBENT = "incumbent"
ROLE_GENERAL = "general-retrieval"
ROLE_BIOMEDICAL = "biomedical-retrieval"

_REVISION_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")


class EmbeddingRegistryError(ValueError):
    """An encoder is not registered, not pinned, or not the bytes it claims to be."""


@dataclass(frozen=True)
class EncoderPin:
    """One model repository at one exact revision, down to the weight file's bytes."""

    model_id: str
    revision: str
    weights_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.revision, str) or not _REVISION_RE.match(self.revision):
            raise EmbeddingRegistryError(
                f"{self.model_id}: revision must be an exact 40-hex commit, got {self.revision!r}"
            )
        if not isinstance(self.weights_sha256, str) or not _SHA256_RE.match(self.weights_sha256):
            raise EmbeddingRegistryError(f"{self.model_id}: weights_sha256 must be 64 hex characters")


@dataclass(frozen=True)
class EmbeddingSpec:
    """A registered encoder: what it is, how it is called, and what it is licensed as."""

    spec_id: str
    role: str
    document: EncoderPin
    query: EncoderPin
    loader: str
    pooling: str
    dimension: int
    max_seq_length: int
    document_format: str
    query_format: str
    license: str
    license_source: str
    notes: str

    def __post_init__(self) -> None:
        if self.loader not in LOADERS:
            raise EmbeddingRegistryError(f"{self.spec_id}: unknown loader {self.loader!r}")
        # Constructing the identity validates pooling, formats, dimension and length.
        self.identity()

    @property
    def symmetric(self) -> bool:
        return self.document == self.query

    @property
    def embed_query_compatible(self) -> bool:
        """Could production adopt this model by changing only ``EMBED_MODEL``?

        ``mao.rag.embedder.embed_query(text)`` encodes the raw text with the one
        loaded model. A query instruction prefix or a separate query tower means
        promotion changes what ``embed_query`` does (R-21/R-22) — which is P2-12's
        to serialize, not something an environment variable can do.
        """
        return self.symmetric and self.query_format == "{text}" and self.loader == LOADER_SENTENCE_TRANSFORMERS

    def identity(self) -> EmbeddingIdentity:
        return EmbeddingIdentity(
            model_id=self.document.model_id,
            revision=self.document.revision,
            weights_sha256=self.document.weights_sha256,
            query_model_id=self.query.model_id,
            query_revision=self.query.revision,
            query_weights_sha256=self.query.weights_sha256,
            pooling=self.pooling,
            normalization=NORMALIZATION_L2,
            dimension=self.dimension,
            max_seq_length=self.max_seq_length,
            document_format=self.document_format,
            query_format=self.query_format,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "role": self.role,
            "document": asdict(self.document),
            "query": asdict(self.query),
            "loader": self.loader,
            "pooling": self.pooling,
            "dimension": self.dimension,
            "max_seq_length": self.max_seq_length,
            "document_format": self.document_format,
            "query_format": self.query_format,
            "license": self.license,
            "license_source": self.license_source,
            "symmetric": self.symmetric,
            "embed_query_compatible": self.embed_query_compatible,
            "notes": self.notes,
        }


_PUBMEDBERT = EncoderPin(
    "NeuML/pubmedbert-base-embeddings",
    "b79526d6ef3645e0df4530322e266f24c829f5ef",
    "929ddc16369bb4ff6f8e92a6ee9f5e0748f2bef33989b5617533dd50beebe4ef",
)
_BGE_BASE = EncoderPin(
    "BAAI/bge-base-en-v1.5",
    "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7",
)
_MEDCPT_ARTICLE = EncoderPin(
    "ncbi/MedCPT-Article-Encoder",
    "d05a736da4bb84ee4057b7f7999485be6ed85465",
    "a5d5ffe4d8666c1d0aa15f371b94fc3492ca8f927e5621abd4b3ee9fc845b0f3",
)
_MEDCPT_QUERY = EncoderPin(
    "ncbi/MedCPT-Query-Encoder",
    "d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc",
    "19d78c0d5eaee2f81e6c47c5425bbadcc0c6af016cbb5da4a000d64e59d6e342",
)

REGISTRY: Mapping[str, EmbeddingSpec] = MappingProxyType(
    {
        spec.spec_id: spec
        for spec in (
            EmbeddingSpec(
                spec_id="pubmedbert-base",
                role=ROLE_INCUMBENT,
                document=_PUBMEDBERT,
                query=_PUBMEDBERT,
                loader=LOADER_SENTENCE_TRANSFORMERS,
                pooling="mean",
                dimension=768,
                max_seq_length=512,
                document_format="{text}",
                query_format="{text}",
                license="apache-2.0",
                license_source="hub card metadata at the pinned revision",
                notes=(
                    "Incumbent; the served collection's model (R-49). Fine-tuned on PubMed "
                    "title/abstract pairs, i.e. on the same relation the title-derived "
                    "benchmark_v1 queries exercise: objective-aligned with the benchmark's bias."
                ),
            ),
            EmbeddingSpec(
                spec_id="bge-base",
                role=ROLE_GENERAL,
                document=_BGE_BASE,
                query=_BGE_BASE,
                loader=LOADER_SENTENCE_TRANSFORMERS,
                pooling="cls",
                dimension=768,
                max_seq_length=512,
                document_format="{text}",
                query_format="Represent this sentence for searching relevant passages: {text}",
                license="mit",
                license_source="hub card metadata at the pinned revision",
                notes=(
                    "General English retrieval embedding; the card's query instruction is part of "
                    "its identity. Promotion would change embed_query's semantics (prefix)."
                ),
            ),
            EmbeddingSpec(
                spec_id="medcpt",
                role=ROLE_BIOMEDICAL,
                document=_MEDCPT_ARTICLE,
                query=_MEDCPT_QUERY,
                loader=LOADER_TRANSFORMERS_CLS,
                pooling="cls",
                dimension=768,
                max_seq_length=512,
                document_format="{text}",
                query_format="{text}",
                license="public-domain (US Government work, NCBI notice)",
                license_source="LICENSE file in both repositories at the pinned revisions",
                notes=(
                    "Asymmetric dual encoder trained on PubMed search logs. Deviations from the "
                    "card, declared: documents are chunk text alone (the card pairs [title, "
                    "abstract]); queries truncate at 512 tokens like every entry (the card uses "
                    "64; benchmark titles are shorter). Promotion would need a query tower "
                    "behind embed_query."
                ),
            ),
        )
    }
)

INCUMBENT_SPEC_ID = "pubmedbert-base"

#: P2-5's optional candidate classes, taken or declined with the reason.
DECLINED: tuple[Mapping[str, str], ...] = (
    {
        "candidate_class": "multilingual",
        "reason": "no supported workflow needs non-English retrieval; Corpus V1 is English PMC OA",
    },
    {
        "candidate_class": "late-interaction / multi-vector",
        "reason": "per-token vectors multiply index size ~100x and CPU query cost on a GPU-less "
        "host (S3); not justified before a single-vector model is shown insufficient",
    },
    {
        "candidate_class": "2025-2026 instruction-formatted encoders (W7 freshness challenge, 2026-09-25)",
        "reason": "e.g. Qwen3-Embedding-0.6B (Apache-2.0), EmbeddingGemma-300M (Gemma terms), B1ade-embed "
        "(provenance/licence unverified): each needs an instruction or prefix query format (an embed_query "
        "semantics change, R-21/R-22), a new dimension and index, and a multi-hour CPU rebuild of 18.6k "
        "chunks; benchmark_v1 is title-derived and objective-aligned with the incumbent (W5-B1-1), so a win "
        "could not be demonstrated on it. Re-bake-off on the P2-14 independent gold set",
    },
)


def get_spec(spec_id: str) -> EmbeddingSpec:
    try:
        return REGISTRY[spec_id]
    except KeyError:
        raise EmbeddingRegistryError(
            f"{spec_id!r} is not a registered encoder; registered: {sorted(REGISTRY)}. An "
            "unregistered model has no pinned revision and cannot name an index."
        ) from None


# ---------------------------------------------------------------------------
# loading — local cache only, bytes checked
# ---------------------------------------------------------------------------

#: ``(repo_id, filename, revision) -> local path``; raises if the file is not cached.
FileResolver = Callable[[str, str, str], Path]


def hub_cache_resolver(repo_id: str, filename: str, revision: str, *, cache_dir: str | Path | None = None) -> Path:
    """Resolve a file at an exact revision from the local HF cache, never the network."""
    from huggingface_hub import hf_hub_download

    try:
        return Path(
            hf_hub_download(
                repo_id, filename, revision=revision, local_files_only=True,
                cache_dir=None if cache_dir is None else str(cache_dir),
            )
        )
    except Exception as exc:  # noqa: BLE001 - the hub raises several types for "not cached"
        raise EmbeddingRegistryError(
            f"{repo_id}@{revision[:12]} {filename} is not in the local cache ({type(exc).__name__}). "
            "Download the pinned revision explicitly first; this path does not fetch."
        ) from exc


def resolver_at(cache_dir: str | Path) -> FileResolver:
    """A :data:`FileResolver` bound to one explicit hub cache directory."""

    def resolve(repo_id: str, filename: str, revision: str) -> Path:
        return hub_cache_resolver(repo_id, filename, revision, cache_dir=cache_dir)

    return resolve


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_snapshot(pin: EncoderPin, resolve: FileResolver = hub_cache_resolver) -> Path:
    """The local snapshot directory for *pin*, after checking its weight file's sha256."""
    weights = resolve(pin.model_id, WEIGHTS_FILE, pin.revision)
    actual = sha256_file(weights)
    if actual != pin.weights_sha256:
        raise EmbeddingRegistryError(
            f"{pin.model_id}@{pin.revision[:12]}: {WEIGHTS_FILE} hashes to {actual}, the registry "
            f"pins {pin.weights_sha256}. Refusing to embed with weights that are not the pinned ones."
        )
    return weights.parent


class Encoder(Protocol):
    spec: EmbeddingSpec

    def encode_documents(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray: ...

    def encode_queries(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray: ...

    def count_document_tokens(self, texts: Sequence[str]) -> list[int]: ...


__all__ = [
    "DECLINED",
    "INCUMBENT_SPEC_ID",
    "REGISTRY",
    "REGISTRY_VERSION",
    "EmbeddingRegistryError",
    "EmbeddingSpec",
    "Encoder",
    "EncoderPin",
    "get_spec",
    "hub_cache_resolver",
    "resolver_at",
    "verified_snapshot",
]
