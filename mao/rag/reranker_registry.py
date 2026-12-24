"""W5-R49b / P2-9: the RerankerRegistry - every reranker that may score candidates, pinned exactly.

Each entry pins one model repository at an exact 40-hex revision plus the sha256
the hub publishes for its weight file at that revision. Production loads the
incumbent through :func:`pinned_snapshot` - the snapshot AT the pinned revision -
so the scoring model cannot move under the service when the hub's ``main`` does,
and a model with no entry here is refused rather than loaded by name
(:mod:`mao.rag.reranker` then serves its deterministic fallback).

Pins only: nothing here imports ``torch``. The candidate loaders used by the
Wave-6 reranker benchmark live in ``scripts/rerank_encoders.py``, which verifies
the weight bytes against these pins before scoring (``verified_reranker_snapshot``).
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mao.rag.contracts import CROSS_ENCODER

REGISTRY_VERSION = "mao.rag.reranker_registry/1.0.0"

_REVISION_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")

#: ``(repo_id, filename, revision) -> local path`` (the embedding registry's shape).
FileResolver = Callable[[str, str, str], Path]

#: FlagEmbedding's ``FlagReranker`` with ``normalize=True``: sigmoid of the single logit.
LOADER_FLAG_RERANKER = "flag-reranker"
#: ``transformers`` sequence classification with one logit, sigmoid applied - the same transform.
LOADER_SEQUENCE_CLASSIFICATION = "sequence-classification"
#: A sentence-transformers CrossEncoder module pipeline (encoder + pooling + dense head, raw logit).
LOADER_ST_CROSS_ENCODER = "sentence-transformers-cross-encoder"
LOADERS: frozenset[str] = frozenset({LOADER_FLAG_RERANKER, LOADER_SEQUENCE_CLASSIFICATION, LOADER_ST_CROSS_ENCODER})

ROLE_INCUMBENT = "incumbent"
ROLE_BIOMEDICAL = "biomedical-challenger"
ROLE_LOW_COST = "general-low-cost-challenger"
ROLE_FRESHNESS = "freshness-challenger"


class RerankerRegistryError(ValueError):
    """A reranker is not registered, not pinned, or not the bytes it claims to be."""


@dataclass(frozen=True)
class RerankerPin:
    """One model repository at one exact revision, down to the weight file's bytes.

    The embedding registry's ``EncoderPin`` has this shape, but importing it would
    put ``mao.rag.dense_index`` - and through it the artifact resolver, a fetch
    route - on the query path, which R-18 forbids. The reranker is on that path.
    """

    model_id: str
    revision: str
    weights_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.revision, str) or not _REVISION_RE.match(self.revision):
            raise RerankerRegistryError(
                f"{self.model_id}: revision must be an exact 40-hex commit, got {self.revision!r}"
            )
        if not isinstance(self.weights_sha256, str) or not _SHA256_RE.match(self.weights_sha256):
            raise RerankerRegistryError(f"{self.model_id}: weights_sha256 must be 64 hex characters")


@dataclass(frozen=True)
class RerankerSpec:
    """A registered reranker: which bytes, how they are called, and what they are licensed as."""

    spec_id: str
    role: str
    pin: RerankerPin
    weights_file: str
    loader: str
    max_length: int
    score_scale: str
    score_transform: str
    license: str
    license_source: str
    notes: str

    def __post_init__(self) -> None:
        if self.loader not in LOADERS:
            raise RerankerRegistryError(f"{self.spec_id}: unknown loader {self.loader!r}")
        if not isinstance(self.max_length, int) or self.max_length < 1:
            raise RerankerRegistryError(f"{self.spec_id}: max_length must be a positive int")
        if self.score_scale != CROSS_ENCODER:
            raise RerankerRegistryError(
                f"{self.spec_id}: a reranker's scores are on the {CROSS_ENCODER!r} scale (0..1), "
                f"got {self.score_scale!r}"
            )

    @property
    def model_id(self) -> str:
        return self.pin.model_id

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "pin": asdict(self.pin)}


_BGE_RERANKER_V2_M3 = RerankerPin(
    "BAAI/bge-reranker-v2-m3",
    "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286",
)

_MEDCPT_CROSS_ENCODER = RerankerPin(
    "ncbi/MedCPT-Cross-Encoder",
    "71caf65d4927987813984f54c284405a13fcca49",
    "61d5ccd48869e03500544525fc231641d7daa9ba267b202c82724750038dc1e0",
)
_MINILM_L6_MSMARCO = RerankerPin(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
)
_ETTIN_RERANKER_32M = RerankerPin(
    "cross-encoder/ettin-reranker-32m-v1",
    "b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd",
    "1fb540f3ad6cd4d4e4c5cfe3be48586f1fd50ae80578f2d430d1b74f5d52d95e",
)

REGISTRY: Mapping[str, RerankerSpec] = MappingProxyType(
    {
        spec.spec_id: spec
        for spec in (
            RerankerSpec(
                spec_id="bge-reranker-v2-m3",
                role=ROLE_INCUMBENT,
                pin=_BGE_RERANKER_V2_M3,
                weights_file="model.safetensors",
                loader=LOADER_FLAG_RERANKER,
                max_length=512,
                score_scale=CROSS_ENCODER,
                score_transform="sigmoid of the single logit (FlagReranker.compute_score normalize=True)",
                license="apache-2.0",
                license_source="hub card metadata at the pinned revision",
                notes=(
                    "Incumbent (cfg.reranker_model). XLM-RoBERTa-large cross-encoder, 568M parameters, "
                    "multilingual. The pinned revision was the hub's main on 2026-09-25 and the only "
                    "cached revision. On CPU FlagEmbedding runs it in fp32 whatever use_fp16 says."
                ),
            ),
            # --- Wave 6 C2 challengers (P2-9); medcpt ranks the public PubMed search since 2026-12-18 ---
            RerankerSpec(
                spec_id="medcpt-cross-encoder",
                role=ROLE_BIOMEDICAL,
                pin=_MEDCPT_CROSS_ENCODER,
                weights_file="pytorch_model.bin",
                loader=LOADER_SEQUENCE_CLASSIFICATION,
                max_length=512,
                score_scale=CROSS_ENCODER,
                score_transform="sigmoid of the single logit",
                license="other: public-domain (hub card metadata license_name); the linked LICENSE file is empty",
                license_source=(
                    "hub card README.md at the pinned revision, sha256 "
                    "8ab1ceed3beea346789e0b9cd7e04d6373dcf8b738fb63b996c7d97bb25df2ec; LICENSE file 0 bytes; "
                    "recorded in LICENSES.md (dev-benchmark ruling 7)"
                ),
                notes=(
                    "Biomedical challenger: PubMedBERT cross-encoder (110M) trained on PubMed search logs, the "
                    "reranking stage of MedCPT. Query and article are passed as a text pair truncated to 512 "
                    "tokens (the card's usage). Since the dev-benchmark rulings (2026-12-18) it ranks the public PubMed search (mao.public_search.rerank, which sets its own shorter length); the card's public-domain notice is in LICENSES.md."
                ),
            ),
            RerankerSpec(
                spec_id="minilm-l6-msmarco",
                role=ROLE_LOW_COST,
                pin=_MINILM_L6_MSMARCO,
                weights_file="model.safetensors",
                loader=LOADER_SEQUENCE_CLASSIFICATION,
                max_length=512,
                score_scale=CROSS_ENCODER,
                score_transform="sigmoid of the single logit",
                license="apache-2.0",
                license_source="hub card metadata at the pinned revision",
                notes=(
                    "General low-cost challenger: 6-layer MiniLM (22M) trained on MS MARCO passages. Tests "
                    "whether reranking quality survives at a small fraction of the incumbent's CPU cost (the "
                    "incumbent is ~96% of measured query time, R-54)."
                ),
            ),
            # --- Wave 7 W70 freshness challenger (P2-12): benchmark-only, never loaded by production ---
            RerankerSpec(
                spec_id="ettin-reranker-32m",
                role=ROLE_FRESHNESS,
                pin=_ETTIN_RERANKER_32M,
                weights_file="model.safetensors",
                loader=LOADER_ST_CROSS_ENCODER,
                max_length=512,
                score_scale=CROSS_ENCODER,
                score_transform="sigmoid (float64) of the CrossEncoder's single raw logit",
                license="apache-2.0",
                license_source="hub card metadata at the pinned revision (license: apache-2.0)",
                notes=(
                    "W7 freshness challenger: ModernBERT-based cross-encoder (32.8M), released 2026-05-19, "
                    "reported above bge-reranker-v2-m3 on MTEB(eng,v2). 8,192-token context, but scored at 512 "
                    "like the others: a planning probe measured ~0.18 s/pair at 512 and ~8 s/pair at 7,999 "
                    "tokens on this CPU, so whole-document context is not servable here. Its tokenizer_config "
                    "names a transformers-v5 class; the loader reads the same tokenizer.json through "
                    "PreTrainedTokenizerFast (card example order reproduced in fp32)."
                ),
            ),
        )
    }
)

INCUMBENT_SPEC_ID = "bge-reranker-v2-m3"
UNPINNED = "unpinned"

#: P2-9's candidate classes not taken, with the reason (W6 resolution R10).
DECLINED: tuple[Mapping[str, str], ...] = (
    {
        "candidate_class": "llm-reranking",
        "reason": "sends query and evidence to a network LLM: a new egress/trust surface and a per-query cost; "
                  "P2-9 admits it only as an expensive benchmark, and LLM benchmarking is P2-13's",
    },
    {
        "candidate_class": "llm-based cross-encoder",
        "reason": "e.g. bge-reranker-v2-gemma (2B+): the 568M incumbent already costs ~3.4 s per pair on this "
                  "GPU-less host, so a 2B+ reranker is infeasible here (S3)",
    },
    {
        "candidate_class": "late-interaction",
        "reason": "declined at P2-5 (per-token vectors, index size and CPU cost); not a cross-encoder",
    },
)


def get_spec(spec_id: str) -> RerankerSpec:
    try:
        return REGISTRY[spec_id]
    except KeyError:
        raise RerankerRegistryError(
            f"{spec_id!r} is not a registered reranker spec; registered: {sorted(REGISTRY)}"
        ) from None


def spec_for_model(model_id: str) -> RerankerSpec:
    """The registered spec whose pinned repository is *model_id*, or refuse."""
    for spec in REGISTRY.values():
        if spec.model_id == model_id:
            return spec
    raise RerankerRegistryError(
        f"{model_id!r} is not a registered reranker; registered models: "
        f"{sorted(s.model_id for s in REGISTRY.values())}. A reranker with no pinned revision "
        "would be whatever the hub's main points at when the process starts (W5-R49b)."
    )


def pinned_revision(model_id: str) -> str:
    """The exact revision *model_id* is pinned to, or ``"unpinned"`` when it has no entry.

    For run records and cache keys, which must say what ran rather than refuse:
    the load path itself refuses an unpinned model (:func:`spec_for_model`).
    """
    try:
        return spec_for_model(model_id).pin.revision
    except RerankerRegistryError:
        return UNPINNED


def pinned_snapshot(repo_id: str, revision: str) -> Path:
    """The local snapshot of *repo_id* at exactly *revision* (downloaded if absent).

    Same cache and download semantics as loading by name had - the configured HF
    cache, a download when missing - but at one commit instead of ``main``.
    """
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id, revision=revision))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_reranker_snapshot(spec: RerankerSpec, resolve: FileResolver) -> Path:
    """The local snapshot for *spec*, after checking its weight file's sha256.

    Benchmark tooling only. The caller supplies the resolver (the embedding
    registry's cache-only ``hub_cache_resolver``/``resolver_at``): this module is on
    the query path and must not name that registry, which reaches the artifact
    resolver (R-18).
    """
    weights = resolve(spec.pin.model_id, spec.weights_file, spec.pin.revision)
    actual = _sha256_file(weights)
    if actual != spec.pin.weights_sha256:
        raise RerankerRegistryError(
            f"{spec.model_id}@{spec.pin.revision[:12]}: {spec.weights_file} hashes to {actual}, the "
            f"registry pins {spec.pin.weights_sha256}. Refusing to score with weights that are not "
            "the pinned ones."
        )
    return weights.parent


__all__ = [
    "DECLINED",
    "INCUMBENT_SPEC_ID",
    "LOADER_FLAG_RERANKER",
    "LOADER_SEQUENCE_CLASSIFICATION",
    "REGISTRY",
    "REGISTRY_VERSION",
    "UNPINNED",
    "RerankerPin",
    "RerankerRegistryError",
    "RerankerSpec",
    "get_spec",
    "pinned_revision",
    "pinned_snapshot",
    "spec_for_model",
    "verified_reranker_snapshot",
]
