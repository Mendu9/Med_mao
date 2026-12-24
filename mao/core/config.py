"""Central configuration loaded from environment variables.

Model selection is NOT owned here. `mao.providers.registry` binds capability
roles to concrete models; the module-level aliases at the bottom of this file
are thin, backwards-compatible views onto those bindings. Safety thresholds are
likewise owned by `mao.safety.policy`.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

from mao.core.workspace import qualify_collection
from mao.providers.gateway import model_id_for
from mao.providers.registry import ModelRole

load_dotenv(Path(__file__).parent.parent.parent / ".env")


@dataclass(frozen=True)
class MAOConfig:
    # Provider credential. Model *ids* come from the ModelRegistry, not from here.
    groq_api_key: str   = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str     = field(default_factory=lambda: model_id_for(ModelRole.GENERAL_SYNTHESIS))
    groq_judge_model: str = field(default_factory=lambda: model_id_for(ModelRole.SAFETY_JUDGE))

    # Embeddings (sentence-transformers, local, no API key)
    # NeuML/pubmedbert-base-embeddings: 768-dim, trained on PubMed, far better biomedical recall
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "NeuML/pubmedbert-base-embeddings"))
    embed_dim: int   = field(default_factory=lambda: int(os.getenv("EMBED_DIM", "768")))

    # Reranker
    reranker_model: str = field(default_factory=lambda: os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"))
    reranker_top_n: int = field(default_factory=lambda: int(os.getenv("RERANKER_TOP_N", "80")))
    reranker_top_k: int = field(default_factory=lambda: int(os.getenv("RERANKER_TOP_K", "10")))

    # ChromaDB
    #
    # Audit §7.1: `mao_knowledge` is ONE name for every backend and every
    # worktree, and a git worktree isolates files, not a database server. The
    # name is put through `qualify_collection` HERE — where a collection name
    # enters the process — rather than at any one consumer, so the health probe,
    # the mirror, the eval audit and `vector_store.collection_name()` are all
    # isolated by one act instead of by four that must agree. In the primary
    # checkout it appends nothing, so production and the incumbent baseline go
    # on addressing `mao_knowledge`.
    chroma_host: str       = field(default_factory=lambda: os.getenv("CHROMA_HOST", "localhost"))
    chroma_port: int       = field(default_factory=lambda: int(os.getenv("CHROMA_PORT", "8000")))
    chroma_collection: str = field(default_factory=lambda: qualify_collection(os.getenv("CHROMA_COLLECTION", "mao_knowledge")))

    # Qdrant (cloud mirror for deployment)
    qdrant_url: str | None      = field(default_factory=lambda: os.getenv("QDRANT_CLUSTER_ENDPOINT") or None)
    qdrant_api_key: str | None  = field(default_factory=lambda: os.getenv("QDRANT_API_KEY") or None)
    qdrant_collection: str      = field(default_factory=lambda: qualify_collection(os.getenv("QDRANT_COLLECTION", "mao_knowledge")))

    # Vector backend: "qdrant" (default) | "chromadb" (local fallback)
    vector_backend: str = field(default_factory=lambda: os.getenv("VECTOR_BACKEND", "qdrant"))

    # Postgres (optional — for metrics only)
    postgres_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "postgresql://mao:mao@localhost:5432/mao"))

    # API
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8080")))

    # Paths
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", str(Path(__file__).parent.parent / "data"))))

    # Misc
    log_level: str          = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))


cfg = MAOConfig()

# ---------------------------------------------------------------------------
# Write-ingestion authorization — ADV15-11
#
# Deliberately NOT a field on `cfg`. `cfg` is a frozen dataclass built once at
# import, so a key configured or rotated after startup would never be seen —
# and the refusal branch that matters most, "no key configured", could not be
# exercised against the running app at all. A control whose fail-closed path is
# untestable is the same class of thing as a control that is not there.
# ---------------------------------------------------------------------------
INGEST_API_KEY_ENV = "MAO_INGEST_API_KEY"


def ingest_api_key() -> str:
    """The configured shared secret for corpus writes; empty when unconfigured."""
    return os.getenv(INGEST_API_KEY_ENV, "").strip()


# Token budget (per clinical call)
TOKEN_BUDGET: int = 32000

# Query cache TTL (seconds)
CACHE_TTL: int = 300

# ---------------------------------------------------------------------------
# Legacy model aliases.
#
# Kept so existing imports keep working, but they are now *views* onto role
# bindings in mao.providers.registry. Prefer `model_id_for(ModelRole.X)` in new
# code. Overriding a role uses that role's own env var (MAO_MODEL_<ROLE>);
# there is no nested getenv chain a generic GROQ_MODEL could hijack (P1-17).
# ---------------------------------------------------------------------------
FAST_MODEL: str = model_id_for(ModelRole.GENERAL_SYNTHESIS)
CLINICAL_MODEL: str = model_id_for(ModelRole.CLINICAL_SYNTHESIS)

# Council
#
# COUNCIL_MAX_TOKENS is the budget for the VERDICT — "VERDICT: PASS" plus one
# sentence, measured at 38-52 tokens. The bound model's analysis channel is paid
# for separately by the gateway from the model record's declared reasoning
# overhead, so this number no longer has to guess at how much a model thinks.
COUNCIL_MAX_TOKENS: int = 200

# Must exceed `retry.MAX_RATE_LIMIT_WAIT_SECONDS` plus the call itself, or the
# council's own timeout cancels a member that is correctly waiting out a burst
# rate limit — and a cancelled member fails closed, so the timeout would turn a
# recoverable 429 into a withheld clinical answer.
COUNCIL_TIMEOUT_SECONDS: float = 120.0

# Groq free-tier limits per model, (tokens a minute, tokens a day), from its rate-limits page on
# 2026-12-10. None is "not stated". The safeguard model's minute figure was also read from a live 429.
# Nothing enforces these: the provider does. They exist so that sizing is not done from prose.
PROVIDER_LIMITS: dict[str, tuple[int, int | None]] = {
    "openai/gpt-oss-safeguard-20b": (2_000, None),
    "openai/gpt-oss-20b": (8_000, 200_000),
    "qwen/qwen3.8-27b": (8_000, 200_000),
}

# NLI — a local cross-encoder, not a provider-routed role
NLI_MODEL: str = "cross-encoder/nli-deberta-v3-small"
# The exact commit the release was measured with (P04C). The image ships it; see mao/eval/nli_checker.py.
NLI_MODEL_REVISION: str = "fa2804872c3b4bd748f38c0185cc85775361e735"
NLI_ENTAILMENT_THRESHOLD: float = 0.75

# ---------------------------------------------------------------------------
# Safety thresholds are owned by mao.safety.policy. Re-export them here only
# when something outside the policy package needs one — change them in the
# policy, never here.
#
# `MRI_CONFIDENCE_GATE` was the only re-export and it is gone with the MRI
# workflow (M-3), along with the `mri_confidence_gate` policy field it read.
# ---------------------------------------------------------------------------
