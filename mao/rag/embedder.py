"""
mao/rag/embedder.py — sentence-transformers embeddings (local, no API key).
Model: configured via EMBED_MODEL env var (default: NeuML/pubmedbert-base-embeddings, 768-dim).
"""
from __future__ import annotations
import logging
from typing import TYPE_CHECKING

from mao.core.config import cfg

if TYPE_CHECKING:  # verification only; the runtime import stays inside the function
    from mao.artifacts.index_manifest import IndexManifest

logger = logging.getLogger(__name__)
_model = None


def get_embedding_model():
    """The process-wide sentence-transformer instance.

    Public because it is the single owner: `mao.rag.chunker` needs the same
    model for boundary similarity, and building its own meant loading the same
    weights into memory a second time.
    """
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        verify_model_against_index_manifest(cfg.embed_model)
        revision = pinned_model_revision()
        logger.info("Loading embedding model: %s @ %s", cfg.embed_model, revision or "unpinned")
        if revision is None:
            _model = SentenceTransformer(cfg.embed_model)
        else:
            _model = SentenceTransformer(cfg.embed_model, revision=revision)
    return _model


def pinned_model_revision(*, manifest: "IndexManifest | None" = None) -> str | None:
    """The exact model revision ``manifests/index.manifest.json`` pins, or None if unpinned.

    R-49. Loading a model by name alone takes whatever the hub's ``main`` points
    at today, so the query space can move under a collection embedded at another
    revision — at the same dimension, where nothing downstream can see it. A
    pinned manifest is therefore never loaded by name alone. ``"unpinned"`` is
    still accepted (it states the gap rather than hiding it) for a manifest
    written before the pin existed.
    """
    from mao.artifacts.index_manifest import shipped_index_manifest

    pinned = shipped_index_manifest("vector") if manifest is None else manifest
    if pinned.model is None:  # pragma: no cover - the parser requires a model for a vector index
        return None
    revision = pinned.model.revision
    return None if revision == "unpinned" else revision


def verify_model_against_index_manifest(
    model_id: str, *, manifest: "IndexManifest | None" = None
) -> None:
    """Refuse a model that is not the one ``manifests/index.manifest.json`` declares.

    C6's vector manifest is the one whose *checksum* can prove nothing: the index
    is a live collection, so its contents are whatever the server holds. What can
    still be enforced is its **identity**, and the identity of a vector index is
    the model that produced it. This is the one place that identity is
    established — one model per process, loaded once — so it is where the manifest
    is checked, rather than on each write, where a mismatch has already happened.

    The failure it prevents is silent: change ``EMBED_MODEL`` without re-embedding
    and every subsequent write lands vectors from a different space into the same
    collection. Nothing downstream can detect that, because both spaces are just
    lists of floats of a plausible length.

    Remedy when this fires: re-embed the corpus and regenerate the manifest
    (``python -m scripts.write_index_manifests``), or set ``EMBED_MODEL`` back.
    """
    from mao.artifacts.index_manifest import shipped_index_manifest, verify_declared_identity

    pinned = shipped_index_manifest("vector") if manifest is None else manifest
    verify_declared_identity(pinned, {"model_id": model_id})


def _get_model():
    """Internal alias retained for existing call sites in this module."""
    return get_embedding_model()


def embed_query(text: str) -> list[float]:
    # .flatten() ensures 1-D output even when the model returns a 2-D array for a single string
    return _get_model().encode(text, convert_to_numpy=True).flatten().tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    return _get_model().encode(texts, convert_to_numpy=True).tolist()
