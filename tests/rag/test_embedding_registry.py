"""P2-5: the EmbeddingRegistry pins every encoder exactly and refuses the wrong bytes."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from mao.artifacts.index_manifest import shipped_index_manifest
from mao.rag import embedding_registry as reg
from mao.rag.embedding_registry import (
    DECLINED,
    INCUMBENT_SPEC_ID,
    REGISTRY,
    EmbeddingRegistryError,
    EncoderPin,
    get_spec,
    verified_snapshot,
)
from scripts.dense_encoders import load_encoder


def test_the_challenger_set_is_deliberately_small() -> None:
    assert set(REGISTRY) == {"pubmedbert-base", "bge-base", "medcpt"}
    roles = {spec.role for spec in REGISTRY.values()}
    assert roles == {reg.ROLE_INCUMBENT, reg.ROLE_GENERAL, reg.ROLE_BIOMEDICAL}
    declined = {d["candidate_class"] for d in DECLINED}
    assert {"multilingual", "late-interaction / multi-vector"} <= declined
    freshness = [d for d in DECLINED if d["candidate_class"].startswith("2025-2026")]
    assert len(declined) == 3 and len(freshness) == 1 and "P2-14" in freshness[0]["reason"]  # W7 freshness challenge


def test_the_incumbent_is_the_shipped_manifests_model_at_the_shipped_revision() -> None:
    spec = get_spec(INCUMBENT_SPEC_ID)
    model = shipped_index_manifest("vector").model
    assert model is not None
    assert (spec.document.model_id, spec.document.revision, spec.dimension) == (
        model.model_id, model.revision, model.dimension)


@pytest.mark.parametrize("spec_id", sorted(REGISTRY))
def test_every_entry_is_pinned_and_licensed(spec_id: str) -> None:
    spec = get_spec(spec_id)
    for pin in (spec.document, spec.query):
        assert len(pin.revision) == 40 and len(pin.weights_sha256) == 64
    assert spec.license and spec.license_source
    identity = spec.identity()
    assert identity.revision == spec.document.revision and identity.query_revision == spec.query.revision
    assert "{text}" in spec.query_format and "{text}" in spec.document_format


def test_promotion_compatibility_with_embed_query_is_stated() -> None:
    """R-21/R-22: only a symmetric, prefix-free model is a drop-in behind embed_query."""
    assert get_spec("pubmedbert-base").embed_query_compatible
    assert not get_spec("bge-base").embed_query_compatible   # query instruction prefix
    assert not get_spec("medcpt").embed_query_compatible     # separate query tower
    assert not get_spec("medcpt").symmetric


def test_an_unregistered_encoder_is_refused() -> None:
    with pytest.raises(EmbeddingRegistryError, match="not a registered encoder"):
        get_spec("sentence-transformers/all-MiniLM-L6-v2")


@pytest.mark.parametrize("revision", ["main", "unpinned", "v1.5"])
def test_a_floating_revision_cannot_be_registered(revision: str) -> None:
    with pytest.raises(EmbeddingRegistryError, match="40-hex"):
        EncoderPin("org/model", revision, "0" * 64)


def test_weights_whose_bytes_differ_are_refused_before_any_model_is_built(tmp_path: Path) -> None:
    fake = tmp_path / "snap" / reg.WEIGHTS_FILE
    fake.parent.mkdir()
    fake.write_bytes(b"not the pinned weights")
    with pytest.raises(EmbeddingRegistryError, match="hashes to"):
        load_encoder("pubmedbert-base", resolve=lambda repo, name, rev: fake)


def test_matching_weights_resolve_to_their_snapshot(tmp_path: Path) -> None:
    payload = b"weights"
    fake = tmp_path / "snap" / reg.WEIGHTS_FILE
    fake.parent.mkdir()
    fake.write_bytes(payload)
    pin = EncoderPin("org/model", "c" * 40, hashlib.sha256(payload).hexdigest())
    seen: list[tuple[str, str, str]] = []
    assert verified_snapshot(pin, lambda repo, name, rev: seen.append((repo, name, rev)) or fake) == fake.parent
    assert seen == [("org/model", reg.WEIGHTS_FILE, "c" * 40)]


def test_the_cache_resolver_never_fetches(tmp_path: Path) -> None:
    with pytest.raises(EmbeddingRegistryError, match="not in the local cache"):
        reg.hub_cache_resolver("org/does-not-exist", reg.WEIGHTS_FILE, "d" * 40, cache_dir=tmp_path)
