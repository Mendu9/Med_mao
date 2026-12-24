"""P2-12 (W7): the hybrid replay, its verification and the alias switch - on Qdrant local mode only."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

qdrant_client = pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient  # noqa: E402

from mao.rag.hybrid_index import HybridIdentity, SparseVector, document_vector  # noqa: E402
from mao.rag.retrieval.tokenize import INCUMBENT_TOKENIZER_ID, get_tokenizer  # noqa: E402
from mao.rag.vector_topology import (  # noqa: E402
    TopologyError,
    alias_target,
    hybrid_collection_name,
    point_alias,
    replay_hybrid,
    require_hybrid_name,
    verify_hybrid_collection,
)
from tests.rag.test_vector_topology import BASE, SERVED, TEXTS, _artifact  # noqa: E402


def _inputs(tmp_path: Path):
    artifact = _artifact(tmp_path)
    texts = [TEXTS[ref.doc_id][:10] for ref in artifact.refs]  # the fixture's spans are (0, 10)
    identity, vocab = HybridIdentity.derive(artifact.identity.digest, texts, tokenizer_id=INCUMBENT_TOKENIZER_ID,
                                            k1=1.5, b=0.75)
    tokenize = get_tokenizer(INCUMBENT_TOKENIZER_ID)
    vectors = [document_vector(tokenize(t), vocab, avgdl=identity.avgdl, k1=1.5, b=0.75) for t in texts]
    text_of = {(r.chunk_id, r.doc_id): t for r, t in zip(artifact.refs, texts, strict=True)}
    return artifact, identity, vectors, (lambda ref: text_of[(ref.chunk_id, ref.doc_id)])


@pytest.fixture()
def client() -> QdrantClient:
    return QdrantClient(":memory:")


def test_a_replay_verifies_and_a_second_replay_writes_nothing(tmp_path: Path, client: QdrantClient) -> None:
    artifact, identity, vectors, text_for = _inputs(tmp_path)
    name = hybrid_collection_name(identity.digest, base=BASE)
    first = replay_hybrid(artifact, identity.digest, vectors, client, name, text_for, served=SERVED)
    assert first["created"] and first["upserted"] == artifact.n_rows
    assert first["verification"]["points_with_hybrid_identity"] == artifact.n_rows
    second = replay_hybrid(artifact, identity.digest, vectors, client, name, text_for, served=SERVED)
    assert second["upserted"] == 0 and not second["created"]


def test_verification_refuses_sparse_vectors_that_are_not_the_derivation(tmp_path: Path, client: QdrantClient) -> None:
    artifact, identity, vectors, text_for = _inputs(tmp_path)
    name = hybrid_collection_name(identity.digest, base=BASE)
    replay_hybrid(artifact, identity.digest, vectors, client, name, text_for, served=SERVED)
    tampered = list(vectors)
    tampered[0] = SparseVector(indices=vectors[0].indices, values=tuple(v + 0.5 for v in vectors[0].values))
    with pytest.raises(TopologyError, match="sparse"):
        verify_hybrid_collection(client, name, artifact, identity.digest, tampered, text_for, sample=artifact.n_rows)


def test_verification_refuses_another_hybrid_identity(tmp_path: Path, client: QdrantClient) -> None:
    artifact, identity, vectors, text_for = _inputs(tmp_path)
    name = hybrid_collection_name(identity.digest, base=BASE)
    replay_hybrid(artifact, identity.digest, vectors, client, name, text_for, served=SERVED)
    other = replace(identity, k1=2.0).digest
    with pytest.raises(TopologyError, match="hybrid identity"):
        verify_hybrid_collection(client, name, artifact, other, vectors, text_for)


def test_the_served_name_and_foreign_names_are_refused(tmp_path: Path, client: QdrantClient) -> None:
    artifact, identity, vectors, text_for = _inputs(tmp_path)
    with pytest.raises(TopologyError):
        require_hybrid_name(SERVED, identity.digest, served=SERVED)
    with pytest.raises(TopologyError):
        replay_hybrid(artifact, identity.digest, vectors, client, f"{BASE}__hx_000000000000", text_for, served=SERVED)


class TestTheAlias:
    def _replayed(self, tmp_path: Path, client: QdrantClient) -> str:
        artifact, identity, vectors, text_for = _inputs(tmp_path)
        name = hybrid_collection_name(identity.digest, base=BASE)
        replay_hybrid(artifact, identity.digest, vectors, client, name, text_for, served=SERVED)
        return name

    def test_it_points_repoints_and_reports_the_previous_target(self, tmp_path: Path, client: QdrantClient) -> None:
        name = self._replayed(tmp_path, client)
        client.create_collection(f"{BASE}__dx_aaaaaaaaaaaa", vectors_config={})
        assert point_alias(client, "mao_retrieval", name, served=SERVED) is None
        assert alias_target(client, "mao_retrieval") == name
        assert point_alias(client, "mao_retrieval", f"{BASE}__dx_aaaaaaaaaaaa", served=SERVED) == name
        assert alias_target(client, "mao_retrieval") == f"{BASE}__dx_aaaaaaaaaaaa"

    def test_it_never_points_at_the_legacy_collection_or_shadows_a_collection(
        self, tmp_path: Path, client: QdrantClient
    ) -> None:
        name = self._replayed(tmp_path, client)
        client.create_collection(SERVED, vectors_config={})
        with pytest.raises(TopologyError, match="identity-addressed"):
            point_alias(client, "mao_retrieval", SERVED, served=SERVED)
        with pytest.raises(TopologyError, match="shadow"):
            point_alias(client, SERVED, name, served=SERVED)
        with pytest.raises(TopologyError, match="does not exist"):
            point_alias(client, "mao_retrieval", f"{BASE}__hx_ffffffffffff", served=SERVED)
