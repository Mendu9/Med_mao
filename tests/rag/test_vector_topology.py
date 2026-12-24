"""P2-7: the collection contract, identity-addressed naming, replay and verification.

Every test runs against Qdrant *local mode* (``QdrantClient(":memory:")``): no
server, no network, and no chance of touching the shared cluster (R-52).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

qdrant_client = pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient, models  # noqa: E402

from mao.rag.contracts import ChunkRef  # noqa: E402
from mao.rag.dense_index import (  # noqa: E402
    ChunkSetIdentity,
    DenseIndexIdentity,
    EmbeddingIdentity,
    write_artifact,
)
from mao.rag.vector_store import point_id_for  # noqa: E402
from mao.rag.vector_topology import (  # noqa: E402
    IDENTITY_SEPARATOR,
    PAYLOAD_FIELDS,
    CollectionContract,
    TopologyError,
    ann_recall_against_exact,
    audit_collection,
    candidate_collection_name,
    compare_config,
    create_collection,
    observed_config,
    payload_for,
    point_ids,
    point_key,
    replay,
    require_candidate_name,
    verify_collection,
)

REPO = Path(__file__).resolve().parents[2]
BASE = "mao_knowledge_wt_testbase"
SERVED = "mao_knowledge"
CHUNKER = "fixed-words@1.0.0/overlap_words=0,window_words=4"
DIM = 8
TEXTS = {f"PMC{i}": f"document {i} " * 5 for i in range(40)}


def _embedding(revision: str = "a" * 40) -> EmbeddingIdentity:
    return EmbeddingIdentity(
        model_id="org/model", revision=revision, weights_sha256="2" * 64, query_model_id="org/model",
        query_revision=revision, query_weights_sha256="2" * 64, pooling="mean", normalization="l2",
        dimension=DIM, max_seq_length=512, document_format="{text}", query_format="{text}",
    )


def _refs() -> tuple[ChunkRef, ...]:
    return tuple(
        ChunkRef.create(doc_id=doc, doc_sha256=hashlib.sha256(text.encode()).hexdigest(), span=(0, 10),
                        chunker_id=CHUNKER, doc_char_count=len(text))
        for doc, text in TEXTS.items()
    )


def _artifact(root: Path, revision: str = "a" * 40, seed: int = 3):
    refs = _refs()
    identity = DenseIndexIdentity(
        embedding=_embedding(revision),
        chunks=ChunkSetIdentity.from_refs(refs, corpus_revision="5" * 40, documents_sha256="1" * 64),
    )
    matrix = np.random.default_rng(seed).standard_normal((len(refs), DIM)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return write_artifact(root, identity, refs, matrix)


def _text(ref: ChunkRef) -> str:
    return ref.text_from(TEXTS[ref.doc_id])


@pytest.fixture()
def client() -> QdrantClient:
    return QdrantClient(":memory:")


@pytest.fixture()
def artifact(tmp_path: Path):
    return _artifact(tmp_path / "a")


def _name(artifact) -> str:
    return candidate_collection_name(artifact.identity, base=BASE)


# --- naming ------------------------------------------------------------------


def test_candidate_names_are_identity_addressed_under_the_qualified_base(artifact) -> None:
    name = _name(artifact)
    assert name == f"{BASE}{IDENTITY_SEPARATOR}{artifact.identity.short}"
    require_candidate_name(name, artifact.identity, served=SERVED)


@pytest.mark.parametrize("bad", [SERVED, BASE, "mao_knowledge__dx_000000000000"])
def test_the_served_unsuffixed_and_foreign_names_are_refused(artifact, bad: str) -> None:
    with pytest.raises(TopologyError):
        require_candidate_name(bad, artifact.identity, served=SERVED)


def test_the_default_base_is_the_workspace_qualified_collection(artifact, monkeypatch) -> None:
    from mao.rag import vector_topology

    monkeypatch.setattr(vector_topology, "collection_name", lambda backend=None: "mao_knowledge_wt_abcd1234")
    assert candidate_collection_name(artifact.identity).startswith("mao_knowledge_wt_abcd1234__dx_")


# --- replay and verification -------------------------------------------------


def test_replay_creates_verifies_and_is_idempotent(client, artifact) -> None:
    name = _name(artifact)
    first = replay(artifact, client, name, _text, served=SERVED, batch_size=7, sample=1000)
    assert first.created and first.upserted == artifact.n_rows
    report = first.verification
    assert report.points == report.points_with_identity == artifact.n_rows
    assert report.sampled == artifact.n_rows and report.max_abs_vector_diff <= 1e-6
    again = replay(artifact, client, name, _text, served=SERVED)
    assert not again.created and again.verification.points == artifact.n_rows
    assert again.upserted == 0  # a verified collection is not written again


def test_an_interrupted_replay_is_resumed(client, artifact) -> None:
    name = _name(artifact)
    replay(artifact, client, name, _text, served=SERVED)
    client.delete(name, points_selector=models.PointIdsList(points=point_ids(artifact.refs)[:5]))
    resumed = replay(artifact, client, name, _text, served=SERVED, sample=1000)
    assert resumed.upserted == artifact.n_rows and resumed.verification.points == artifact.n_rows
    assert [c.name for c in client.get_collections().collections] == [name]


def test_every_point_carries_its_c2_identity_and_the_write_path_keys(client, artifact) -> None:
    name = _name(artifact)
    replay(artifact, client, name, _text, served=SERVED)
    ref = artifact.refs[5]
    (record,) = client.retrieve(name, ids=[point_id_for(point_key(ref))], with_payload=True)
    assert set(record.payload) == set(PAYLOAD_FIELDS)
    assert record.payload == payload_for(ref, _text(ref), artifact.identity.digest)


def test_another_model_revision_at_equal_dimension_is_refused(client, artifact, tmp_path) -> None:
    other = _artifact(tmp_path / "b", revision="b" * 40)
    assert other.identity.embedding.dimension == artifact.identity.embedding.dimension
    assert other.refs == artifact.refs
    name = _name(artifact)
    replay(artifact, client, name, _text, served=SERVED)
    with pytest.raises(TopologyError, match="do not carry identity"):
        verify_collection(client, name, other)


def test_a_foreign_collection_under_a_candidate_name_is_refused_before_any_write(client, artifact, tmp_path) -> None:
    other = _artifact(tmp_path / "b", revision="b" * 40)
    squatted = _name(other)
    create_collection(client, squatted, CollectionContract.for_identity(other.identity))
    client.upsert(squatted, points=[models.PointStruct(
        id=1, vector=artifact.vectors[0].tolist(), payload={"index_identity": artifact.identity.digest})])
    with pytest.raises(TopologyError, match="foreign point"):
        replay(other, client, squatted, _text, served=SERVED)
    assert client.count(squatted).count == 1


def test_a_config_that_is_not_the_contract_is_refused(client, artifact) -> None:
    name = _name(artifact)
    client.create_collection(name, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.EUCLID))
    with pytest.raises(TopologyError, match="distance"):
        replay(artifact, client, name, _text, served=SERVED)


def test_a_tampered_stored_vector_or_payload_is_refused(client, artifact) -> None:
    name = _name(artifact)
    replay(artifact, client, name, _text, served=SERVED)
    ref = artifact.refs[3]
    moved = artifact.vectors[4].tolist()
    client.upsert(name, points=[models.PointStruct(id=point_id_for(point_key(ref)), vector=moved,
                                                   payload=payload_for(ref, _text(ref), artifact.identity.digest))])
    with pytest.raises(TopologyError, match="differs from its artifact row"):
        verify_collection(client, name, artifact, _text, sample=1000)


def test_a_missing_point_is_refused(client, artifact) -> None:
    name = _name(artifact)
    replay(artifact, client, name, _text, served=SERVED)
    client.delete(name, points_selector=models.PointIdsList(points=[point_ids(artifact.refs)[0]]))
    with pytest.raises(TopologyError, match="points, the artifact has"):
        verify_collection(client, name, artifact, _text, sample=1000)


def test_point_ids_are_deterministic_and_collision_checked(artifact) -> None:
    assert point_ids(artifact.refs) == [point_id_for(f"{r.chunk_id}|{r.doc_id}") for r in artifact.refs]
    with pytest.raises(TopologyError, match="same point id"):
        point_ids(artifact.refs + artifact.refs[:1])


# --- contract, config and measurement ----------------------------------------


def test_the_contract_records_the_live_cluster_topology() -> None:
    contract = CollectionContract(identity_digest="0" * 64, dimension=768)
    expected = contract.expected_config()
    assert (expected["distance"], expected["hnsw_m"], expected["hnsw_ef_construct"]) == ("Cosine", 16, 100)
    assert expected["quantization"] is None and expected["on_disk_payload"] is True
    assert expected["shard_number"] == expected["replication_factor"] == 1
    assert json.loads(json.dumps(contract.as_dict()))["payload_indexes"] == {"doc_id": "keyword",
                                                                               "index_identity": "keyword"}


def test_unreported_fields_are_listed_not_silently_passed(client, artifact) -> None:
    name = _name(artifact)
    replay(artifact, client, name, _text, served=SERVED)
    observed = observed_config(client, name)
    mismatches, unreported = compare_config(CollectionContract.for_identity(artifact.identity), observed)
    assert mismatches == []
    assert set(unreported) <= {"on_disk_payload", "shard_number", "replication_factor"}
    wrong = replace(CollectionContract.for_identity(artifact.identity), hnsw_m=32)
    assert any("hnsw_m" in m for m in compare_config(wrong, observed)[0])


def test_ann_recall_is_measured_against_exact_search(client, artifact) -> None:
    name = _name(artifact)
    replay(artifact, client, name, _text, served=SERVED)
    queries = [artifact.vectors[i] + 0.01 for i in range(5)]
    result = ann_recall_against_exact(client, name, artifact, queries, ks=(3, 10))
    assert result["queries"] == 5
    assert result["recall_at_3"]["mean"] == pytest.approx(1.0)  # local mode searches exactly
    assert result["recall_at_10"]["min"] == pytest.approx(1.0)


def test_the_audit_reports_a_collection_that_is_not_its_declared_identity(client) -> None:
    name = "legacy"
    client.create_collection(name, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    client.upsert(name, points=[
        models.PointStruct(id=1, vector=[1.0] * DIM, payload={"chunk_id": "a" * 32, "source": "pmc:PMC1", "text": "x"}),
        models.PointStruct(id=2, vector=[1.0] * DIM, payload={"chunk_id": "b" * 32, "source": "stray.pdf", "text": "y"}),
    ])
    audit = audit_collection(client, name, admitted_doc_ids={"PMC1", "PMC2"},
                             declared={"chunker_id": "whole-document@1.0.0", "corpus_revision": "5" * 40})
    assert audit["points"] == 2 and audit["c2_chunk_id_points"] == 0
    assert audit["documents_in_pinned_corpus"] == 1 and audit["admitted_documents_absent"] == 1
    assert audit["matches_declared_identity"] is False and len(audit["findings"]) == 3
    assert "text" not in audit["payload_key_coverage"]
