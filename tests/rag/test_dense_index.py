"""W50: the dense-index artifact interface B1 builds and B2 replays."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mao.artifacts.index_manifest import digest_of_items
from mao.rag.contracts import ChunkRef
from mao.rag.dense_index import (
    CHUNKS_FILE,
    IDENTITY_FILE,
    VECTORS_FILE,
    ChunkSetIdentity,
    DenseIndexError,
    DenseIndexIdentity,
    EmbeddingIdentity,
    artifact_root,
    iter_artifacts,
    load_artifact,
    verify_artifact,
    write_artifact,
)

REV_A = "a" * 40
REV_B = "b" * 40
CORPUS_REV = "5a74767a457d2c07fdb116d0070f3ffe65d84338"
DOCS_SHA = "1" * 64
CHUNKER = "fixed-words@1.0.0/overlap_words=0,window_words=4"


def _embedding(revision: str = REV_A, dimension: int = 4) -> EmbeddingIdentity:
    return EmbeddingIdentity(
        model_id="org/model",
        revision=revision,
        weights_sha256="2" * 64,
        query_model_id="org/model",
        query_revision=revision,
        query_weights_sha256="2" * 64,
        pooling="mean",
        normalization="l2",
        dimension=dimension,
        max_seq_length=512,
        document_format="{text}",
        query_format="{text}",
    )


def _refs(n: int = 5) -> tuple[ChunkRef, ...]:
    refs = []
    for i in range(n):
        doc_sha = hashlib.sha256(f"doc{i}".encode()).hexdigest()
        refs.append(
            ChunkRef.create(
                doc_id=f"PMC{i}", doc_sha256=doc_sha, span=(0, 10), chunker_id=CHUNKER, doc_char_count=10
            )
        )
    return tuple(refs)


def _vectors(n: int = 5, dimension: int = 4, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((n, dimension)).astype(np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def _identity(refs: tuple[ChunkRef, ...], embedding: EmbeddingIdentity | None = None) -> DenseIndexIdentity:
    return DenseIndexIdentity(
        embedding=embedding or _embedding(),
        chunks=ChunkSetIdentity.from_refs(refs, corpus_revision=CORPUS_REV, documents_sha256=DOCS_SHA),
    )


@pytest.fixture
def built(tmp_path: Path):
    refs = _refs()
    identity = _identity(refs)
    return write_artifact(tmp_path, identity, refs, _vectors()), identity, refs


def test_round_trip_is_verified_and_identity_addressed(built, tmp_path: Path) -> None:
    artifact, identity, refs = built
    assert artifact.directory == tmp_path / ("dx_" + identity.digest)
    loaded = load_artifact(artifact.directory, expected=identity)
    assert loaded.refs == refs
    assert np.array_equal(loaded.vectors, artifact.vectors)
    assert verify_artifact(artifact.directory) == identity.digest
    assert iter_artifacts(tmp_path) == (artifact.directory,)
    assert not loaded.vectors.flags.writeable


def test_identity_digest_is_canonical_and_stable() -> None:
    refs = _refs()
    one, two = _identity(refs), _identity(refs)
    assert one.digest == two.digest and len(one.digest) == 64
    assert one.short == one.digest[:12]
    assert DenseIndexIdentity.from_canonical(one.canonical()).digest == one.digest


@pytest.mark.parametrize(
    "change",
    [
        {"revision": REV_B, "query_revision": REV_B},
        {"weights_sha256": "3" * 64},
        {"pooling": "cls"},
        {"query_format": "query: {text}"},
        {"max_seq_length": 256},
    ],
)
def test_every_output_changing_field_moves_the_identity(change) -> None:
    refs = _refs()
    base = _identity(refs)
    moved = _identity(refs, replace(_embedding(), **change))
    assert moved.digest != base.digest


def test_rewrite_of_the_same_identity_is_idempotent(built, tmp_path: Path) -> None:
    artifact, identity, refs = built
    before = (artifact.directory / VECTORS_FILE).read_bytes()
    again = write_artifact(tmp_path, identity, refs, _vectors())
    assert again.directory == artifact.directory
    assert (artifact.directory / VECTORS_FILE).read_bytes() == before
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".staging")]


def test_a_second_build_with_different_vectors_is_refused_not_overwritten(built, tmp_path: Path) -> None:
    artifact, identity, refs = built
    before = (artifact.directory / VECTORS_FILE).read_bytes()
    with pytest.raises(DenseIndexError, match="not reproducible"):
        write_artifact(tmp_path, identity, refs, _vectors(seed=99))
    assert (artifact.directory / VECTORS_FILE).read_bytes() == before


def test_another_model_revision_at_equal_dimension_is_refused(built) -> None:
    artifact, _, refs = built
    other = _identity(refs, _embedding(revision=REV_B))
    with pytest.raises(DenseIndexError, match="embedding.query_revision|embedding.revision"):
        load_artifact(artifact.directory, expected=other)


def test_tampered_vectors_are_refused(built) -> None:
    artifact, _, _ = built
    path = artifact.directory / VECTORS_FILE
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(DenseIndexError, match="hashes to"):
        load_artifact(artifact.directory)


def test_tampered_chunks_are_refused(built) -> None:
    artifact, _, _ = built
    path = artifact.directory / CHUNKS_FILE
    path.write_text(path.read_text(encoding="utf-8").replace("PMC1", "PMC9"), encoding="utf-8")
    with pytest.raises(DenseIndexError, match="hashes to"):
        load_artifact(artifact.directory)


def test_identity_file_tampering_is_refused(built) -> None:
    artifact, _, _ = built
    path = artifact.directory / IDENTITY_FILE
    document = json.loads(path.read_text(encoding="utf-8"))
    document["identity"]["embedding"]["pooling"] = "cls"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(DenseIndexError, match="digests to"):
        load_artifact(artifact.directory)


def test_a_renamed_directory_is_refused(built, tmp_path: Path) -> None:
    artifact, _, _ = built
    moved = artifact.directory.rename(tmp_path / ("dx_" + "0" * 64))
    with pytest.raises(DenseIndexError, match="holds identity"):
        load_artifact(moved)
    with pytest.raises(DenseIndexError, match="not a dense-index directory"):
        load_artifact(tmp_path)


def test_row_and_chunk_mismatches_are_refused(tmp_path: Path) -> None:
    refs = _refs()
    identity = _identity(refs)
    with pytest.raises(DenseIndexError, match="shape"):
        write_artifact(tmp_path, identity, refs, _vectors(n=4))
    with pytest.raises(DenseIndexError, match="digest to"):
        write_artifact(tmp_path, identity, refs[:4] + _refs(6)[5:], _vectors())


def test_non_unit_or_non_finite_vectors_are_refused(tmp_path: Path) -> None:
    refs = _refs()
    identity = _identity(refs)
    with pytest.raises(DenseIndexError, match="norm"):
        write_artifact(tmp_path, identity, refs, _vectors() * 2.0)
    bad = _vectors()
    bad[0, 0] = np.nan
    with pytest.raises(DenseIndexError, match="NaN"):
        write_artifact(tmp_path, identity, refs, bad)


def test_a_foreign_chunker_row_is_refused(tmp_path: Path) -> None:
    refs = _refs()
    identity = _identity(refs)
    other = ChunkRef.create(
        doc_id="PMC4", doc_sha256=refs[4].doc_sha256, span=(0, 10),
        chunker_id="whole-document@1.0.0", doc_char_count=10,
    )
    with pytest.raises(DenseIndexError, match="cut by"):
        write_artifact(tmp_path, identity, refs[:4] + (other,), _vectors())


@pytest.mark.parametrize("revision", ["unpinned", "main", "a" * 39])
def test_a_floating_revision_cannot_name_an_index(revision: str) -> None:
    with pytest.raises(DenseIndexError, match="40-hex"):
        _embedding(revision=revision)


def test_exact_top_k_is_cosine_and_stable(built) -> None:
    artifact, _, _ = built
    query = artifact.vectors[2] * 3.0
    top = artifact.exact_top_k(query, 3)
    assert top[0][0] == 2 and top[0][1] == pytest.approx(1.0, abs=1e-6)
    scores = [score for _, score in top]
    assert scores == sorted(scores, reverse=True)
    tied = artifact.exact_top_k(np.zeros(4, dtype=np.float32) + 1.0, 5)
    assert len(tied) == 5
    with pytest.raises(DenseIndexError, match="dimension"):
        artifact.exact_top_k([1.0, 0.0], 1)


def test_chunk_set_identity_is_the_sorted_id_digest() -> None:
    refs = _refs()
    chunks = ChunkSetIdentity.from_refs(refs, corpus_revision=CORPUS_REV, documents_sha256=DOCS_SHA)
    assert chunks.chunk_digest == digest_of_items(r.chunk_id for r in reversed(refs))
    assert chunks.chunker_id == CHUNKER and chunks.n_chunks == 5


def test_artifact_root_is_under_the_artifact_cache() -> None:
    assert artifact_root({"MAO_ARTIFACT_CACHE": "X:/cache"}).parts[-1] == "mao-dense"
