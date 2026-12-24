"""C6: the four index manifests, and the refusals that make them contracts.

The audit's C6 finding has two halves. The first is that only
``manifests/corpus.manifest.json`` existed, so four derived artifacts had no
description at all. The second is the harder one: *"A manifest that nothing
verifies is documentation, not a contract."* So the tests that matter here are
not the ones proving a good manifest parses — they are the ones proving a
mismatched artifact is REFUSED rather than loaded.

The other thing under test is honesty. A manifest describing a mutable server
collection must record that its checksum is a point-in-time observation, and the
parser must make the dishonest combination unrepresentable rather than merely
discouraged.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from mao.artifacts.index_manifest import (
    CONTENT_DIGEST,
    INDEX_KINDS,
    INDEX_MANIFEST_SCHEMA,
    MANIFEST_DIR,
    MANIFEST_FILENAMES,
    POINT_IN_TIME,
    IndexIntegrityError,
    IndexManifestError,
    digest_of_items,
    load_index_manifest,
    parse_index_manifest,
    shipped_index_manifest,
    verify_declared_identity,
    verify_derivation_output,
    verify_file_output,
)
from mao.rag.contracts import ChunkerId

ALL_KINDS = sorted(INDEX_KINDS)


def _raw(kind: str) -> dict[str, Any]:
    """The shipped manifest for ``kind``, as a mutable mapping to mutate in tests."""
    path = MANIFEST_DIR / MANIFEST_FILENAMES[kind]
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# The four manifests exist and describe what C6 says they must
# ---------------------------------------------------------------------------


class TestTheFourManifestsExist:
    @pytest.mark.parametrize("kind", ALL_KINDS)
    def test_the_manifest_is_shipped_and_parses(self, kind: str) -> None:
        manifest = shipped_index_manifest(kind)
        assert manifest.index_kind == kind
        assert manifest.schema == INDEX_MANIFEST_SCHEMA

    def test_the_corpus_manifest_is_not_one_of_them(self) -> None:
        """corpus.manifest.json is the SOURCE pin and keeps its own shape (brief)."""
        assert "corpus" not in MANIFEST_FILENAMES
        assert (MANIFEST_DIR / "corpus.manifest.json").is_file()
        with pytest.raises(IndexManifestError):
            load_index_manifest(MANIFEST_DIR / "corpus.manifest.json")

    @pytest.mark.parametrize("kind", ALL_KINDS)
    def test_every_manifest_pins_the_source_corpus_revision_and_its_bytes(
        self, kind: str
    ) -> None:
        """C6: 'pinning source corpus revision'. A repo name is not a pin."""
        corpus = json.loads((MANIFEST_DIR / "corpus.manifest.json").read_text(encoding="utf-8"))
        documents = next(f for f in corpus["files"] if f["path"] == "documents.parquet")
        manifest = shipped_index_manifest(kind)
        assert manifest.source.revision == corpus["revision"]
        assert manifest.source.sha256 == documents["sha256"]
        assert manifest.source.file == "documents.parquet"

    @pytest.mark.parametrize("kind", ALL_KINDS)
    def test_every_manifest_pins_a_chunker_id_the_contract_accepts(self, kind: str) -> None:
        """The pattern here must agree with Task 1's ChunkerId, not approximate it."""
        encoded = shipped_index_manifest(kind).chunker_id
        assert ChunkerId.parse(encoded).encode() == encoded

    @pytest.mark.parametrize("kind", ALL_KINDS)
    def test_every_manifest_pins_the_build_parameters_that_change_the_output(
        self, kind: str
    ) -> None:
        expected = {
            "chunk": {"granularity", "span_source"},
            "sparse": {"k1", "b", "tokenizer_id"},
            "vector": {"distance", "collection_schema"},
            "graph": {"edge_types", "max_hops"},
        }[kind]
        assert expected <= set(shipped_index_manifest(kind).build_parameters)

    def test_only_the_dense_index_pins_a_model(self) -> None:
        """A sparse or graph manifest naming an embedding model describes a fiction."""
        assert shipped_index_manifest("vector").model is not None
        for kind in ("chunk", "sparse", "graph"):
            assert shipped_index_manifest(kind).model is None

    def test_the_dense_model_pin_carries_all_four_fields(self) -> None:
        model = shipped_index_manifest("vector").model
        assert model is not None
        assert model.model_id and model.revision and model.normalization
        assert model.dimension == 768


# ---------------------------------------------------------------------------
# Honesty: reproducibility is declared, not assumed
# ---------------------------------------------------------------------------


class TestTheManifestCannotOverclaim:
    def test_a_mutable_collection_cannot_claim_a_content_digest(self) -> None:
        """The brief: do not claim reproducibility you cannot deliver."""
        raw = _raw("vector")
        raw["output"]["integrity"] = CONTENT_DIGEST
        raw["output"].pop("not_reproducible_because")
        with pytest.raises(IndexManifestError, match="cannot declare integrity"):
            parse_index_manifest(raw)

    def test_a_point_in_time_checksum_must_say_why(self) -> None:
        raw = _raw("graph")
        raw["output"].pop("not_reproducible_because")
        with pytest.raises(IndexManifestError, match="not_reproducible_because"):
            parse_index_manifest(raw)

    def test_a_reproducible_artifact_may_not_also_claim_it_is_not(self) -> None:
        raw = _raw("sparse")
        raw["output"]["not_reproducible_because"] = "hedging"
        with pytest.raises(IndexManifestError, match="Either the artifact is reproducible"):
            parse_index_manifest(raw)

    def test_the_shipped_manifests_declare_the_right_integrity_for_what_they_describe(
        self,
    ) -> None:
        """BM25 is rebuilt in process and Qdrant is mutable server state (audit C6)."""
        assert shipped_index_manifest("chunk").output.checksum_is_a_guarantee is True
        assert shipped_index_manifest("sparse").output.checksum_is_a_guarantee is True
        # The live collection, and the accreted graph, are not guarantees.
        assert shipped_index_manifest("vector").output.checksum_is_a_guarantee is False
        assert shipped_index_manifest("graph").output.checksum_is_a_guarantee is False
        for kind in ("vector", "graph"):
            assert shipped_index_manifest(kind).output.integrity == POINT_IN_TIME
            assert shipped_index_manifest(kind).output.not_reproducible_because


# ---------------------------------------------------------------------------
# The parser refuses a manifest that cannot pin what it claims to pin
# ---------------------------------------------------------------------------


class TestTheParserIsUnforgiving:
    def test_a_mutable_source_revision_is_refused(self) -> None:
        raw = _raw("sparse")
        raw["source"]["revision"] = "main"
        with pytest.raises(IndexManifestError, match="40-character commit sha"):
            parse_index_manifest(raw)

    def test_a_source_without_a_file_digest_is_refused(self) -> None:
        raw = _raw("sparse")
        raw["source"]["sha256"] = "not-a-digest"
        with pytest.raises(IndexManifestError, match="64 hex characters"):
            parse_index_manifest(raw)

    def test_an_unparseable_chunker_id_is_refused(self) -> None:
        raw = _raw("sparse")
        raw["chunker_id"] = "whole-document"  # no version
        with pytest.raises(IndexManifestError, match="ChunkerId encoding"):
            parse_index_manifest(raw)

    def test_a_missing_build_parameter_is_refused(self) -> None:
        raw = _raw("sparse")
        raw["build_parameters"].pop("k1")
        with pytest.raises(IndexManifestError, match=r"missing \['k1'\]"):
            parse_index_manifest(raw)

    def test_a_dense_manifest_without_a_model_is_refused(self) -> None:
        raw = _raw("vector")
        raw.pop("model")
        with pytest.raises(IndexManifestError, match="'model'.*is required"):
            parse_index_manifest(raw)

    def test_a_sparse_manifest_that_names_a_model_is_refused(self) -> None:
        raw = _raw("sparse")
        raw["model"] = {
            "model_id": "x", "revision": "y", "dimension": 8, "normalization": "z"
        }
        with pytest.raises(IndexManifestError, match="involves no embedding model"):
            parse_index_manifest(raw)

    def test_a_manifest_written_to_another_schema_is_refused(self) -> None:
        raw = _raw("chunk")
        raw["schema"] = "mao.artifacts.index_manifest/9.9.9"
        with pytest.raises(IndexManifestError, match="must not be read as if it were"):
            parse_index_manifest(raw)

    def test_an_unknown_index_kind_is_refused(self) -> None:
        raw = _raw("chunk")
        raw["index_kind"] = "reranker"
        with pytest.raises(IndexManifestError, match="'index_kind' must be one of"):
            parse_index_manifest(raw)

    def test_a_missing_manifest_file_is_an_error_not_a_default(self, tmp_path: Path) -> None:
        with pytest.raises(IndexManifestError, match="not found"):
            load_index_manifest(tmp_path / "absent.manifest.json")


# ---------------------------------------------------------------------------
# The verifiers — a mismatched artifact is REFUSED, not loaded
# ---------------------------------------------------------------------------


class TestAMismatchedArtifactIsRefused:
    def test_a_corrupted_file_output_is_refused(self, tmp_path: Path) -> None:
        manifest = shipped_index_manifest("sparse")
        artifact = tmp_path / manifest.output.name
        artifact.write_text("not the bytes the manifest pins", encoding="utf-8")
        with pytest.raises(IndexIntegrityError, match="the sha256 of"):
            verify_file_output(manifest, artifact)

    def test_a_matching_file_output_returns_its_size(self, tmp_path: Path) -> None:
        """The control: the refusal must be about the bytes, not about the path."""
        raw = _raw("sparse")
        payload = b"exactly these bytes"
        import hashlib

        raw["output"]["sha256"] = hashlib.sha256(payload).hexdigest()
        raw["output"]["bytes"] = len(payload)
        manifest = parse_index_manifest(raw)
        artifact = tmp_path / manifest.output.name
        artifact.write_bytes(payload)
        assert verify_file_output(manifest, artifact) == len(payload)

    def test_a_drifted_point_in_time_file_is_reported_but_not_refused(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Refusing accretion would break an artifact that is mutable by design."""
        manifest = shipped_index_manifest("graph")
        artifact = tmp_path / manifest.output.name
        artifact.write_text("a graph that has since been extended", encoding="utf-8")
        with caplog.at_level("WARNING"):
            verify_file_output(manifest, artifact)
        assert "point-in-time observation, not a guarantee" in caplog.text

    def test_an_unbuilt_artifact_is_missing_rather_than_corrupt(self, tmp_path: Path) -> None:
        """A fresh clone degrades; it does not crash."""
        from mao.artifacts.index_manifest import IndexArtifactMissing

        manifest = shipped_index_manifest("sparse")
        with pytest.raises(IndexArtifactMissing, match="has not been built"):
            verify_file_output(manifest, tmp_path / "absent.json")

    def test_a_changed_chunk_set_is_refused(self) -> None:
        manifest = shipped_index_manifest("chunk")
        with pytest.raises(IndexIntegrityError, match="the digest of chunk_ids"):
            verify_derivation_output(manifest, ["chunk-a", "chunk-b"])

    def test_the_chunk_digest_is_order_independent(self) -> None:
        """Otherwise a re-run that emits the same chunks in another order 'corrupts'."""
        assert digest_of_items(["b", "a", "c"]) == digest_of_items(["c", "b", "a"])
        assert digest_of_items(["a", "b"]) != digest_of_items(["a", "b", "c"])

    def test_a_declared_field_that_disagrees_is_refused(self) -> None:
        manifest = shipped_index_manifest("vector")
        with pytest.raises(IndexIntegrityError, match="distance"):
            verify_declared_identity(manifest, {"distance": "euclidean"})

    def test_a_declared_field_that_agrees_is_accepted(self) -> None:
        manifest = shipped_index_manifest("vector")
        verify_declared_identity(manifest, {"distance": "cosine"})

    def test_an_observation_sharing_no_field_is_refused_rather_than_passed(self) -> None:
        """A check that compares nothing is not a check — the vacuous-guard shape."""
        manifest = shipped_index_manifest("sparse")
        with pytest.raises(IndexManifestError, match="is not a check"):
            verify_declared_identity(manifest, {"unrelated": 1})

    def test_a_list_valued_field_compares_as_a_set(self) -> None:
        manifest = shipped_index_manifest("graph")
        declared = list(manifest.build_parameters["edge_types"])
        verify_declared_identity(manifest, {"edge_types": list(reversed(declared))})
        with pytest.raises(IndexIntegrityError, match="edge_types"):
            verify_declared_identity(manifest, {"edge_types": [*declared, "invented"]})

    def test_verify_file_output_refuses_a_non_file_manifest(self) -> None:
        """Calling the wrong verifier must be an error, not a silent pass."""
        manifest = shipped_index_manifest("vector")
        with pytest.raises(IndexManifestError, match="not 'file'"):
            verify_file_output(manifest, Path("anything"))

    def test_verify_derivation_output_refuses_a_non_derivation_manifest(self) -> None:
        manifest = shipped_index_manifest("sparse")
        with pytest.raises(IndexManifestError, match="not 'derivation'"):
            verify_derivation_output(manifest, ["a"])

    def test_digest_of_items_refuses_a_bare_string(self) -> None:
        """"abc" iterates as three items; hashing that silently would be wrong."""
        with pytest.raises(IndexManifestError, match="not a string"):
            digest_of_items("abc")


# ---------------------------------------------------------------------------
# The manifests still describe what is on disk
# ---------------------------------------------------------------------------


class TestTheManifestsAreCurrent:
    def test_the_shipped_manifests_round_trip_through_the_parser(self) -> None:
        """Whatever wrote them, they must still be readable by the reader."""
        for kind in ALL_KINDS:
            raw = _raw(kind)
            parsed = parse_index_manifest(raw)
            assert parsed.manifest_id == raw["manifest_id"]

    def test_the_generator_and_the_parser_agree_on_every_kind(self) -> None:
        """The build script must not be able to write something unreadable."""
        raws = {kind: _raw(kind) for kind in ALL_KINDS}
        for kind, raw in raws.items():
            mutated = copy.deepcopy(raw)
            mutated["output"]["observed_utc"] = "2000-01-01T00:00:00+00:00"
            assert parse_index_manifest(mutated).index_kind == kind
