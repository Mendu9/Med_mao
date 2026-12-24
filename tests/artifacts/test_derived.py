"""A derived artifact is usable only while it still hashes to what the build recorded.

The pinned *source* artifact is protected by ``manifests/corpus.manifest.json``.
What a build step derives from it — an index, a sparse corpus — has no manifest
in Git and cannot have one: it is generated, it is large, and it is rebuilt. The
descriptor written beside it is the whole of its integrity story, so these tests
are about the two states that matter at runtime: *nothing built here*, which is a
fresh clone and must degrade cleanly, and *built but changed*, which must be
refused rather than measured against.

None of this touches a network, and :class:`TestItCannotFetch` proves that
structurally rather than by assertion: R-18 turns on this module being unable to
acquire a fetcher at all.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from mao.artifacts import parse_manifest
from mao.artifacts.derived import (
    DESCRIPTOR_SCHEMA,
    DerivedArtifactError,
    DerivedArtifactIntegrityError,
    DerivedArtifactMissing,
    descriptor_path,
    has_descriptor,
    read_verified_bytes,
    verify_derived_artifact,
    write_descriptor,
)

REVISION = "5a74767a457d2c07fdb116d0070f3ffe65d84338"
PAYLOAD = b'{"corpus": ["alpha beta"], "chunk_ids": ["c1"]}'


def _manifest():
    return parse_manifest(
        {
            "artifact_id": "mao-corpus-source",
            "repo": "ArunMendu/mao-corpus-source",
            "repo_type": "dataset",
            "revision": REVISION,
            "files": [{"path": "documents.parquet", "sha256": "0" * 64, "bytes": 1}],
        }
    )


def _built(tmp_path: Path, payload: bytes = PAYLOAD) -> Path:
    path = tmp_path / "corpus_v1_sparse.json"
    path.write_bytes(payload)
    write_descriptor(path, source=_manifest())
    return path


class TestTheDescriptorRecordsThePin:
    def test_descriptor_sits_beside_the_artifact(self, tmp_path) -> None:
        path = _built(tmp_path)
        assert descriptor_path(path) == tmp_path / "corpus_v1_sparse.json.sha256.json"
        assert descriptor_path(path).is_file()

    def test_it_records_the_source_revision_not_a_branch(self, tmp_path) -> None:
        """A derived artifact that cannot name its source pin proves nothing."""
        path = _built(tmp_path)
        recorded = json.loads(descriptor_path(path).read_text(encoding="utf-8"))
        assert recorded["source"]["revision"] == REVISION
        assert recorded["source"]["repo"] == "ArunMendu/mao-corpus-source"

    def test_it_records_the_schema_so_task_7_can_read_an_old_sidecar(self, tmp_path) -> None:
        path = _built(tmp_path)
        recorded = json.loads(descriptor_path(path).read_text(encoding="utf-8"))
        assert recorded["schema"] == DESCRIPTOR_SCHEMA

    def test_the_digest_is_taken_from_disk_not_from_the_caller(self, tmp_path) -> None:
        """The descriptor describes the file that exists, not the intended one."""
        path = tmp_path / "corpus_v1_sparse.json"
        path.write_bytes(PAYLOAD)
        artifact = write_descriptor(path, source=_manifest())
        import hashlib

        assert artifact.sha256 == hashlib.sha256(PAYLOAD).hexdigest()
        assert artifact.size_bytes == len(PAYLOAD)

    def test_describing_a_file_that_does_not_exist_is_refused(self, tmp_path) -> None:
        with pytest.raises(DerivedArtifactMissing):
            write_descriptor(tmp_path / "never-built.json", source=_manifest())

    def test_has_descriptor_is_false_before_any_build(self, tmp_path) -> None:
        assert has_descriptor(tmp_path / "corpus_v1_sparse.json") is False


class TestVerification:
    def test_an_untouched_artifact_verifies(self, tmp_path) -> None:
        path = _built(tmp_path)
        assert verify_derived_artifact(path).sha256 == write_descriptor(
            path, source=_manifest()
        ).sha256

    def test_a_tampered_artifact_is_refused(self, tmp_path) -> None:
        path = _built(tmp_path)
        path.write_bytes(b'{"corpus": ["tampered!!"], "chunk_ids": ["c1"]}')
        with pytest.raises(DerivedArtifactIntegrityError):
            verify_derived_artifact(path)

    def test_a_same_length_edit_is_still_refused(self, tmp_path) -> None:
        """Byte size alone would miss this; the digest must be what decides."""
        path = _built(tmp_path)
        edited = bytearray(PAYLOAD)
        edited[13] = ord("X")
        path.write_bytes(bytes(edited))
        assert path.stat().st_size == len(PAYLOAD)
        with pytest.raises(DerivedArtifactIntegrityError):
            verify_derived_artifact(path)

    def test_a_refused_artifact_is_left_on_disk(self, tmp_path) -> None:
        """Deliberately unlike `resolve`: a derived artifact cannot be re-fetched,
        and the bytes are the only evidence of what went wrong."""
        path = _built(tmp_path)
        path.write_bytes(b"tampered")
        with pytest.raises(DerivedArtifactIntegrityError):
            verify_derived_artifact(path)
        assert path.read_bytes() == b"tampered"

    def test_the_error_names_expected_actual_and_the_source_pin(self, tmp_path) -> None:
        import hashlib

        path = _built(tmp_path)
        expected = hashlib.sha256(PAYLOAD).hexdigest()
        path.write_bytes(b"tampered")
        with pytest.raises(DerivedArtifactIntegrityError) as exc:
            verify_derived_artifact(path)
        message = str(exc.value)
        assert expected in message
        assert hashlib.sha256(b"tampered").hexdigest() in message
        assert REVISION in message

    def test_the_error_states_a_remedy(self, tmp_path) -> None:
        path = _built(tmp_path)
        path.write_bytes(b"tampered")
        with pytest.raises(DerivedArtifactIntegrityError, match="(?i)remedy|rebuild"):
            verify_derived_artifact(path)


class TestReadVerifiedBytesClosesTheReadWindow:
    """F4: verify the bytes you are holding, not the path you are about to reopen.

    `verify_derived_artifact` hashes the file and the caller then reads it again,
    so the bytes checked are not provably the bytes used — a file swapped in that
    interval is verified and then discarded unread, while its replacement is used
    unverified. `read_verified_bytes` removes the interval by construction.
    """

    def test_it_returns_the_bytes_and_the_descriptor(self, tmp_path) -> None:
        path = _built(tmp_path)
        data, recorded = read_verified_bytes(path)
        assert data == PAYLOAD
        assert recorded.source_revision == REVISION

    def test_a_tampered_artifact_is_refused(self, tmp_path) -> None:
        path = _built(tmp_path)
        path.write_bytes(b"tampered")
        with pytest.raises(DerivedArtifactIntegrityError):
            read_verified_bytes(path)

    def test_the_digest_is_over_the_returned_buffer(self, tmp_path) -> None:
        """The property that matters, asserted directly: whatever comes back hashes
        to what the descriptor recorded. A swap after the read cannot change it."""
        import hashlib

        path = _built(tmp_path)
        data, recorded = read_verified_bytes(path)
        path.write_bytes(b"swapped in immediately afterwards")
        assert hashlib.sha256(data).hexdigest() == recorded.sha256

    def test_no_descriptor_is_missing_not_corrupt(self, tmp_path) -> None:
        path = tmp_path / "corpus_v1_sparse.json"
        path.write_bytes(PAYLOAD)
        with pytest.raises(DerivedArtifactMissing):
            read_verified_bytes(path)

    def test_a_descriptor_without_its_artifact_is_missing(self, tmp_path) -> None:
        path = _built(tmp_path)
        path.unlink()
        with pytest.raises(DerivedArtifactMissing):
            read_verified_bytes(path)

    def test_a_size_change_alone_is_refused(self, tmp_path) -> None:
        path = _built(tmp_path)
        path.write_bytes(PAYLOAD + b" ")
        with pytest.raises(DerivedArtifactIntegrityError):
            read_verified_bytes(path)


class TestUnbuiltIsNotCorrupt:
    """The caller degrades on one and refuses on the other, so they must differ."""

    def test_no_descriptor_is_missing(self, tmp_path) -> None:
        path = tmp_path / "corpus_v1_sparse.json"
        path.write_bytes(PAYLOAD)
        with pytest.raises(DerivedArtifactMissing):
            verify_derived_artifact(path)

    def test_a_descriptor_without_its_artifact_is_missing(self, tmp_path) -> None:
        path = _built(tmp_path)
        path.unlink()
        with pytest.raises(DerivedArtifactMissing):
            verify_derived_artifact(path)

    def test_a_malformed_descriptor_is_an_error_not_a_missing_one(self, tmp_path) -> None:
        path = _built(tmp_path)
        descriptor_path(path).write_text("{ not json", encoding="utf-8")
        with pytest.raises(DerivedArtifactError) as exc:
            verify_derived_artifact(path)
        assert not isinstance(exc.value, DerivedArtifactMissing)

    def test_a_descriptor_missing_its_digest_is_refused(self, tmp_path) -> None:
        path = _built(tmp_path)
        recorded = json.loads(descriptor_path(path).read_text(encoding="utf-8"))
        del recorded["sha256"]
        descriptor_path(path).write_text(json.dumps(recorded), encoding="utf-8")
        with pytest.raises(DerivedArtifactError, match="sha256"):
            verify_derived_artifact(path)

    def test_a_descriptor_without_a_source_is_refused(self, tmp_path) -> None:
        path = _built(tmp_path)
        recorded = json.loads(descriptor_path(path).read_text(encoding="utf-8"))
        del recorded["source"]
        descriptor_path(path).write_text(json.dumps(recorded), encoding="utf-8")
        with pytest.raises(DerivedArtifactError, match="source"):
            verify_derived_artifact(path)


class TestItCannotFetch:
    """R-18, enforced structurally: runtime verifies here, build code resolves there.

    An assertion that "this module does not fetch" is only as good as the next
    edit. These read the module's imports instead, so adding a route to a network
    fails the suite rather than the next benchmark.
    """

    MODULE = Path(__file__).resolve().parents[2] / "mao" / "artifacts" / "derived.py"

    def _imports(self) -> set[str]:
        tree = ast.parse(self.MODULE.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
        return names

    def test_it_does_not_import_the_resolver(self) -> None:
        assert "mao.artifacts.resolve" not in self._imports(), (
            "mao.artifacts.derived must not reach the module that can fetch; "
            "runtime verifies, build code resolves (R-18)"
        )

    def test_it_imports_no_network_client(self) -> None:
        forbidden = {"huggingface_hub", "requests", "httpx", "urllib", "urllib.request", "http"}
        assert not (self._imports() & forbidden)

    def test_it_defines_no_fetcher_parameter(self) -> None:
        """`fetch=` is the resolver's injection point. It has no place here."""
        tree = ast.parse(self.MODULE.read_text(encoding="utf-8"))
        offenders = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and any(
                arg.arg in ("fetch", "fetcher")
                for arg in list(node.args.args) + list(node.args.kwonlyargs)
            )
        ]
        assert not offenders, f"{offenders} take a fetcher; a verifier must not"
