"""D-03 HA rule (c): the replica serves only what its digest binds (T-09, T-10, T-11, T-13, T-26)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from qdrant_client import models

from mao.rag import payload_fields, vector_topology
from mao.rag.retrieval import hybrid, replica, replica_identity
from mao.rag.retrieval.replica_identity import ReplicaRefused
from tests.rag.local_replica import build_image, payload, points, replica_env

ROOT = Path(__file__).resolve().parents[2]
#: What `_chunks` adds itself: scores and the declared scale, never store content.
ADDED = {"score", "retrieval_method", "score_scale", "retriever_id"}


class TestWhatTheDigestBinds:
    def test_every_served_key_is_bound_and_every_bound_key_is_served(self, tmp_path) -> None:  # T-09
        with replica_env(tmp_path) as r:
            chunks = replica.replica_search("amyloid", r.package, 100)
        bound = set(replica_identity.CONTENT_DIGEST_FIELDS) - {"dense", "bm25"}
        assert chunks and all(set(c) - ADDED == bound for c in chunks)
        assert len(bound) == 12 and set(replica_identity.SERVED_PAYLOAD_FIELDS) == bound

    def test_the_bound_keys_are_the_ones_the_replay_writes(self) -> None:
        assert replica_identity.SERVED_PAYLOAD_FIELDS == vector_topology.HYBRID_PAYLOAD_FIELDS
        assert vector_topology.PAYLOAD_FIELDS is payload_fields.PAYLOAD_FIELDS

    @pytest.mark.parametrize("key", replica_identity.SERVED_PAYLOAD_FIELDS)
    def test_changing_any_payload_key_changes_the_digest(self, key: str, tmp_path) -> None:
        with replica_env(tmp_path, stage=False) as r:
            base = r.digest
            changed = 99 if isinstance(payload(0)[key], int) else "changed"
            assert build_image(tmp_path / "other", r.package, rows=points(**{key: changed})) != base

    @pytest.mark.parametrize("name", ["dense", "bm25-value", "bm25-index"])
    def test_changing_either_vector_changes_the_digest(self, name: str, tmp_path) -> None:
        rows = points()
        if name == "dense":
            rows[0].vector["dense"] = [0.9, 0.3]
        elif name == "bm25-value":
            rows[0].vector["bm25"].values[0] = 7.0
        else:
            rows[0].vector["bm25"].indices[1] = 2
        with replica_env(tmp_path, stage=False) as r:
            assert build_image(tmp_path / "other", r.package, rows=rows) != r.digest

    def test_an_unbound_payload_key_refuses(self, tmp_path) -> None:
        rows = points()
        rows[0].payload["extra"] = "unbound"
        with replica_env(tmp_path, stage=False) as r:
            assert build_image(tmp_path / "other", r.package, rows=rows) == "unbindable"

    def test_null_and_the_word_none_are_different_values(self, tmp_path) -> None:
        with replica_env(tmp_path, stage=False) as r:
            a = build_image(tmp_path / "a", r.package, rows=points(section=None))
            b = build_image(tmp_path / "b", r.package, rows=points(section="None"))
        assert a != b

    def test_the_digest_is_reproducible(self, tmp_path) -> None:
        """T-26: two independent builds of the same rows agree (the store's bytes need not)."""
        with replica_env(tmp_path, stage=False) as r:
            assert build_image(tmp_path / "again", r.package) == r.digest

    def test_the_spec_names_the_version_and_the_fields(self) -> None:
        assert replica_identity.CONTENT_DIGEST_VERSION in replica_identity.CONTENT_DIGEST_SPEC
        assert "|".join(replica_identity.CONTENT_DIGEST_FIELDS) in replica_identity.CONTENT_DIGEST_SPEC

    def test_the_datatype_rule_is_vector_topologys(self) -> None:  # T-11
        assert payload_fields.DENSE_DATATYPE_MAY_BE_UNREPORTED is ("datatype" in vector_topology._MAY_BE_UNREPORTED)
        assert payload_fields.DENSE_DATATYPE_WHEN_UNREPORTED == vector_topology._DEFAULTS_WHEN_UNREPORTED["datatype"]
        assert np.dtype(payload_fields.DENSE_DATATYPE_WHEN_UNREPORTED) == np.float32


def _topology(distance: Any = models.Distance.COSINE, datatype: Any = None, modifier: Any = None):
    def create(client: Any, name: str) -> None:
        client.create_collection(
            name, vectors_config={"dense": models.VectorParams(size=2, distance=distance, datatype=datatype)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=modifier)})
    return create


_IDF = models.Modifier.IDF
_EXTRA_KEY = [*points()[:5], models.PointStruct(id=5, vector=points()[5].vector, payload={**payload(5), "extra": 1})]


def _claims(**changed: str):
    return lambda package: {"schema": replica_identity.IDENTITY_SCHEMA, "package_digest": package.digest,
                            "collection": package.collection, **changed}


#: (reason, how the image is built, what is patched). Each alone refuses, and no query runs.
MUTATIONS: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
    ("check 1: incomplete", {"drop": "storage.sqlite"}, {}),
    ("check 2: identity schema", {"claims": _claims(schema="other")}, {}),
    ("check 2: package digest", {"claims": _claims(package_digest="x")}, {}),
    ("check 3: collection", {"claims": _claims(collection="another")}, {}),
    ("check 4: points", {"rows": points()[:5]}, {}),
    ("check 5: dense", {"create": _topology(distance=models.Distance.DOT, modifier=_IDF)}, {}),
    ("check 5: dense", {}, {"EXPECTED_DIMENSION": 3}),
    ("check 5: datatype", {"create": _topology(datatype=models.Datatype.UINT8, modifier=_IDF)}, {}),
    ("check 6: sparse", {"create": _topology()}, {}),
    ("check 8: embedder", {}, {"pinned_model_revision": lambda: "0" * 40}),
    ("check 8: embedder", {}, {"pinned_model_revision": lambda: None}),
    ("check 9: content digest", {}, {"EXPECTED_CONTENT_DIGEST": "0" * 64}),
    ("check 9: payload keys", {"rows": _EXTRA_KEY}, {}),
]


@pytest.mark.parametrize("reason, image, patch", MUTATIONS, ids=[f"{i}-{m[0]}" for i, m in enumerate(MUTATIONS)])
def test_each_check_refuses_alone_and_no_query_runs(reason, image, patch, tmp_path, caplog) -> None:  # T-10
    def build(root: Path, package: Any) -> str:
        claims = image.get("claims")
        digest = build_image(root, package, identity=claims(package) if claims else None,
                             rows=image.get("rows"), create=image.get("create"))
        if "drop" in image:
            next(root.rglob(image["drop"])).unlink()
        return digest

    with replica_env(tmp_path, image=build, stage=False) as r:
        for name, value in patch.items():
            r.mp.setattr(replica_identity, name, value)
        replica.stage_replica()
        assert replica._latched is True, "the replica was served"
        assert f"refused until restart: {reason}" in caplog.text
        with pytest.raises(ReplicaRefused):
            replica.replica_search("amyloid", r.package, 10)
        assert r.queried == []


def test_the_vocabulary_is_checked(tmp_path, caplog) -> None:  # check 8, first half
    def wrong(package: Any) -> Any:
        raise hybrid.PackageServingError("vocabulary")

    with replica_env(tmp_path, stage=False) as r:
        r.mp.setattr(hybrid, "_package_vocabulary", wrong)
        replica.stage_replica()
        assert replica._latched and "PackageServingError" in caplog.text and r.queried == []


def test_the_unmutated_replica_serves(tmp_path) -> None:
    """Non-vacuity for everything above."""
    with replica_env(tmp_path) as r:
        assert replica._latched is False and replica.replica_search("amyloid", r.package, 10)


class TestItOnlyReads:  # T-13
    def test_opening_querying_and_reverifying_changes_no_store_file(self, tmp_path) -> None:
        with replica_env(tmp_path) as r:
            before = replica._file_digests(r.work)
            assert len(before) == 3 and before == replica._file_digests(r.image)
            replica.replica_search("amyloid", r.package, 10)
            r.mp.setattr(replica, "recheck_ttl", lambda: 0.0)
            replica.replica_search("amyloid", r.package, 10)
            assert replica._file_digests(r.work) == before == replica._file_digests(r.image)

    @pytest.mark.parametrize("module", ["replica.py", "replica_identity.py", "serving.py"])
    def test_it_calls_no_client_write_verb(self, module: str) -> None:
        tree = ast.parse((ROOT / "mao" / "rag" / "retrieval" / module).read_text(encoding="utf-8"))
        called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        assert not called & {"upsert", "upload_points", "upload_collection", "create_collection", "recreate_collection",
                             "delete", "delete_collection", "set_payload", "overwrite_payload", "delete_payload",
                             "update_vectors", "delete_vectors", "create_payload_index", "update_collection",
                             "update_collection_aliases", "batch_update_points", "clear_payload"}

    def test_no_module_under_mao_waives_the_pin(self) -> None:  # T-12
        for path in (ROOT / "mao").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call):
                    assert "require_pinned_digest" not in {k.arg for k in node.keywords}, path


def test_the_identity_file_is_a_claim_not_a_proof(tmp_path) -> None:
    """A correct identity beside another corpus still refuses: only the pinned content digest decides."""
    with replica_env(tmp_path, pin="f" * 64) as r:
        assert json.loads((r.image / replica_identity.IDENTITY_FILE).read_text())["package_digest"] == r.package.digest
        assert replica._latched is True
