"""P11: the 1.0.0 collection can be rebuilt from local files - rehearsed on Qdrant local mode only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient  # noqa: E402

from mao.rag.vector_topology import alias_target, hybrid_collection_name  # noqa: E402
from scripts import rebuild_retrieval_collection as rebuild_mod  # noqa: E402
from tests.rag.test_hybrid_topology import _inputs  # noqa: E402
from tests.rag.test_vector_topology import BASE, SERVED  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _package(tmp_path: Path):
    artifact, identity, vectors, text_for = _inputs(tmp_path)
    inputs = (artifact, None, identity, vectors, text_for)
    pins = rebuild_mod.Pins(hybrid_digest=identity.digest, dense_identity=artifact.identity.digest,
                            collection=hybrid_collection_name(identity.digest, base=BASE), alias="mao_retrieval")
    return inputs, pins


def test_a_rebuild_makes_the_verified_collection_and_points_the_alias(tmp_path: Path) -> None:
    inputs, pins = _package(tmp_path)
    client = QdrantClient(":memory:")
    report = rebuild_mod.rebuild(client, pins, inputs=lambda: inputs, served=SERVED)
    assert report["collection"] == pins.collection
    assert report["created"] is True
    assert report["points"] == inputs[0].n_rows
    assert alias_target(client, "mao_retrieval") == pins.collection


def test_a_second_rebuild_writes_nothing(tmp_path: Path) -> None:
    inputs, pins = _package(tmp_path)
    client = QdrantClient(":memory:")
    rebuild_mod.rebuild(client, pins, inputs=lambda: inputs, served=SERVED)
    again = rebuild_mod.rebuild(client, pins, inputs=lambda: inputs, served=SERVED)
    assert again["created"] is False and again["upserted"] == 0


@pytest.mark.parametrize("field", ["hybrid_digest", "dense_identity", "collection"])
def test_inputs_that_are_not_the_package_are_refused_before_any_write(tmp_path: Path, field: str) -> None:
    inputs, pins = _package(tmp_path)
    wrong = pins._replace(**{field: "f" * 64 if field != "collection" else f"{BASE}__hx_ffffffffffff"})
    client = QdrantClient(":memory:")
    with pytest.raises(SystemExit, match="not the 1.0.0 package"):
        rebuild_mod.rebuild(client, wrong, inputs=lambda: inputs, served=SERVED)
    assert client.get_collections().collections == []


def test_the_pins_are_the_promoted_package_manifest() -> None:
    manifest = json.loads((REPO / "manifests" / "retrieval_package.manifest.json").read_text(encoding="utf-8"))
    pins = rebuild_mod.package_pins()
    assert manifest["version"] == "1.0.0"
    assert pins.collection == manifest["components"]["serving"]["collection"] == "mao_knowledge__hx_73380376ef0e"
    assert pins.alias == manifest["components"]["serving"]["alias"]
    assert pins.hybrid_digest == manifest["components"]["sparse"]["hybrid_identity_digest"]
    assert pins.dense_identity == manifest["components"]["dense"]["identity"]


def test_the_cluster_is_written_only_with_the_explicit_flag(monkeypatch, tmp_path: Path) -> None:
    called = []
    monkeypatch.setattr(rebuild_mod, "_cluster_client", lambda: called.append("cluster"))
    monkeypatch.setattr(rebuild_mod, "rebuild", lambda *a, **k: {"collection": "x"})
    rebuild_mod.main(["--local", str(tmp_path / "store")])
    assert called == []
    with pytest.raises(SystemExit):
        rebuild_mod.main(["--cluster"])
    assert called == []


def test_the_weekly_ping_is_read_only_and_an_installed_copy_matches_it() -> None:
    """OD-P11-5: one GET with the read-only key. An installed copy may differ from the prepared file in its header only."""
    path = REPO / "deploy" / "github" / "qdrant-weekly-ping.yml"
    text = path.read_text(encoding="utf-8")
    installed = REPO / ".github" / "workflows" / path.name
    if installed.exists():
        body = "name: qdrant-weekly-ping\n"
        assert installed.read_text(encoding="utf-8").partition(body)[1:] == text.partition(body)[1:]
    assert '- cron: "0 6 * * 1,4"' in text and "\npermissions: {}\n" in text
    assert "QDRANT_READ_KEY: ${{ secrets.QDRANT_READ_KEY }}" in text and "QDRANT_URL: ${{ secrets.QDRANT_URL }}" in text
    assert "-X GET" in text and text.count("curl ") == 1 and "mao_knowledge__hx_73380376ef0e" in text
    for verb in ("POST", "PUT", "PATCH", "DELETE", "QDRANT_API_KEY"):
        assert verb not in text
