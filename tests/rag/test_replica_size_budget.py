"""D-03 HA s.8 (T-23): a larger corpus must not silently grow the image."""
from __future__ import annotations

import pytest

import scripts.build_retrieval_replica as builder
from mao.rag.retrieval import replica_identity
from tests.rag.local_replica import build_image, replica_env


def test_the_budget_is_the_measured_store_plus_a_quarter() -> None:
    assert builder.MEASURED_SIZE_BYTES == 41_030_852
    assert builder.REPLICA_SIZE_BUDGET_BYTES == 51_288_565 < 128_000_000


@pytest.mark.parametrize("size, refused", [(100, False), (101, True)])
def test_the_budget_is_enforced(size: int, refused: bool, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(builder, "REPLICA_SIZE_BUDGET_BYTES", 100)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "f").write_bytes(b"x" * size)
    if refused:
        with pytest.raises(SystemExit, match="over the budget"):
            builder.require_within_budget(tmp_path)
    else:
        assert builder.require_within_budget(tmp_path) == size


def test_an_environment_other_than_the_images_is_named(monkeypatch) -> None:
    locked = {"numpy": "1.26.4", "qdrant_client": "1.20.0", "python": "3.12.16", "platform": "Linux-x86_64"}
    monkeypatch.setattr(builder, "built_with", lambda: locked)
    assert builder.environment_differs() == []
    monkeypatch.setattr(builder, "built_with", lambda: {**locked, "qdrant_client": "1.17.1", "python": "3.10.10"})
    assert builder.environment_differs() == ["qdrant-client 1.17.1 here, 1.20.0 in the lock",
                                             "python 3.10.10 here, 3.12 in the image"]


@pytest.fixture
def small(tmp_path, monkeypatch):
    """The builder over the small test store: only the 584-document replay is replaced."""
    with replica_env(tmp_path, stage=False, pin=None) as r:
        def fill(store, package):
            build_image(store.parent, package)
            (store.parent / replica_identity.IDENTITY_FILE).unlink()

        r.mp.setattr(builder, "_fill", fill)
        r.mp.setattr("mao.rag.retrieval.pipeline.promoted_package", lambda: r.package)
        yield r


def test_a_build_records_what_it_verified(small, tmp_path) -> None:
    out = tmp_path / "out"
    body = builder.build(out)
    assert body["content_digest"] == small.digest and body["size_bytes"] == builder.size_of(out)
    assert set(body["built_with"]) == {"numpy", "qdrant_client", "python", "platform"}
    assert sorted(p.name for p in out.rglob("*") if p.is_file()) == ["meta.json", "replica_identity.json",
                                                                    "storage.sqlite"]
    with pytest.raises(SystemExit, match="already exists"):
        builder.build(out)


def test_nothing_is_left_when_the_build_refuses(small, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(builder, "REPLICA_SIZE_BUDGET_BYTES", 10)
    with pytest.raises(SystemExit):
        builder.build(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_build_that_does_not_match_the_pin_refuses(small, tmp_path) -> None:
    small.mp.setattr(replica_identity, "EXPECTED_CONTENT_DIGEST", "f" * 64)
    with pytest.raises(replica_identity.ReplicaRefused, match="content digest"):
        builder.build(tmp_path / "out")
    assert not (tmp_path / "out").exists()
