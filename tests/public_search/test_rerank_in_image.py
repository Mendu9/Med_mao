"""Owner rulings on the dev benchmark (2026-12-18), points 3 and 7, and the owner's fit condition.

The public demo's reranker ships pinned in the image, fetched once at build time (`deploy/fetch_rerank_model.py`).
When `MAO_RERANK_MODEL_DIR` names that directory, the reranker loads from it only. It never downloads at
request time, and the weights must still match the pinned sha256. Off the image (development), the pinned
snapshot in the local Hugging Face cache is used, as before.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

from mao.public_search import rerank
from mao.rag import reranker_registry

def _build_script():
    """The build step, loaded from its file: the image runs it as a script, and in a full run the name `deploy` can
    already be tests/deploy, so it is not imported by package name."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_fetch_rerank_model", ROOT / "deploy" / "fetch_rerank_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_loaded_model(monkeypatch):
    monkeypatch.setattr(rerank, "_model", None)


@pytest.fixture
def downloads(monkeypatch) -> list:
    """Every attempt to fetch the model from the hub (none may happen when the directory is named)."""
    attempts: list = []

    def record(*args, **kwargs):
        attempts.append(args)
        raise OSError("no network in tests")

    monkeypatch.setattr(reranker_registry, "pinned_snapshot", record)
    return attempts


def test_a_named_directory_is_the_only_place_the_model_is_read_from(monkeypatch, tmp_path, downloads) -> None:
    monkeypatch.setenv("MAO_RERANK_MODEL_DIR", str(tmp_path / "missing"))
    with pytest.raises(rerank.RerankUnavailable):
        rerank._load()
    assert downloads == []


def test_weights_in_the_named_directory_must_be_the_pinned_ones(monkeypatch, tmp_path, downloads) -> None:
    spec = reranker_registry.get_spec(rerank.SPEC_ID)
    (tmp_path / spec.weights_file).write_bytes(b"not the pinned weights")
    monkeypatch.setenv("MAO_RERANK_MODEL_DIR", str(tmp_path))
    with pytest.raises(rerank.RerankUnavailable, match="pinned"):
        rerank._load()
    assert downloads == []


def test_the_build_step_fetches_the_pinned_revision_and_checks_its_weights(monkeypatch, tmp_path) -> None:
    sys.path.insert(0, str(ROOT))
    fetch_rerank_model = _build_script()

    spec = reranker_registry.get_spec(rerank.SPEC_ID)
    asked = {}

    def snapshot_download(repo_id, *, revision, local_dir, allow_patterns):
        asked.update(repo_id=repo_id, revision=revision, patterns=list(allow_patterns))
        for name in allow_patterns:
            (Path(local_dir) / name).write_bytes(b"x")

    monkeypatch.setattr(fetch_rerank_model, "snapshot_download", snapshot_download)
    with pytest.raises(SystemExit, match="sha256"):
        fetch_rerank_model.main(str(tmp_path))
    assert asked["repo_id"] == spec.pin.model_id
    assert asked["revision"] == spec.pin.revision
    assert spec.weights_file in asked["patterns"]


def test_the_build_step_accepts_the_pinned_weights(monkeypatch, tmp_path) -> None:
    fetch_rerank_model = _build_script()

    spec = reranker_registry.get_spec(rerank.SPEC_ID)
    payload = b"pinned"
    monkeypatch.setattr(fetch_rerank_model, "_expected_sha256", lambda: hashlib.sha256(payload).hexdigest())

    def snapshot_download(repo_id, *, revision, local_dir, allow_patterns):
        for name in allow_patterns:
            (Path(local_dir) / name).write_bytes(payload if name == spec.weights_file else b"{}")

    monkeypatch.setattr(fetch_rerank_model, "snapshot_download", snapshot_download)
    fetch_rerank_model.main(str(tmp_path))
    assert (tmp_path / spec.weights_file).read_bytes() == payload


def test_the_space_images_bake_the_reranker_in() -> None:
    text = (ROOT / "deploy" / "huggingface" / "Dockerfile").read_text(encoding="utf-8")
    assert "MAO_RERANK_MODEL_DIR" in text
    assert "deploy/fetch_rerank_model.py" in text
