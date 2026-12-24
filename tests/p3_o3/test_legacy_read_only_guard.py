"""O3 option B: opt-in read-only guard for the legacy incumbent `mao_knowledge` (the full-rollback target).

Owner ruling "Phase-3 Entry Ratification, Safe Publication and Cloud Pilot" s.6: enabled only by
`MAO_LEGACY_READ_ONLY=1`, after the verified snapshot (option A); it must cover every mutation path, not one writer;
the default ingestion target stays writable while the guard is off. No global read-only claim is made while it is off.
"""
from __future__ import annotations

from typing import Any

import pytest

from mao.rag import vector_store
from mao.rag.vector_store import (
    ProtectedTargetError,
    QdrantVectorWriter,
    ensure_qdrant_collection,
    protected_name_reason,
    refuse_protected_name,
)
from tests.rag.test_w10_alias_write_guard import (  # noqa: F401  (fixtures)
    _KEY,
    _ROUTES,
    _chunk,
    _configure,
    _embed,
    ingestion_app,
    memory_cluster,
)

LEGACY = "mao_knowledge"


@pytest.fixture()
def guard_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAO_LEGACY_READ_ONLY", "1")


@pytest.fixture()
def guard_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAO_LEGACY_READ_ONLY", raising=False)


# --- off by default: nothing changes -------------------------------------------------------------------------------


def test_off_by_default_the_legacy_collection_is_still_an_ingestion_target(guard_off: None, memory_cluster: Any,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    assert protected_name_reason(LEGACY) is None
    _configure(monkeypatch, LEGACY)
    assert vector_store.write_chunks([_chunk()], writer=QdrantVectorWriter(memory_cluster), embed=_embed) == 1


@pytest.mark.parametrize("value", ["", "0", "false", "yes", "true"])
def test_only_the_exact_opt_in_value_enables_the_guard(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("MAO_LEGACY_READ_ONLY", value)
    assert protected_name_reason(LEGACY) is None


# --- on: every mutation path refuses the legacy collection ---------------------------------------------------------


def test_the_name_check_refuses_the_legacy_collection_and_its_worktree_qualified_name(guard_on: None) -> None:
    from mao.core.workspace import qualify_collection

    for name in {LEGACY, qualify_collection(LEGACY)}:
        assert "legacy" in (protected_name_reason(name) or "")
        with pytest.raises(ProtectedTargetError, match="O3"):
            refuse_protected_name(name)


def test_the_qdrant_writer_refuses_before_any_write(guard_on: None, memory_cluster: Any,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, LEGACY)
    before = int(memory_cluster.count(LEGACY, exact=True).count)
    with pytest.raises(ProtectedTargetError):
        vector_store.write_chunks([_chunk()], writer=QdrantVectorWriter(memory_cluster), embed=_embed)
    assert int(memory_cluster.count(LEGACY, exact=True).count) == before


def test_drop_is_refused(guard_on: None, memory_cluster: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, LEGACY)
    with pytest.raises(ProtectedTargetError):
        QdrantVectorWriter(memory_cluster).drop_collection()
    assert LEGACY in {c.name for c in memory_cluster.get_collections().collections}


def test_ensure_collection_is_refused(guard_on: None, memory_cluster: Any) -> None:
    with pytest.raises(ProtectedTargetError):
        ensure_qdrant_collection(memory_cluster, LEGACY, 3)


@pytest.mark.parametrize("path, body", _ROUTES)
def test_every_ingestion_route_answers_409_and_schedules_nothing(guard_on: None, ingestion_app: Any,
                                                                monkeypatch: pytest.MonkeyPatch, path: str,
                                                                body: dict[str, Any]) -> None:
    client, ran = ingestion_app
    _configure(monkeypatch, LEGACY)
    response = client.post(path, json=body, headers={"X-MAO-Ingest-Key": _KEY})
    assert response.status_code == 409 and ran == []


def test_the_read_client_adds_no_payload_index(guard_on: None, memory_cluster: Any,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import qdrant_client

    from mao.rag.retrieval import dense as D

    indexed: list[str] = []

    class Recording:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def create_payload_index(self, collection_name: str, **kwargs: Any) -> Any:
            indexed.append(collection_name)
            return self._inner.create_payload_index(collection_name=collection_name, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(D, "_qdrant_client", None)
    monkeypatch.setattr(D, "cfg", SimpleNamespace(qdrant_url="http://example.invalid", qdrant_api_key="k"))
    monkeypatch.setattr(D, "describe_target", lambda backend: SimpleNamespace(collection=LEGACY))
    monkeypatch.setattr(D, "collection_name", lambda backend: LEGACY)
    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda *a, **k: Recording(memory_cluster))
    D._get_qdrant_client()
    assert indexed == []


def test_other_collections_stay_writable_with_the_guard_on(guard_on: None, memory_cluster: Any) -> None:
    ensure_qdrant_collection(memory_cluster, "new_ingest", 3)
    assert "new_ingest" in {c.name for c in memory_cluster.get_collections().collections}
