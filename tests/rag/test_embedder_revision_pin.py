"""W50 / R-49: the dense model revision is pinned, and the loader honours the pin.

The served collection was verified against this revision before it was pinned:
a seeded sample of 200 served vectors re-embeds at cosine >= 0.99999999999 with
NeuML/pubmedbert-base-embeddings @ b79526d6 (docs/ai-control/reports/W5/logs).
"""
from __future__ import annotations

import dataclasses
import inspect
import sys

import pytest

from mao.artifacts.index_manifest import combined_manifest_checksum, shipped_index_manifest
from mao.rag import embedder

PINNED = "b79526d6ef3645e0df4530322e266f24c829f5ef"
#: combined_manifest_checksum() at the accepted Wave-4 baseline 73857dc. The pin
#: fills a field the vector output digest does not cover, so it must not move.
COMBINED_AT_73857DC = "bc697902016a55e1f4183f973b8d5db12d10d33a468c31de1b755afaa574eb52"


def test_the_shipped_vector_manifest_pins_the_exact_revision() -> None:
    model = shipped_index_manifest("vector").model
    assert model is not None
    assert (model.model_id, model.revision, model.dimension) == (
        "NeuML/pubmedbert-base-embeddings", PINNED, 768,
    )


def test_the_pin_does_not_move_the_combined_manifest_checksum() -> None:
    assert combined_manifest_checksum() == COMBINED_AT_73857DC


def test_the_manifest_writer_emits_the_same_pin() -> None:
    from scripts import write_index_manifests

    assert write_index_manifests.PINNED_EMBEDDING_REVISION == PINNED


def test_pinned_model_revision_reads_the_manifest() -> None:
    assert embedder.pinned_model_revision() == PINNED
    shipped = shipped_index_manifest("vector")
    assert shipped.model is not None
    legacy = dataclasses.replace(shipped, model=dataclasses.replace(shipped.model, revision="unpinned"))
    assert embedder.pinned_model_revision(manifest=legacy) is None


def _capture_load(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, object]]]:
    calls: list[tuple[str, dict[str, object]]] = []

    class _Recorder:
        def __init__(self, name: str, **kwargs: object) -> None:
            calls.append((name, kwargs))

    monkeypatch.setattr(embedder, "_model", None)
    monkeypatch.setitem(sys.modules, "sentence_transformers", type("m", (), {"SentenceTransformer": _Recorder}))
    return calls


def test_a_pinned_manifest_is_never_loaded_by_name_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _capture_load(monkeypatch)
    embedder.get_embedding_model()
    monkeypatch.setattr(embedder, "_model", None)
    assert calls == [("NeuML/pubmedbert-base-embeddings", {"revision": PINNED})]


def test_an_unpinned_manifest_still_loads_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _capture_load(monkeypatch)
    monkeypatch.setattr(embedder, "pinned_model_revision", lambda **_: None)
    embedder.get_embedding_model()
    monkeypatch.setattr(embedder, "_model", None)
    assert calls == [("NeuML/pubmedbert-base-embeddings", {})]


def test_embed_query_and_embed_texts_call_contracts_are_unchanged() -> None:
    """R-22: Wave-5 B1 and B2 run in parallel only while these are unchanged."""
    assert str(inspect.signature(embedder.embed_query)) == "(text: 'str') -> 'list[float]'"
    assert str(inspect.signature(embedder.embed_texts)) == "(texts: 'list[str]') -> 'list[list[float]]'"
