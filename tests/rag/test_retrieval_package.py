"""W70 (P2-12): the retrieval package schema - immutable references, re-derived digests, refusals."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from mao.rag.retrieval.fusion_config import DENSE, SPARSE, FusionConfig
from mao.rag.retrieval_package import (
    PACKAGE_SCHEMA,
    RetrievalPackageError,
    load_package,
    parse_package,
    strategy_registry,
    with_digest,
)

CHUNKER = "whole-document@1.0.0"
DENSE_ID = "e" * 64


def _fusion(chunker: str = CHUNKER, dense: str = DENSE_ID) -> FusionConfig:
    return FusionConfig(method="rrf", depth=100, weights={DENSE: 1.0, SPARSE: 1.0}, rrf_k=30,
                        legs={"dense": dense, "sparse": "mao-sparse-v1"}, chunker_id=chunker)


def _body(**overrides: Any) -> dict[str, Any]:
    fusion = _fusion()
    components: dict[str, Any] = {
        "corpus": {"artifact_id": "mao-corpus-source", "revision": "a" * 40, "documents_sha256": "b" * 64},
        "chunking": {"manifest_id": "mao-chunk-v1", "chunker_id": CHUNKER, "chunk_ids_digest": "c" * 64},
        "sparse": {"manifest_id": "mao-sparse-v1", "output_sha256": "d" * 64, "tokenizer_id": "lowercase-whitespace@1.0.0",
                   "implementation": "rank_bm25.BM25Okapi", "k1": 1.5, "b": 0.75, "chunker_id": CHUNKER},
        "dense": {"manifest_id": "mao-vector-v1", "model_id": "NeuML/pubmedbert-base-embeddings",
                  "model_revision": "f" * 40, "identity": DENSE_ID, "vectors_sha256": "1" * 64,
                  "chunker_id": CHUNKER, "collection_contract": "mao.rag.vector_topology/1.0.0",
                  "search": {"mode": "exact"}},
        "fusion": {"config": fusion.as_dict(), "config_digest": fusion.digest()},
        "reranker": None,
        "graph": None,
        "ontology": {"query_expansion": "mao.rag.retrieval.graph._expand_query", "manifest_id": "mao-ontology-v1"},
        "benchmark": {"benchmark_id": "mao-retrieval-benchmark-v1", "fingerprint": "2" * 64},
        "serving": {"alias": "mao_retrieval", "collection": "mao_knowledge__dx_eeeeeeeeeeee", "top_n": 100},
        "rollback": {"previous": "legacy-incumbent", "collection": "mao_knowledge"},
    }
    body: dict[str, Any] = {"schema": PACKAGE_SCHEMA, "package_id": "mao-retrieval", "version": "1.0.0",
                            "status": "candidate", "components": components}
    for dotted, value in overrides.items():
        target = body["components"]
        *parents, leaf = dotted.split("__")
        for p in parents:
            target = target[p]
        target[leaf] = value
    return with_digest(body)


def test_a_consistent_package_parses_and_exposes_its_decisions() -> None:
    package = parse_package(_body())
    assert package.label == "mao-retrieval@1.0.0"
    assert package.reranker is None and package.graph is None
    assert package.fusion.digest() == _fusion().digest()
    assert package.dense_search.mode == "exact"
    assert package.alias == "mao_retrieval" and package.top_n == 100


def test_an_edit_after_digesting_is_refused() -> None:
    body = _body()
    body["components"]["serving"]["top_n"] = 20
    with pytest.raises(RetrievalPackageError, match="edited after it was digested"):
        parse_package(body)


@pytest.mark.parametrize("component", ["corpus", "chunking", "sparse", "dense", "fusion", "ontology", "benchmark",
                                       "serving", "rollback"])
def test_a_required_component_cannot_be_missing_or_none(component: str) -> None:
    body = _body()
    del body["components"][component]
    with pytest.raises(RetrievalPackageError):
        parse_package(with_digest(body))
    body = _body()
    body["components"][component] = None
    with pytest.raises(RetrievalPackageError):
        parse_package(with_digest(body))


def test_no_reranker_and_no_graph_must_be_declared_not_omitted() -> None:
    body = _body()
    del body["components"]["reranker"]
    with pytest.raises(RetrievalPackageError, match="every component is declared"):
        parse_package(with_digest(body))


def test_legs_over_different_chunk_sets_are_refused() -> None:
    with pytest.raises(RetrievalPackageError, match="do not index the package's chunk set"):
        parse_package(_body(sparse__chunker_id="section-aware@1.0.0"))


def test_a_fusion_measured_over_another_dense_artifact_is_refused() -> None:
    other = _fusion(dense="9" * 64)
    with pytest.raises(RetrievalPackageError, match="another dense artifact"):
        parse_package(_body(fusion={"config": other.as_dict(), "config_digest": other.digest()}))


def test_a_fusion_measured_over_another_chunker_is_refused() -> None:
    other = _fusion(chunker="section-aware@1.0.0")
    with pytest.raises(RetrievalPackageError, match="measured over"):
        parse_package(_body(fusion={"config": other.as_dict(), "config_digest": other.digest()}))


def test_a_fusion_config_whose_digest_moved_is_refused() -> None:
    config = _fusion().as_dict()
    with pytest.raises(RetrievalPackageError, match="config digest"):
        parse_package(_body(fusion={"config": config, "config_digest": "0" * 64}))


@pytest.mark.parametrize("path, value", [
    ("dense__model_revision", "main"),
    ("corpus__revision", "latest"),
])
def test_a_floating_revision_is_refused(path: str, value: str) -> None:
    with pytest.raises(RetrievalPackageError, match="40-hex"):
        parse_package(_body(**{path: value}))


def test_an_unpinned_reranker_is_refused() -> None:
    reranker = {"spec_id": "bge-reranker-v2-m3", "model_id": "BAAI/bge-reranker-v2-m3", "revision": "unpinned",
                "weights_sha256": "3" * 64}
    with pytest.raises(RetrievalPackageError, match="40-hex"):
        parse_package(_body(reranker=reranker))


def test_hnsw_search_needs_an_ef_and_exact_search_takes_none() -> None:
    assert parse_package(_body(dense__search={"mode": "hnsw", "hnsw_ef": 512})).dense_search.hnsw_ef == 512
    with pytest.raises(RetrievalPackageError):
        parse_package(_body(dense__search={"mode": "hnsw"}))
    with pytest.raises(RetrievalPackageError):
        parse_package(_body(dense__search={"mode": "exact", "hnsw_ef": 512}))


def test_the_alias_must_differ_from_the_collection_it_switches_to() -> None:
    with pytest.raises(RetrievalPackageError, match="alias"):
        parse_package(_body(serving__collection="mao_retrieval"))


def test_the_registry_loads_every_package_file_and_refuses_a_duplicate(tmp_path: Path) -> None:
    (tmp_path / "candidates").mkdir()
    (tmp_path / "retrieval_package.manifest.json").write_text(json.dumps(_body()), encoding="utf-8")
    other = copy.deepcopy(_body())
    other["version"] = "0.9.0"
    (tmp_path / "candidates" / "package.a.json").write_text(json.dumps(with_digest(other)), encoding="utf-8")
    assert set(strategy_registry(tmp_path)) == {"mao-retrieval@1.0.0", "mao-retrieval@0.9.0"}
    (tmp_path / "candidates" / "package.b.json").write_text(json.dumps(_body()), encoding="utf-8")
    with pytest.raises(RetrievalPackageError, match="declared twice"):
        strategy_registry(tmp_path)


def test_a_missing_file_is_a_typed_refusal(tmp_path: Path) -> None:
    with pytest.raises(RetrievalPackageError, match="no package file"):
        load_package(tmp_path / "absent.json")


def test_the_module_stays_off_torch_and_the_control_layer() -> None:
    import ast

    source = Path(__file__).resolve().parents[2].joinpath("mao/rag/retrieval_package.py").read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for forbidden in ("torch", "mao.control", "qdrant_client", "huggingface_hub"):
        assert not any(name == forbidden or name.startswith(forbidden + ".") for name in imported)
