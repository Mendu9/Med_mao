"""P2-5: the dense benchmark script, on a fixture corpus with a deterministic fake encoder.

No model is loaded: the fake encoder hashes words into the registered spec's 768
dimensions, so the artifact identities, C3 checks, comparisons and candidate
manifests are exercised exactly as the real run exercises them. The committed
report, when present, is checked for its pins.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

import scripts.run_dense_benchmark as bench
from mao.artifacts.index_manifest import combined_manifest_checksum, parse_index_manifest
from mao.eval.benchmark_contract import (
    PROVENANCE_CORPUS_DERIVATION,
    SPLIT_HELD_OUT,
    SPLIT_TUNING,
    BenchmarkQuery,
    BenchmarkSet,
    Judgement,
    query_id_for,
)
from mao.eval.run_record import QuerySubset
from mao.rag.chunking import SectionAwareChunker, SourceDocument, WholeDocumentChunker
from mao.rag.contracts import COSINE, RetrievalResult
from mao.rag.dense_index import load_artifact
from mao.rag.embedding_registry import EmbeddingSpec, get_spec

REPO = Path(__file__).resolve().parents[2]
REPORT = REPO / "reports" / "w5" / "dense" / "dense_benchmark.json"
COMBINED_AT_73857DC = "bc697902016a55e1f4183f973b8d5db12d10d33a468c31de1b755afaa574eb52"
CORPUS_REV = "5a74767a457d2c07fdb116d0070f3ffe65d84338"
DOCS_SHA = "1a06ca1b6a22ae28b320c4462d337ce706337379dabbd80f5b91287c2ea60290"

DOCS = (
    SourceDocument("PMC0000001", "1. Introduction Amyloid plaques accumulate in the hippocampus. They are a "
                   "hallmark of Alzheimer disease. 2. Methods We imaged forty brains. 3. Results Plaque "
                   "load correlated with memory decline."),
    SourceDocument("PMC0000002", "Introduction Thrombectomy restores flow in ischemic stroke. Outcomes at "
                   "ninety days improved. Discussion Early reperfusion matters most."),
    SourceDocument("PMC0000003", "Background Dietary fibre lowers blood pressure in adults. Methods A "
                   "randomised trial compared fibre with placebo. Conclusions Fibre helps."),
)
SMALL = {"whole-document": WholeDocumentChunker(),
         "section-aware": SectionAwareChunker(max_words=12, overlap_sentences=1, min_section_words=3)}


class FakeEncoder:
    """Bag of hashed words in 768 dims; ``salt`` makes a different 'model'."""

    def __init__(self, spec: EmbeddingSpec, salt: str = "") -> None:
        self.spec = spec
        self.salt = salt

    def _vec(self, text: str) -> np.ndarray:
        out = np.zeros(self.spec.dimension, dtype=np.float32)
        for word in text.lower().replace(".", " ").split():
            out[int(hashlib.sha256((self.salt + word).encode()).hexdigest(), 16) % self.spec.dimension] += 1.0
        out[0] += 1e-3
        return out / np.linalg.norm(out)

    def encode_documents(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        return np.stack([self._vec(self.spec.document_format.format(text=t)) for t in texts])

    def encode_queries(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        return np.stack([self._vec(self.spec.query_format.format(text=t)) for t in texts])

    def count_document_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(t.split()) + 2 for t in texts]


def _query(text: str, doc_id: str, split: str) -> BenchmarkQuery:
    return BenchmarkQuery(query_id=query_id_for("dense-test/1.0.0", text), query=text,
                          qrels=(Judgement(doc_id=doc_id, grade=3),), domain="general_health", split=split)


@pytest.fixture()
def benchmark() -> BenchmarkSet:
    return BenchmarkSet(
        benchmark_id="dense-test", generator_version="dense-test/1.0.0", corpus_revision="a" * 40,
        provenance_branch=PROVENANCE_CORPUS_DERIVATION, known_bias="DERIVED — titles.",
        queries=(
            _query("amyloid plaques hippocampus", "PMC0000001", SPLIT_TUNING),
            _query("thrombectomy ischemic stroke", "PMC0000002", SPLIT_TUNING),
            _query("dietary fibre blood pressure", "PMC0000003", SPLIT_HELD_OUT),
            _query("memory decline plaque load", "PMC0000001", SPLIT_HELD_OUT),
        ),
    )


@pytest.fixture()
def cells(benchmark, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bench, "CHUNKERS_BY_NAME", SMALL)
    plan = (("pubmedbert-base", "whole-document"), ("pubmedbert-base", "section-aware"),
            ("bge-base", "whole-document"), ("bge-base", "section-aware"))
    loads: list[str] = []

    def load(spec_id: str) -> FakeEncoder:
        loads.append(spec_id)
        return FakeEncoder(get_spec(spec_id), salt=spec_id)

    measured = bench.measure(DOCS, benchmark, load, plan=plan, subsets=(QuerySubset.whole_set(benchmark),),
                             root=tmp_path, corpus_revision=CORPUS_REV, documents_sha256=DOCS_SHA)
    return measured, loads, tmp_path


def test_each_encoder_is_loaded_once_and_every_cell_is_a_verified_artifact(cells) -> None:
    measured, loads, root = cells
    assert loads == ["pubmedbert-base", "bge-base"]  # one model-bearing encoder at a time (S3)
    assert len(measured) == 4 and all(c.built_now for c in measured)
    for cell in measured:
        again = load_artifact(cell.artifact.directory, expected=cell.artifact.identity)
        assert again.vectors_sha256 == cell.artifact.vectors_sha256
        assert cell.artifact.identity.embedding.model_id == get_spec(cell.spec_id).document.model_id
    digests = {c.artifact.identity.digest for c in measured}
    assert len(digests) == 4  # model and chunking both move the identity


def test_equal_dimension_models_never_share_an_identity(cells) -> None:
    measured, _, _ = cells
    by = {(c.spec_id, c.chunker_name): c for c in measured}
    a, b = by[("pubmedbert-base", "whole-document")], by[("bge-base", "whole-document")]
    assert a.artifact.identity.embedding.dimension == b.artifact.identity.embedding.dimension
    assert a.artifact.identity.chunks == b.artifact.identity.chunks
    assert a.artifact.identity.digest != b.artifact.identity.digest


def test_a_rerun_reuses_verified_artifacts(benchmark, cells, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, root = cells
    again = bench.measure(DOCS, benchmark, lambda s: FakeEncoder(get_spec(s), salt=s),
                          plan=(("pubmedbert-base", "section-aware"),), subsets=(QuerySubset.whole_set(benchmark),),
                          root=root, corpus_revision=CORPUS_REV, documents_sha256=DOCS_SHA)
    assert not again[0].built_now


def test_the_leg_emits_c3_cosine_lists_with_c2_ids(cells) -> None:
    measured, _, _ = cells
    artifact = measured[1].artifact
    vector = FakeEncoder(get_spec("pubmedbert-base"), salt="pubmedbert-base").encode_queries(["amyloid"])[0]
    results = bench.search(artifact, vector, "dense.pubmedbert-base", min_docs=2, max_chunks=50)
    assert results and all(isinstance(r, RetrievalResult) and r.has_c2_chunk_id for r in results)
    assert all(r.score_scale == COSINE for r in results)
    assert [r.rank for r in results] == list(range(1, len(results) + 1))
    assert len({r.doc_id for r in results}) <= 2


def test_both_axes_are_compared_under_the_protocol(cells) -> None:
    measured, _, _ = cells
    comps = bench.comparisons(measured)
    axes = {(c["axis"], c["baseline"], c["candidate"]) for c in comps}
    assert ("chunk", "pubmedbert-base|whole-document", "pubmedbert-base|section-aware") in axes
    assert ("model", "pubmedbert-base|whole-document", "bge-base|whole-document") in axes
    assert ("model", "pubmedbert-base|section-aware", "bge-base|section-aware") in axes
    assert all(c["protocol"] == "mao.eval.comparison/1.0.0" and c["known_bias"] for c in comps)


def test_candidate_manifests_parse_pin_the_revision_and_do_not_move_the_checksum(cells) -> None:
    measured, _, _ = cells
    for cell in measured:
        data = bench.candidate_manifest(cell, observed_utc="2026-09-24T00:00:00+00:00", build_environment={})
        manifest = parse_index_manifest(data)
        assert manifest.model is not None and len(manifest.model.revision) == 40
        assert manifest.output.checksum_is_a_guarantee
        assert manifest.build_parameters["dense_index_identity"] == cell.artifact.identity.digest
    assert combined_manifest_checksum() == COMBINED_AT_73857DC


def test_the_plan_is_the_declared_grid() -> None:
    assert len(bench.PLAN) == 8
    assert [c for s, c in bench.PLAN if s == "pubmedbert-base"] == [
        "whole-document", "fixed-words", "sentence-pack", "section-aware"]
    assert {(s, c) for s, c in bench.PLAN if s != "pubmedbert-base"} == {
        ("bge-base", "whole-document"), ("bge-base", "section-aware"),
        ("medcpt", "whole-document"), ("medcpt", "section-aware")}


@pytest.mark.skipif(not REPORT.is_file(), reason="the dense benchmark report has not been generated")
def test_the_committed_report_carries_its_pins() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert report["bias_exposed"] is True and report["known_bias"]
    assert report["incumbent_whole_document_chunk_digest_matches_shipped"] is True
    assert report["combined_manifest_checksum"]["before"] == report["combined_manifest_checksum"]["after"]
    assert {lim["limitation"] for lim in report["limitations"]} >= {"hard_negatives", "leg_level_only"}
    for cell in report["cells"]:
        assert cell["result_lists"]["c3_checked_lists"] == 577


def _strings(node: object):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


#: A Windows drive, a POSIX root or a home directory: what a results file may not carry (P09, P11).
_ABSOLUTE = __import__("re").compile(r"\A(?:[A-Za-z]:[\\/]|[\\/])|[\\/](?:Users|home)[\\/]")


@pytest.mark.skipif(not REPORT.is_file(), reason="the dense benchmark report has not been generated")
def test_the_committed_report_holds_no_absolute_or_home_path() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert not Path(report["artifact_root"]).is_absolute() and not Path(report["hf_cache"]).is_absolute()
    assert [s for s in _strings(report) if _ABSOLUTE.search(s)] == []


def test_the_writer_records_paths_relative_to_home_or_the_repository(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "someone"
    monkeypatch.setattr(bench.Path, "home", classmethod(lambda cls: home))
    assert bench.portable_path(home / ".cache" / "mao" / "artifacts") == "~/.cache/mao/artifacts"
    assert bench.portable_path(bench._REPO_ROOT / "build" / "x") == "build/x"
    with pytest.raises(ValueError):
        bench.portable_path(tmp_path / "elsewhere")
