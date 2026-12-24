"""P2-4: the chunking benchmark script, its candidate manifests and its report.

The core of ``scripts/run_chunking_benchmark.py`` is exercised on a
three-document fixture so it is covered without the real corpus; the committed
manifests and report are checked for shape, for their pins, and — when the
verified corpus is in the local cache — re-derived from Corpus V1.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.run_chunking_benchmark as bench
from mao.artifacts.index_manifest import (
    MANIFEST_DIR,
    MANIFEST_FILENAMES,
    combined_manifest_checksum,
    digest_of_items,
    load_index_manifest,
    parse_index_manifest,
    shipped_index_manifest,
)
from mao.eval.benchmark_contract import (
    PROVENANCE_CORPUS_DERIVATION,
    SPLIT_HELD_OUT,
    SPLIT_TUNING,
    BenchmarkQuery,
    BenchmarkSet,
    Judgement,
    query_id_for,
)
from mao.eval.comparison import INCUMBENT_SUBSET_ID, PROTOCOL_VERSION
from mao.eval.run_record import FULL_SET, QuerySubset
from mao.rag.chunking import (
    DEFAULT_CHUNKERS,
    FixedWordsChunker,
    SectionAwareChunker,
    SentencePackChunker,
    SourceDocument,
    WholeDocumentChunker,
)
from mao.rag.contracts import BM25_OKAPI, ChunkerId, RetrievalResult
from tests.rag.test_chunking import corpus_documents  # noqa: F401 - shared fixture

REPO = Path(__file__).resolve().parents[2]
CANDIDATE_DIR = REPO / "manifests" / "candidates"
REPORT = REPO / "reports" / "w4" / "chunking" / "chunking_benchmark.json"

#: combined_manifest_checksum() at the W40 foundation (13fb3b3), identical to
#: reports/baseline.json. Candidate manifests must not move it.
SHIPPED_COMBINED_CHECKSUM = "bc697902016a55e1f4183f973b8d5db12d10d33a468c31de1b755afaa574eb52"

BIAS = "DERIVED BENCHMARK — queries are document titles; favours lexical retrieval."

DOCS = (
    SourceDocument(
        pmcid="PMC0000001",
        text=(
            "1. Introduction Amyloid plaques accumulate in the hippocampus. They are a "
            "hallmark of Alzheimer disease. 2. Methods We imaged forty brains. "
            "3. Results Plaque load correlated with memory decline."
        ),
    ),
    SourceDocument(
        pmcid="PMC0000002",
        text=(
            "Introduction Thrombectomy restores flow in ischemic stroke. Outcomes at "
            "ninety days improved. Discussion Early reperfusion matters most."
        ),
    ),
    SourceDocument(
        pmcid="PMC0000003",
        text=(
            "Background Dietary fibre lowers blood pressure in adults. Methods A "
            "randomised trial compared fibre with placebo. Conclusions Fibre helps."
        ),
    ),
)


def _query(text: str, doc_id: str, split: str) -> BenchmarkQuery:
    return BenchmarkQuery(
        query_id=query_id_for("chunk-test/1.0.0", text),
        query=text,
        qrels=(Judgement(doc_id=doc_id, grade=3),),
        domain="general_health",
        split=split,
    )


@pytest.fixture()
def benchmark() -> BenchmarkSet:
    return BenchmarkSet(
        benchmark_id="chunk-test",
        generator_version="chunk-test/1.0.0",
        corpus_revision="a" * 40,
        provenance_branch=PROVENANCE_CORPUS_DERIVATION,
        known_bias=BIAS,
        queries=(
            _query("amyloid plaques hippocampus", "PMC0000001", SPLIT_TUNING),
            _query("thrombectomy ischemic stroke", "PMC0000002", SPLIT_TUNING),
            _query("dietary fibre blood pressure", "PMC0000003", SPLIT_HELD_OUT),
            _query("memory decline plaque load", "PMC0000001", SPLIT_HELD_OUT),
        ),
    )


SMALL = (
    WholeDocumentChunker(),
    FixedWordsChunker(window_words=8, overlap_words=2),
    SentencePackChunker(max_words=12, overlap_sentences=1),
    SectionAwareChunker(max_words=12, overlap_sentences=1, min_section_words=3),
)


# ---------------------------------------------------------------------------
# the leg: BM25 over chunk texts, C3 out
# ---------------------------------------------------------------------------


def test_the_leg_emits_c3_results_with_c2_ids_for_every_query(benchmark) -> None:
    for chunker in SMALL:
        index = bench.ChunkIndex.build(DOCS, chunker)
        for query in benchmark.queries:
            results = index.search(query.query, min_docs=2, max_chunks=50)
            assert results and all(isinstance(r, RetrievalResult) for r in results)
            assert all(r.has_c2_chunk_id for r in results)
            assert all(r.score_scale == BM25_OKAPI for r in results)
            assert all(r.retriever_id == "sparse.bm25" for r in results)
            assert [r.rank for r in results] == list(range(1, len(results) + 1))


def test_the_top_chunk_is_from_the_judged_document(benchmark) -> None:
    for chunker in SMALL:
        index = bench.ChunkIndex.build(DOCS, chunker)
        for query in benchmark.queries:
            (relevant,) = query.grades()
            assert index.search(query.query, min_docs=3, max_chunks=50)[0].doc_id == relevant


def test_the_cut_stops_at_enough_documents_or_the_chunk_cap() -> None:
    index = bench.ChunkIndex.build(DOCS, FixedWordsChunker(window_words=4, overlap_words=0))
    results = index.search("amyloid plaques", min_docs=3, max_chunks=500)
    docs_seen = {r.doc_id for r in results}
    assert len(docs_seen) == 3
    # stops at the first chunk that reaches the third distinct document
    assert results[-1].doc_id not in {r.doc_id for r in results[:-1]}
    capped = index.search("amyloid plaques", min_docs=3, max_chunks=2)
    assert len(capped) == 2


def test_ties_are_broken_by_chunk_order() -> None:
    index = bench.ChunkIndex.build(DOCS, FixedWordsChunker(window_words=4, overlap_words=0))
    results = index.search("zzzz-no-match", min_docs=3, max_chunks=500)
    positions = [index.position_of(r.chunk_id, r.doc_id) for r in results]
    assert positions == sorted(positions)


def test_the_incumbent_tokenizer_is_lowercase_whitespace() -> None:
    assert bench.tokenize("Amyloid  PLAQUES\thippocampus.") == [
        "amyloid",
        "plaques",
        "hippocampus.",
    ]


# ---------------------------------------------------------------------------
# the benchmark under the W40 protocol
# ---------------------------------------------------------------------------


def test_the_run_compares_every_candidate_with_whole_document(benchmark) -> None:
    subset = QuerySubset.whole_set(benchmark)
    payload = bench.benchmark_chunkers(
        DOCS, benchmark, SMALL, subsets=(subset,), min_docs=3, max_chunks=50
    )
    names = [entry["chunker_id"] for entry in payload["chunkers"]]
    assert names == [c.chunker_id.encode() for c in SMALL]
    assert payload["baseline_chunker_id"] == "whole-document@1.0.0"
    assert payload["known_bias"] == BIAS
    assert payload["protocol"] == PROTOCOL_VERSION
    for entry in payload["chunkers"]:
        (run,) = entry["runs"]
        assert run["subset_id"] == FULL_SET
        assert set(run["splits"]) == {SPLIT_TUNING, SPLIT_HELD_OUT}
        for split in run["splits"].values():
            assert {"ndcg_at_10", "recall_at_50"} <= set(split)
        if entry["chunker_id"] == "whole-document@1.0.0":
            assert run["comparison"] is None
        else:
            comparison = run["comparison"]
            assert comparison["baseline"] == "whole-document@1.0.0"
            assert comparison["candidate"] == entry["chunker_id"]
            assert comparison["deciding_split"] == SPLIT_HELD_OUT
            assert comparison["known_bias"] == BIAS
            assert comparison["verdict"] in {"better", "worse", "inconclusive"}
        assert run["c3_checked_lists"] == len(benchmark.queries)


def test_the_run_is_deterministic(benchmark) -> None:
    subset = QuerySubset.whole_set(benchmark)
    one = bench.benchmark_chunkers(DOCS, benchmark, SMALL, subsets=(subset,), min_docs=3,
                                   max_chunks=50)
    two = bench.benchmark_chunkers(DOCS, benchmark, SMALL, subsets=(subset,), min_docs=3,
                                   max_chunks=50)
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)


def test_the_run_refuses_to_start_without_the_reference(benchmark) -> None:
    subset = QuerySubset.whole_set(benchmark)
    with pytest.raises(ValueError, match="whole-document"):
        bench.benchmark_chunkers(DOCS, benchmark, SMALL[1:], subsets=(subset,), min_docs=3,
                                 max_chunks=50)


# ---------------------------------------------------------------------------
# chunk statistics
# ---------------------------------------------------------------------------


def test_statistics_for_the_reference_are_exact() -> None:
    chunks = bench.chunk_corpus(DOCS, WholeDocumentChunker())
    stats = bench.chunk_statistics(DOCS, chunks)
    assert stats["n_chunks"] == 3
    assert stats["chunks_per_doc"] == {"mean": 1.0, "median": 1.0, "max": 1, "min": 1}
    assert stats["indexed_chars"] == sum(len(d.text) for d in DOCS)
    assert stats["redundancy_ratio"] == 1.0
    assert stats["duplicate_text_rate"] == 0.0
    assert stats["sentence_split_rate"] == 0.0
    assert stats["unplaceable_chunks"] == 0
    assert stats["docs_without_chunks"] == 0


def test_overlap_shows_up_as_redundancy_and_fixed_windows_cut_sentences() -> None:
    chunks = bench.chunk_corpus(DOCS, FixedWordsChunker(window_words=4, overlap_words=2))
    stats = bench.chunk_statistics(DOCS, chunks)
    assert stats["redundancy_ratio"] > 1.5
    assert 0.0 < stats["sentence_split_rate"] < 1.0
    words = stats["chunk_words"]
    assert words["max"] == 4 and words["min"] >= 1
    assert set(words) == {"min", "p10", "p50", "p90", "max", "mean"}


def test_sentence_packing_never_cuts_a_sentence_on_the_fixture() -> None:
    for chunker in SMALL[2:]:
        stats = bench.chunk_statistics(DOCS, bench.chunk_corpus(DOCS, chunker))
        assert stats["sentence_split_rate"] == 0.0


def test_identical_documents_count_as_duplicate_text() -> None:
    twin = SourceDocument(pmcid="PMC0000009", text=DOCS[0].text)
    docs = (*DOCS, twin)
    stats = bench.chunk_statistics(docs, bench.chunk_corpus(docs, WholeDocumentChunker()))
    assert stats["duplicate_text_rate"] == pytest.approx(1 / 4)


# ---------------------------------------------------------------------------
# candidate manifests
# ---------------------------------------------------------------------------


def test_a_candidate_manifest_parses_and_pins_the_sorted_ids() -> None:
    chunker = SMALL[3]
    chunks = bench.chunk_corpus(DOCS, chunker)
    data = bench.candidate_manifest(chunker, chunks, observed_utc="2026-09-23T00:00:00+00:00")
    manifest = parse_index_manifest(data)
    assert manifest.index_kind == "chunk"
    assert manifest.chunker_id == chunker.chunker_id.encode()
    assert manifest.output.kind == "derivation"
    assert manifest.output.integrity == "content_digest"
    assert manifest.output.item_count == len(chunks)
    assert manifest.output.sha256 == digest_of_items(c.chunk_id for c in chunks)
    assert manifest.source == shipped_index_manifest("chunk").source
    params = manifest.build_parameters
    for key in ("granularity", "span_source", "word_tokenizer", "target_words", "overlap",
                "sentence_splitter", "section_rules", "parent_child", "normalization"):
        assert key in params, key
    assert params["normalization"] == "none; spans index canonical C1 text"


def _committed() -> list[Path]:
    return sorted(CANDIDATE_DIR.glob("chunk.*.manifest.json"))


def test_one_committed_candidate_manifest_per_non_incumbent_chunker() -> None:
    files = _committed()
    expected = {c.chunker_id.name for c in DEFAULT_CHUNKERS[1:]}
    assert {path.name.split(".")[1] for path in files} == expected
    by_name = {c.chunker_id.name: c for c in DEFAULT_CHUNKERS}
    for path in files:
        manifest = load_index_manifest(path)
        chunker = by_name[path.name.split(".")[1]]
        assert ChunkerId.parse(manifest.chunker_id) == chunker.chunker_id
        assert manifest.index_kind == "chunk"
        assert manifest.source == shipped_index_manifest("chunk").source
        assert manifest.output.item_count and manifest.output.item_count > 584
        assert manifest.extra.get("status") == "candidate"


def test_candidate_manifests_do_not_move_the_shipped_checksum() -> None:
    assert combined_manifest_checksum() == SHIPPED_COMBINED_CHECKSUM
    shipped = {MANIFEST_DIR / name for name in MANIFEST_FILENAMES.values()}
    assert not any(path in shipped for path in _committed())
    assert all(path.parent == CANDIDATE_DIR for path in _committed())


def test_committed_digests_re_derive_from_corpus_v1(corpus_documents) -> None:  # noqa: F811
    by_name = {c.chunker_id.name: c for c in DEFAULT_CHUNKERS}
    for path in _committed():
        manifest = load_index_manifest(path)
        chunker = by_name[path.name.split(".")[1]]
        ids = [c.chunk_id for c in bench.chunk_corpus(corpus_documents, chunker)]
        assert len(ids) == manifest.output.item_count, path.name
        assert digest_of_items(ids) == manifest.output.sha256, path.name


# ---------------------------------------------------------------------------
# the committed report
# ---------------------------------------------------------------------------


def test_the_committed_report_covers_every_chunker_on_both_declared_subsets() -> None:
    payload = json.loads(REPORT.read_text(encoding="utf-8"))
    assert payload["baseline_chunker_id"] == "whole-document@1.0.0"
    assert payload["known_bias"]
    assert payload["query_text"].startswith("raw")
    ids = [entry["chunker_id"] for entry in payload["chunkers"]]
    assert ids == [c.chunker_id.encode() for c in DEFAULT_CHUNKERS]
    for entry in payload["chunkers"]:
        assert {run["subset_id"] for run in entry["runs"]} == {INCUMBENT_SUBSET_ID, FULL_SET}
        for key in ("n_chunks", "chunks_per_doc", "indexed_chars", "redundancy_ratio",
                    "duplicate_text_rate", "sentence_split_rate", "chunk_words"):
            assert key in entry["statistics"], key
    deferred = {item["metric"] for item in payload["deferred"]}
    assert {"semantic_chunking", "dense_retrieval_quality", "embedding_build_time",
            "reranker_quality", "generation_quality", "latency"} <= deferred
