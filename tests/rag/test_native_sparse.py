"""B2: the Qdrant native sparse leg (local mode) against the rank_bm25 incumbent, on a fixture."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

pytest.importorskip("qdrant_client")
pytest.importorskip("rank_bm25")

import scripts.run_native_sparse_benchmark as ns  # noqa: E402
from mao.rag.chunking import SourceDocument, WholeDocumentChunker  # noqa: E402
from mao.rag.contracts import UNCALIBRATED  # noqa: E402
from scripts.run_chunking_benchmark import ChunkIndex, chunk_corpus  # noqa: E402

REPORT = Path(__file__).resolve().parents[2] / "reports" / "w5" / "vector" / "native_sparse_benchmark.json"
DOCS = (
    SourceDocument("PMC0000001", "Amyloid plaques accumulate in the hippocampus of Alzheimer disease patients."),
    SourceDocument("PMC0000002", "Thrombectomy restores flow in ischemic stroke and improves outcomes."),
    SourceDocument("PMC0000003", "Dietary fibre lowers blood pressure in adults with hypertension."),
    SourceDocument("PMC0000004", "Stroke outcomes after thrombectomy in the elderly: a stroke registry."),
)


@pytest.fixture(scope="module")
def index() -> ns.NativeSparseIndex:
    chunks = chunk_corpus(DOCS, WholeDocumentChunker())
    texts = {d.pmcid: d.text for d in DOCS}
    return ns.NativeSparseIndex([c.ref for c in chunks], [c.text_from(texts[c.doc_id]) for c in chunks])


def test_native_results_are_c3_with_c2_ids_and_an_honest_scale(index) -> None:
    results = index.search("thrombectomy stroke")
    assert results and all(r.has_c2_chunk_id for r in results)
    assert all(r.score_scale == UNCALIBRATED for r in results)  # not Okapi: the IDF differs
    assert [r.rank for r in results] == list(range(1, len(results) + 1))
    assert results[0].doc_id in {"PMC0000002", "PMC0000004"}


def test_repeated_query_terms_count_like_bm25okapi(index) -> None:
    ids, values = index.query_vector("stroke stroke outcomes zzz-unknown")
    by_term = dict(zip(ids, values, strict=True))
    assert by_term[index.vocabulary["stroke"]] == 2.0 and by_term[index.vocabulary["outcomes"]] == 1.0
    assert len(ids) == 2  # an out-of-vocabulary term scores nothing in either arm


def test_an_out_of_vocabulary_query_returns_nothing(index) -> None:
    assert index.search("qqqq") == ()


def test_the_top_document_agrees_with_the_incumbent_on_distinctive_queries(index) -> None:
    incumbent = ChunkIndex.build(DOCS, WholeDocumentChunker())
    for query in ("amyloid hippocampus", "fibre blood pressure", "thrombectomy restores flow"):
        assert index.search(query)[0].doc_id == incumbent.search(query, min_docs=1, max_chunks=10)[0].doc_id


def test_the_designed_idf_difference_is_stated() -> None:
    values = ns.okapi_vs_qdrant_idf(584, 500)
    assert values["okapi"] < 0 < values["qdrant"]
    assert values["qdrant"] == pytest.approx(math.log(1 + (584 - 500 + 0.5) / 500.5))


@pytest.mark.skipif(not REPORT.is_file(), reason="native sparse report not generated")
def test_the_committed_report_is_under_the_protocol() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert report["bias_exposed"] and report["known_bias"]
    assert {r["subset_id"] for r in report["runs"]} == {"sorted-id-prefix/44+16@1", "full"}
    assert all(r["comparison"]["protocol"] == "mao.eval.comparison/1.0.0" for r in report["runs"])
    assert {d["metric"] for d in report["deferred"]} >= {"native_hybrid"}
