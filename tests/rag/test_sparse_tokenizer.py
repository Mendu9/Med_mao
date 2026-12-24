"""P2-6: the BM25 leg tokenizes with the tokenizer its manifest declares.

Three properties, each at the boundary that matters:

* **The incumbent is byte-identical.** Under the shipped manifest
  (``lowercase-whitespace@1.0.0``, k1 1.5, b 0.75) scores and rankings equal the
  old ``text.lower().split()`` path exactly — not approximately.
* **The declared tokenizer is the one used, for corpus AND query.** A manifest
  naming ``biomedical@1.0.0`` makes ``(IL-6),`` in a document matchable by the
  query ``IL-6``; the incumbent cannot match it. Provenance names the tokenizer.
* **An undeclared tokenizer disables BM25.** It never substitutes another one.

Plus the candidate manifests (parse, differ from the shipped one only where they
should, move no shipped checksum) and the benchmark script's core on a fixture
corpus small enough to reason about by hand.
"""
from __future__ import annotations

import importlib
import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from mao.artifacts.derived import write_descriptor
from mao.artifacts.index_manifest import (
    MANIFEST_DIR,
    IndexManifest,
    combined_manifest_checksum,
    load_index_manifest,
    parse_index_manifest,
    shipped_index_manifest,
)
from mao.artifacts.manifest import parse_manifest
from mao.rag.contracts import BM25_OKAPI, RetrievalResult, is_chunk_id
from mao.rag.retrieval import sparse
from mao.rag.retrieval.tokenize import (
    BIOMEDICAL_STOP_TOKENIZER_ID,
    BIOMEDICAL_TOKENIZER_ID,
    INCUMBENT_TOKENIZER_ID,
    TOKENIZER_IDS,
)

rank_bm25 = pytest.importorskip("rank_bm25")
np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]
CANDIDATE_DIR = REPO / "manifests" / "candidates"
SHIPPED_SPARSE = MANIFEST_DIR / "sparse.manifest.json"

#: `combined_manifest_checksum()` at 13fb3b3 (the W40 foundation). A candidate
#: manifest is a file beside the shipped ones, never one of them.
COMBINED_CHECKSUM_AT_W40 = "bc697902016a55e1f4183f973b8d5db12d10d33a468c31de1b755afaa574eb52"

CORPUS_REVISION = "5a74767a457d2c07fdb116d0070f3ffe65d84338"

FIXTURE_TEXTS = [
    "Serum (IL-6), levels rose in COVID-19 patients; TNF-α did not.",
    "APOE4 carriers show amyloid plaques and Aβ42 deposition in the hippocampus.",
    "Tissue plasminogen activator (t-PA) is given within 4.5 hours of stroke onset.",
    "The the the of of and and in in is is it it to to.",
    "Amyloid amyloid plaques: the hippocampus and the cortex.",
    "IL-6 IL-6 signalling and interleukin 6 receptor blockade.",
]
FIXTURE_QUERIES = [
    "IL-6 in COVID-19",
    "amyloid plaques hippocampus",
    "t-PA stroke",
    "the",
    "APOE4 Aβ42",
    "nothing matches zzzz",
]


def _old_scores(texts: list[str], query: str) -> Any:
    """The pre-P2-6 leg, verbatim: default BM25Okapi over lower().split()."""
    index = rank_bm25.BM25Okapi([text.lower().split() for text in texts])
    return index.get_scores(query.lower().split())


def _old_search(texts: list[str], ids: list[str], query: str, n: int) -> list[tuple[str, float]]:
    """The pre-P2-6 `_bm25_search` ranking rule, verbatim."""
    scores = _old_scores(texts, query)
    top = np.argsort(scores)[::-1][:n]
    return [(ids[i], float(scores[i])) for i in top if scores[i] > 0]


def _manifest_with(**build_parameters: Any) -> IndexManifest:
    raw = json.loads(SHIPPED_SPARSE.read_text(encoding="utf-8"))
    raw["build_parameters"].update(build_parameters)
    return parse_index_manifest(raw)


def _pin():
    return parse_manifest(
        {
            "artifact_id": "mao-corpus-source",
            "repo": "ArunMendu/mao-corpus-source",
            "repo_type": "dataset",
            "revision": CORPUS_REVISION,
            "files": [{"path": "documents.parquet", "sha256": "0" * 64, "bytes": 1}],
        }
    )


def _derived(tmp_path: Path) -> Path:
    """A verified derived corpus at a NON-shipped location (descriptor-checked only)."""
    path = tmp_path / "corpus_v1_sparse.json"
    payload = {
        "schema": "mao.rag.retrieval.sparse_corpus/0.1.0",
        "chunker_id": "whole-document@1.0.0",
        "corpus_revision": CORPUS_REVISION,
        "corpus": FIXTURE_TEXTS,
        "chunk_ids": [f"fixture-{i}" for i in range(len(FIXTURE_TEXTS))],
        "metadata": [{"source": f"PMC{i}", "doc_id": f"PMC{i}"} for i in range(len(FIXTURE_TEXTS))],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    write_descriptor(path, source=_pin())
    return path


@pytest.fixture()
def leg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The sparse leg reset to unloaded, pointed at nothing but what a test writes."""
    monkeypatch.setenv("MAO_ARTIFACT_CACHE", str(tmp_path / "cold-artifact-cache"))
    monkeypatch.delenv("MAO_DISABLE_BM25", raising=False)
    monkeypatch.setattr(sparse, "_SPARSE_CORPUS_PATH", tmp_path / "absent-derived.json")
    monkeypatch.setattr(sparse, "_BM25_JSON_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(sparse, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
    monkeypatch.setattr(sparse, "_bm25_loaded", False)
    monkeypatch.setattr(sparse, "_bm25_index", None)
    monkeypatch.setattr(sparse, "_bm25_corpus", [])
    monkeypatch.setattr(sparse, "_bm25_chunk_ids", [])
    monkeypatch.setattr(sparse, "_bm25_metadata", [])
    monkeypatch.setattr(sparse, "_bm25_provenance", {})
    monkeypatch.setattr(sparse, "_bm25_parameters", None)
    return sparse


def _declare(monkeypatch: pytest.MonkeyPatch, manifest: IndexManifest) -> None:
    monkeypatch.setattr(sparse, "shipped_index_manifest", lambda kind: manifest)


# ---------------------------------------------------------------------------
# the pure helpers the leg and the benchmark share
# ---------------------------------------------------------------------------


class TestTheParameters:
    def test_the_incumbent_parameters_are_the_shipped_ones(self) -> None:
        declared = sparse.BM25Parameters.from_manifest(shipped_index_manifest("sparse"))
        assert declared == sparse.INCUMBENT_BM25
        assert declared.tokenizer_id == INCUMBENT_TOKENIZER_ID
        assert (declared.k1, declared.b) == (1.5, 0.75)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"tokenizer_id": "porter-stem@1.0.0"},
            {"tokenizer_id": "biomedical"},
            {"tokenizer_id": 3},
            {"k1": "1.5"},
            {"k1": True},
            {"k1": -0.1},
            {"k1": float("nan")},
            {"b": 1.5},
            {"b": -0.1},
            {"implementation": "pyserini.Lucene"},
        ],
    )
    def test_a_build_the_leg_cannot_honour_is_refused(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(sparse.BM25ParameterError):
            sparse.BM25Parameters.from_manifest(_manifest_with(**overrides))

    def test_as_dict_is_what_a_manifest_declares(self) -> None:
        assert sparse.INCUMBENT_BM25.as_dict() == {
            "k1": 1.5,
            "b": 0.75,
            "tokenizer_id": INCUMBENT_TOKENIZER_ID,
            "implementation": "rank_bm25.BM25Okapi",
        }


class TestTheIncumbentIsByteIdentical:
    @pytest.mark.parametrize("query", FIXTURE_QUERIES)
    def test_scores_equal_the_old_path_exactly(self, query: str) -> None:
        index = sparse.build_bm25_index(FIXTURE_TEXTS, sparse.INCUMBENT_BM25)
        new = sparse.bm25_scores(index, query, sparse.INCUMBENT_BM25)
        old = _old_scores(FIXTURE_TEXTS, query)
        assert new.tolist() == old.tolist()  # exact float equality, not isclose

    @pytest.mark.parametrize("query", FIXTURE_QUERIES)
    def test_the_leg_ranks_exactly_as_before(self, leg, tmp_path, query: str) -> None:
        leg._SPARSE_CORPUS_PATH = _derived(tmp_path)
        hits = leg._bm25_search(query, n=4)
        ids = [f"fixture-{i}" for i in range(len(FIXTURE_TEXTS))]
        assert [(h["chunk_id"], h["score"]) for h in hits] == _old_search(FIXTURE_TEXTS, ids, query, 4)


class TestTheLegReadsTheDeclaredTokenizer:
    def test_the_shipped_declaration_is_recorded_in_provenance(self, leg, tmp_path) -> None:
        leg._SPARSE_CORPUS_PATH = _derived(tmp_path)
        provenance = leg.bm25_corpus_provenance()
        assert provenance["verified"] is True
        assert provenance["tokenizer_id"] == INCUMBENT_TOKENIZER_ID
        assert (provenance["k1"], provenance["b"]) == (1.5, 0.75)

    def test_the_incumbent_cannot_match_punctuated_il6(self, leg, tmp_path) -> None:
        """The control: `(il-6),` is one whitespace token, so `IL-6` reaches only the
        document that spells it bare, and `(IL-6)` reaches nothing."""
        leg._SPARSE_CORPUS_PATH = _derived(tmp_path)
        assert [h["chunk_id"] for h in leg._bm25_search("IL-6", n=10)] == ["fixture-5"]
        assert leg._bm25_search("(IL-6)", n=10) == []

    def test_a_declared_biomedical_tokenizer_is_used_for_corpus_and_query(
        self, leg, tmp_path, monkeypatch
    ) -> None:
        _declare(monkeypatch, _manifest_with(tokenizer_id=BIOMEDICAL_TOKENIZER_ID))
        leg._SPARSE_CORPUS_PATH = _derived(tmp_path)
        assert leg.bm25_corpus_provenance()["tokenizer_id"] == BIOMEDICAL_TOKENIZER_ID
        # corpus side: '(IL-6),' became 'il-6'; query side: 'COVID-19' became 'covid-19'
        hits = leg._bm25_search("COVID-19", n=10)
        assert [h["chunk_id"] for h in hits] == ["fixture-0"]
        for query in ("(IL-6)", "IL-6"):
            hits = leg._bm25_search(query, n=10)
            assert {h["chunk_id"] for h in hits} == {"fixture-0", "fixture-5"}, query

    def test_declared_k1_and_b_reach_the_index(self, leg, tmp_path, monkeypatch) -> None:
        _declare(monkeypatch, _manifest_with(k1=0.9, b=0.4))
        leg._SPARSE_CORPUS_PATH = _derived(tmp_path)
        provenance = leg.bm25_corpus_provenance()
        assert (provenance["k1"], provenance["b"]) == (0.9, 0.4)
        assert (leg._bm25_index.k1, leg._bm25_index.b) == (0.9, 0.4)

    @pytest.mark.parametrize(
        "overrides",
        [{"tokenizer_id": "porter-stem@1.0.0"}, {"tokenizer_id": "biomedical@9.9.9"},
         {"implementation": "pyserini.Lucene"}, {"b": 7}],
    )
    def test_an_undeclared_build_disables_bm25_rather_than_substituting(
        self, leg, tmp_path, monkeypatch, caplog, overrides
    ) -> None:
        _declare(monkeypatch, _manifest_with(**overrides))
        leg._SPARSE_CORPUS_PATH = _derived(tmp_path)
        with caplog.at_level("ERROR", logger=leg.logger.name):
            assert leg._bm25_search("amyloid", n=5) == []
        assert leg._bm25_loaded is True
        assert leg._bm25_index is None
        assert leg._bm25_corpus == []
        assert leg._bm25_parameters is None
        assert leg.bm25_corpus_provenance().get("verified") is not True
        errors = [r for r in caplog.records if r.levelname == "ERROR"]
        assert errors and "BM25 disabled" in errors[0].getMessage()

    def test_an_undeclared_tokenizer_does_not_fall_back_to_the_legacy_corpus(
        self, leg, tmp_path, monkeypatch
    ) -> None:
        legacy = tmp_path / "bm25_corpus.json"
        legacy.write_text(json.dumps({"corpus": ["legacy"], "chunk_ids": ["l"]}), "utf-8")
        leg._BM25_JSON_PATH = legacy
        _declare(monkeypatch, _manifest_with(tokenizer_id="porter-stem@1.0.0"))
        leg._SPARSE_CORPUS_PATH = _derived(tmp_path)
        leg._load_bm25_from_disk()
        assert leg._bm25_corpus == []

    def test_the_legacy_json_keeps_the_incumbent_tokenizer_explicitly(
        self, leg, tmp_path, monkeypatch
    ) -> None:
        """No manifest describes the legacy corpus, so no declaration applies to it."""
        _declare(monkeypatch, _manifest_with(tokenizer_id=BIOMEDICAL_TOKENIZER_ID))
        legacy = tmp_path / "bm25_corpus.json"
        legacy.write_text(json.dumps({"corpus": FIXTURE_TEXTS, "chunk_ids": list("abcdef")}), "utf-8")
        leg._BM25_JSON_PATH = legacy
        provenance = leg.bm25_corpus_provenance()
        assert provenance["verified"] is False
        assert provenance["tokenizer_id"] == INCUMBENT_TOKENIZER_ID
        assert leg._bm25_parameters == sparse.INCUMBENT_BM25

    def test_the_legacy_pickle_keeps_the_incumbent_tokenizer(self, leg, tmp_path) -> None:
        import pickle

        pkl = tmp_path / "bm25_index.pkl"
        pkl.write_bytes(pickle.dumps({"corpus": FIXTURE_TEXTS, "chunk_ids": list("abcdef")}))
        leg._BM25_PICKLE_PATH = pkl
        assert leg.bm25_corpus_provenance()["tokenizer_id"] == INCUMBENT_TOKENIZER_ID

    def test_the_ingestion_build_keeps_the_incumbent_tokenizer(self, leg, tmp_path) -> None:
        leg._BM25_JSON_PATH = tmp_path / "written.json"
        leg._build_bm25_index([{"text": t, "chunk_id": str(i)} for i, t in enumerate(FIXTURE_TEXTS)])
        assert leg._bm25_parameters == sparse.INCUMBENT_BM25
        assert leg.bm25_corpus_provenance()["tokenizer_id"] == INCUMBENT_TOKENIZER_ID

    def test_an_index_without_its_tokenizer_answers_nothing(self, leg) -> None:
        """Never guess the tokenizer: an index whose parameters are missing is unusable."""
        leg._bm25_loaded = True
        leg._bm25_index = rank_bm25.BM25Okapi([["a"]])
        leg._bm25_corpus = ["a"]
        leg._bm25_parameters = None
        assert leg._bm25_search("a", n=3) == []


# ---------------------------------------------------------------------------
# candidate manifests
# ---------------------------------------------------------------------------


def _candidate_paths() -> list[Path]:
    return sorted(CANDIDATE_DIR.glob("sparse.*.manifest.json"))


class TestTheCandidateManifests:
    def test_one_exists_per_candidate_tokenizer(self) -> None:
        names = {p.name for p in _candidate_paths()}
        assert "sparse.biomedical.manifest.json" in names
        assert "sparse.biomedical-stop.manifest.json" in names

    @pytest.mark.parametrize("path", _candidate_paths(), ids=lambda p: p.name)
    def test_each_parses_and_differs_only_in_id_and_parameters(self, path: Path) -> None:
        manifest = load_index_manifest(path)
        shipped = json.loads(SHIPPED_SPARSE.read_text(encoding="utf-8"))
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert set(raw) == set(shipped)
        for key in shipped:
            if key in ("manifest_id", "build_parameters"):
                continue
            assert raw[key] == shipped[key], key
        assert manifest.manifest_id != shipped["manifest_id"]
        assert raw["build_parameters"] != shipped["build_parameters"]
        params = sparse.BM25Parameters.from_manifest(manifest)  # the leg could load it
        assert params.tokenizer_id in TOKENIZER_IDS

    def test_manifest_ids_are_unique(self) -> None:
        ids = [load_index_manifest(p).manifest_id for p in _candidate_paths()]
        assert len(ids) == len(set(ids))

    def test_the_tokenizer_manifests_declare_their_tokenizer_at_the_shipped_k1_b(self) -> None:
        for name, tokenizer_id in (
            ("sparse.biomedical.manifest.json", BIOMEDICAL_TOKENIZER_ID),
            ("sparse.biomedical-stop.manifest.json", BIOMEDICAL_STOP_TOKENIZER_ID),
        ):
            params = sparse.BM25Parameters.from_manifest(load_index_manifest(CANDIDATE_DIR / name))
            assert params == sparse.BM25Parameters(tokenizer_id, 1.5, 0.75)

    def test_no_shipped_checksum_moved(self) -> None:
        assert combined_manifest_checksum() == COMBINED_CHECKSUM_AT_W40

    def test_the_production_default_is_still_the_incumbent(self) -> None:
        declared = shipped_index_manifest("sparse").build_parameters
        assert declared["tokenizer_id"] == INCUMBENT_TOKENIZER_ID
        assert (declared["k1"], declared["b"]) == (1.5, 0.75)


# ---------------------------------------------------------------------------
# the benchmark script's core, on a fixture corpus
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bench_script():
    return importlib.import_module("scripts.run_sparse_benchmark")


def _documents(*, duplicate_of: int | None = None) -> tuple[Any, ...]:
    """The fixture as Corpus V1 documents; ``duplicate_of`` appends a byte-identical
    copy of that document as PMC99, which guarantees an exact score tie."""
    from mao.corpus.build import CorpusDocument, content_hash

    entries = [(f"PMC{i}", text) for i, text in enumerate(FIXTURE_TEXTS)]
    if duplicate_of is not None:
        entries.append(("PMC99", FIXTURE_TEXTS[duplicate_of]))
    return tuple(
        CorpusDocument(
            pmcid=pmcid, title=pmcid, journal="j", year="2020", doi="", pmid="",
            authors=(), article_type="research-article", license_id="cc-by",
            license_url="", copyright_statement="", pmc_url="", text=text,
            sha256=content_hash(text), word_count=len(text.split()), char_count=len(text),
        )
        for pmcid, text in entries
    )


def _benchmark():
    from mao.eval.benchmark_contract import (
        PROVENANCE_CORPUS_DERIVATION,
        BenchmarkQuery,
        BenchmarkSet,
        query_id_for,
    )

    queries = []
    for i, (text, relevant) in enumerate(
        [("IL-6 COVID-19", 0), ("amyloid hippocampus", 4), ("t-PA stroke", 2),
         ("APOE4 Aβ42", 1), ("interleukin 6 receptor", 5), ("(IL-6)", 5),
         ("plaques cortex", 4), ("COVID-19", 0)]
    ):
        queries.append(
            BenchmarkQuery.create(
                query_id=query_id_for("fixture/1", str(i)), query=text,
                qrels={f"PMC{relevant}": 3}, domain="general_health",
                split="held_out" if i % 2 else "tuning",
            )
        )
    return BenchmarkSet(
        benchmark_id="fixture", generator_version="fixture/1", corpus_revision=CORPUS_REVISION,
        provenance_branch=PROVENANCE_CORPUS_DERIVATION,
        known_bias="FIXTURE: title-derived, favours lexical retrieval", queries=tuple(queries),
    )


class TestTheBenchmarkCore:
    def test_the_corpus_is_the_whole_document_c2_corpus(self, bench_script) -> None:
        corpus = bench_script.sparse_corpus_from_documents(_documents(), corpus_revision=CORPUS_REVISION)
        assert corpus.doc_ids == tuple(f"PMC{i}" for i in range(len(FIXTURE_TEXTS)))
        assert all(is_chunk_id(cid) for cid in corpus.chunk_ids)
        assert corpus.texts == tuple(FIXTURE_TEXTS)

    def test_a_ranking_is_c3_bm25_with_c2_ids_and_ties_in_corpus_order(self, bench_script) -> None:
        corpus = bench_script.sparse_corpus_from_documents(
            _documents(duplicate_of=1), corpus_revision=CORPUS_REVISION
        )
        index = sparse.build_bm25_index(corpus.texts, sparse.INCUMBENT_BM25)
        results = bench_script.rank_query(index, corpus, "APOE4", sparse.INCUMBENT_BM25, top_k=50)
        assert [r.doc_id for r in results] == ["PMC1", "PMC99"], "exact tie, corpus order"
        assert results[0].score == results[1].score
        results = bench_script.rank_query(
            index, corpus, "APOE4 amyloid plaques hippocampus", sparse.INCUMBENT_BM25, top_k=50
        )
        for rank, result in enumerate(results, start=1):
            assert isinstance(result, RetrievalResult)
            assert result.score_scale == BM25_OKAPI
            assert result.retriever_id == "sparse.bm25"
            assert result.rank == rank
            assert result.has_c2_chunk_id
            assert result.score > 0
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)
        # ties broken by corpus order
        for a, b in itertools.pairwise(results):
            if a.score == b.score:
                assert corpus.doc_ids.index(a.doc_id) < corpus.doc_ids.index(b.doc_id)

    def test_top_k_caps_the_list(self, bench_script) -> None:
        corpus = bench_script.sparse_corpus_from_documents(_documents(), corpus_revision=CORPUS_REVISION)
        index = sparse.build_bm25_index(corpus.texts, sparse.INCUMBENT_BM25)
        assert len(bench_script.rank_query(index, corpus, "the and amyloid", sparse.INCUMBENT_BM25, top_k=2)) == 2

    def test_selection_prefers_the_incumbent_setting_on_a_tie(self, bench_script) -> None:
        scores = {(1.2, 0.6): 0.5, (1.5, 0.75): 0.5, (2.0, 0.9): 0.4}
        assert bench_script.select_k1_b(scores) == (1.5, 0.75)
        scores[(0.9, 0.4)] = 0.51
        assert bench_script.select_k1_b(scores) == (0.9, 0.4)

    def test_tokenizer_selection_is_argmax_then_declared_order(self, bench_script) -> None:
        assert bench_script.select_tokenizer({BIOMEDICAL_TOKENIZER_ID: 0.4, BIOMEDICAL_STOP_TOKENIZER_ID: 0.5}) == BIOMEDICAL_STOP_TOKENIZER_ID
        assert bench_script.select_tokenizer({BIOMEDICAL_TOKENIZER_ID: 0.5, BIOMEDICAL_STOP_TOKENIZER_ID: 0.5}) == BIOMEDICAL_TOKENIZER_ID

    def test_a_full_run_is_deterministic_and_under_the_protocol(self, bench_script) -> None:
        from mao.eval.run_record import QuerySubset

        corpus = bench_script.sparse_corpus_from_documents(_documents(), corpus_revision=CORPUS_REVISION)
        bench = _benchmark()
        subsets = [QuerySubset.whole_set(bench)]
        first = bench_script.run_benchmark(corpus, bench, subsets, k1_grid=(1.2, 1.5), b_grid=(0.6, 0.75))
        second = bench_script.run_benchmark(corpus, bench, subsets, k1_grid=(1.2, 1.5), b_grid=(0.6, 0.75))
        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)

        arms = {arm["arm_id"]: arm for arm in first["arms"]}
        assert {"incumbent", "biomedical", "biomedical-stop"} <= set(arms)
        assert arms["incumbent"]["parameters"]["tokenizer_id"] == INCUMBENT_TOKENIZER_ID
        # selection read the tuning split only
        assert first["selection"]["split"] == "tuning"
        assert set(first["selection"]["grid"]) == {"k1=1.2,b=0.6", "k1=1.2,b=0.75", "k1=1.5,b=0.6", "k1=1.5,b=0.75"}
        for entry in first["selection"]["grid"].values():
            assert set(entry) == {"ndcg_at_10"}
        # a 2x2 grid has every point on its boundary; the report must say so
        assert first["selection"]["chosen_on_grid_boundary"] is True
        assert any("edge of the declared grid" in c for c in first["caveats"])
        # every non-incumbent arm is compared with the incumbent under the protocol
        comparisons = first["comparisons"]
        assert comparisons
        for comparison in comparisons:
            assert comparison["protocol"] == "mao.eval.comparison/1.0.0"
            assert comparison["baseline"] == "incumbent"
            assert comparison["deciding_split"] == "held_out"
            assert "favours lexical" in comparison["known_bias"]
        # C3 was checked on every emitted list
        for arm in first["arms"]:
            assert arm["c3"]["score_scale"] == BM25_OKAPI
            assert arm["c3"]["lists_checked"] == len(bench.queries)
        assert first["query_form"]["form"] == "raw"
        destinations = {item["arm"]: item for item in first["not_taken"]}
        assert {"dense_only", "dense_bm25_fusion", "native_qdrant_sparse", "learned_sparse", "stemming"} <= set(destinations)

    def test_the_candidate_manifest_payload_changes_only_id_and_parameters(self, bench_script) -> None:
        shipped = json.loads(SHIPPED_SPARSE.read_text(encoding="utf-8"))
        params = sparse.BM25Parameters(BIOMEDICAL_TOKENIZER_ID, 1.2, 0.6)
        payload = bench_script.candidate_manifest_payload(shipped, manifest_id="x-candidate", params=params)
        parse_index_manifest(payload)
        assert payload["manifest_id"] == "x-candidate"
        assert payload["build_parameters"] == params.as_dict()
        assert {k: v for k, v in payload.items() if k not in ("manifest_id", "build_parameters")} == {
            k: v for k, v in shipped.items() if k not in ("manifest_id", "build_parameters")
        }
