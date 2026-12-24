"""W3.4/C2: the benchmark path must measure the database the product serves.

`generate_golden_dataset` opened its own `chromadb.HttpClient` and named
`cfg.chroma_collection` directly, and the retrieval-validation step inside it
queried that raw collection. `cfg.vector_backend` defaults to `"qdrant"`, so on
a default deployment:

* the golden dataset was sampled from a Chroma collection nothing writes any
  more, and
* each generated question was kept or discarded on evidence from that same
  wrong corpus,

while every retrieval benchmark built on the result was reported as measuring
the product. That is audit blocker B4 standing on the measurement path, which is
the one place the Wave-3 exit gate has to be able to deny it.

Both sites now go through `mao.rag.vector_store` — `corpus_size` / `sample_corpus`
for the scan, and the declared dense read path `mao.rag.retriever._vector_search`
for the validation. These tests hold that boundary from both directions: no
client of its own, and the single store is what it actually calls.

No live Chroma and no live Qdrant.
"""

from __future__ import annotations

import ast
import logging
import pathlib

import pytest

from mao.domains import ALZHEIMERS

from mao.eval import retrieval_metrics
from mao.rag import vector_store

REPO = pathlib.Path(__file__).resolve().parents[2]
MODULE = REPO / "mao" / "eval" / "retrieval_metrics.py"

_CHUNK_TEXT = (
    "Donepezil treatment reduced hippocampal amyloid beta plaque burden in "
    "patients with mild Alzheimer disease, with cognitive outcomes measured by "
    "MMSE improving over twelve months of therapy."
)


def _sampled_chunk(chunk_id: str = "chunk-a") -> dict:
    return {
        "chunk_id": chunk_id,
        "doc_id": "PMC123",
        "source": "PMC123",
        "text": _CHUNK_TEXT,
        "metadata": {"chunk_id": chunk_id, "source": "PMC123", "domain": ALZHEIMERS},
    }


class TestItOpensNoVectorClientOfItsOwn:
    """The structural half: a behavioural test only walks the paths it walks."""

    @staticmethod
    def _client_constructions(path: pathlib.Path) -> set[str]:
        found: set[str] = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in {"HttpClient", "PersistentClient"}:
                found.add(f"chromadb.{func.attr}")
            if isinstance(func, ast.Name) and func.id in {"QdrantClient", "AsyncQdrantClient"}:
                found.add(func.id)
        return found

    def test_the_benchmark_module_builds_no_vector_client(self) -> None:
        offenders = self._client_constructions(MODULE)
        assert not offenders, (
            f"mao/eval/retrieval_metrics.py constructs {sorted(offenders)}. The "
            "benchmark path must read the corpus through mao.rag.vector_store, or "
            "it measures a different database from the one retrieval serves (B4)."
        )

    def test_it_names_no_collection_of_its_own(self) -> None:
        """A config-read collection name is the same defect one step smaller.

        Checked over the AST rather than the text, so the module can go on
        explaining in prose what it used to do without tripping its own guard.
        """
        named = {
            node.attr
            for node in ast.walk(ast.parse(MODULE.read_text(encoding="utf-8")))
            if isinstance(node, ast.Attribute)
            and node.attr in {"chroma_collection", "qdrant_collection"}
        }
        assert not named, (
            f"mao/eval/retrieval_metrics.py names {sorted(named)} itself. The collection "
            "comes from mao.rag.vector_store.collection_name(), which selects between "
            "two cfg fields that mao.core.workspace has already made per-worktree (§7.1)."
        )


class TestItSamplesThroughTheSingleStore:
    def test_an_empty_corpus_is_reported_without_naming_a_backend_it_did_not_read(
        self, monkeypatch, caplog
    ) -> None:
        monkeypatch.setattr(vector_store, "corpus_size", lambda *a, **k: 0)

        def _refuse(*args: object, **kwargs: object):
            pytest.fail("sample_corpus ran against an empty collection")

        monkeypatch.setattr(vector_store, "sample_corpus", _refuse)
        with caplog.at_level("WARNING"):
            assert retrieval_metrics.generate_golden_dataset(n_samples=5) == []
        assert "ChromaDB" not in caplog.text, (
            "the message still names ChromaDB, which is not necessarily what was read"
        )

    def test_an_unreachable_or_misconfigured_backend_degrades_rather_than_crashes(
        self, monkeypatch
    ) -> None:
        """Offline dataset generation must not take a run down, but it must also
        not silently produce a dataset from nowhere."""

        def _raise(*args: object, **kwargs: object) -> int:
            raise vector_store.VectorStoreError("vector_backend 'qdrnat' is not one of ...")

        monkeypatch.setattr(vector_store, "corpus_size", _raise)
        assert retrieval_metrics.generate_golden_dataset(n_samples=5) == []

    def test_the_dataset_is_built_from_what_the_single_store_returned(
        self, monkeypatch, tmp_path
    ) -> None:
        """End to end, with the store and the model at their seams.

        The three content filters are stubbed to True: what is under test is
        which corpus the rows came from, not whether a passage reads as clinical.
        """
        calls: list[int] = []

        monkeypatch.setattr(vector_store, "corpus_size", lambda *a, **k: 1)
        monkeypatch.setattr(
            vector_store,
            "sample_corpus",
            lambda limit, **k: calls.append(limit) or [_sampled_chunk()],
        )
        monkeypatch.setattr(retrieval_metrics, "_is_clinical_chunk", lambda text: True)
        monkeypatch.setattr(
            retrieval_metrics, "_question_uses_chunk_vocabulary", lambda q, t: True
        )
        monkeypatch.setattr(retrieval_metrics, "_is_specific_question", lambda q, t: True)
        monkeypatch.setattr(
            retrieval_metrics, "with_groq_retry", lambda fn: "Does donepezil reduce plaque?"
        )
        monkeypatch.setattr(
            retrieval_metrics, "_GOLDEN_DATASET_PATH", tmp_path / "golden_dataset.json"
        )

        searched: list[str] = []
        import mao.rag.retriever as retriever

        monkeypatch.setattr(
            retriever,
            "_vector_search",
            lambda query, n: searched.append(query) or [{"chunk_id": "chunk-a"}],
        )

        dataset = retrieval_metrics.generate_golden_dataset(n_samples=1)

        assert calls, "generate_golden_dataset did not scan through the single store"
        assert [row["relevant_chunk_ids"] for row in dataset] == [["chunk-a"]]
        assert searched == ["Does donepezil reduce plaque?"], (
            "retrieval validation did not go through the declared dense read path; "
            "validating against a raw collection query can keep or drop a question "
            "on evidence from a corpus the retriever never reads"
        )
        assert (tmp_path / "golden_dataset.json").exists()

    def test_validation_falls_back_to_bm25_when_the_dense_leg_misses(
        self, monkeypatch, tmp_path
    ) -> None:
        """The fallback existed before and is behaviour, not decoration."""
        monkeypatch.setattr(vector_store, "corpus_size", lambda *a, **k: 1)
        monkeypatch.setattr(vector_store, "sample_corpus", lambda limit, **k: [_sampled_chunk()])
        monkeypatch.setattr(retrieval_metrics, "_is_clinical_chunk", lambda text: True)
        monkeypatch.setattr(
            retrieval_metrics, "_question_uses_chunk_vocabulary", lambda q, t: True
        )
        monkeypatch.setattr(retrieval_metrics, "_is_specific_question", lambda q, t: True)
        monkeypatch.setattr(
            retrieval_metrics, "with_groq_retry", lambda fn: "Does donepezil reduce plaque?"
        )
        monkeypatch.setattr(
            retrieval_metrics, "_GOLDEN_DATASET_PATH", tmp_path / "golden_dataset.json"
        )

        import mao.rag.retriever as retriever

        bm25_calls: list[str] = []
        monkeypatch.setattr(retriever, "_vector_search", lambda query, n: [])
        monkeypatch.setattr(
            retriever,
            "_bm25_search",
            lambda query, n: bm25_calls.append(query) or [{"chunk_id": "chunk-a"}],
        )

        dataset = retrieval_metrics.generate_golden_dataset(n_samples=1)
        assert bm25_calls == ["Does donepezil reduce plaque?"]
        assert [row["relevant_chunk_ids"] for row in dataset] == [["chunk-a"]]


class TestTheRetiredAuditNoLongerTargetsACollectionNobodyUses:
    """Audit §7.1 — `mao/eval/audit_dataset.py` hardcoded the literal "mao_knowledge".

    It has zero importers and is RETIRE-marked, so it is on no measured path and
    W3.4 correctly left it alone with a census note. Per-worktree suffixes change
    that judgement: a bare name is no longer merely stale, it is a TRAP. Run from
    a Wave-4 worktree it would audit the unsuffixed collection and print a
    coverage percentage for a corpus that worktree does not serve, with nothing
    saying so.
    """

    MODULE = REPO / "mao" / "eval" / "audit_dataset.py"

    def test_it_states_no_collection_name_of_its_own(self) -> None:
        """Checked over the AST, not the text (R-41).

        A text grep would match the module's own docstring, which explains what
        it used to hardcode — so the guard would report "covered" for a file that
        had put the literal straight back. Docstrings and bare string statements
        are excluded; every other string constant is code.
        """
        tree = ast.parse(self.MODULE.read_text(encoding="utf-8"))
        prose = {
            id(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        }
        stated = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in prose
            and ("mao_knowledge" in node.value or node.value == "localhost")
        }
        assert not stated, (
            f"audit_dataset.py states {sorted(stated)} in code again. It must resolve "
            "its target through mao.rag.vector_store, which selects between two cfg "
            "fields the per-worktree suffix has already been applied to."
        )

    def test_it_refuses_rather_than_auditing_a_store_nothing_writes(
        self, monkeypatch, caplog
    ) -> None:
        """Under VECTOR_BACKEND=qdrant a ChromaDB audit measures the wrong database.

        Proved by the absence of a client construction: if it connected, the
        chromadb import inside it would be reached and the fake below would be
        called. It is not.
        """
        import chromadb

        from mao.eval import audit_dataset
        from mao.rag import vector_store

        def _refuse(*args, **kwargs):
            pytest.fail("the audit opened ChromaDB while VECTOR_BACKEND names qdrant")

        monkeypatch.setattr(chromadb, "HttpClient", _refuse)
        monkeypatch.setattr(vector_store, "cfg", vector_store.cfg.__class__(vector_backend="qdrant"))

        dataset = pathlib.Path(__file__).resolve().parents[2] / "mao" / "data" / "golden_dataset.json"
        if not dataset.exists():
            pytest.skip("golden_dataset.json is not present on this box")
        with caplog.at_level(logging.ERROR):
            audit_dataset.audit(dataset)
        assert any("ChromaDB only" in record.message for record in caplog.records), (
            "the audit neither connected nor said why"
        )
