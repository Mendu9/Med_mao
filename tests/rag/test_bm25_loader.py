"""The BM25 loader must degrade safely and must never reach the network.

R6 recorded three defects in this loader: it called ``hf_hub_download`` with no
``revision=`` (silently tracking a floating ``main``), it verified no checksum,
and it cached into ``local_dir="/tmp"``, which does not exist on Windows.

The corpus it downloaded is the legacy 161 MB blob that the P2-0 audit found
unpublishable — 35% of its PMC documents carry no redistribution right. So the
fix is not to pin that download but to remove it: without a local corpus the
retriever degrades to dense-only retrieval, which it already supports.

These tests are the regression guard against any of that returning.

W3.2 gave the loader a corpus it *is* allowed to use: one derived from the pinned
Corpus V1 artifact by an explicit build step and carrying a checksum recorded at
build time. `TestTheDerivedCorpusIsVerifiedNotFetched` covers the new branch, and
it is the same guarantee from the other side — the loader may verify what is
already local, and may never go and get it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mao.artifacts.derived import write_descriptor
from mao.artifacts.manifest import parse_manifest

# W3.5 moved the loader, its globals and its source text into
# `mao.rag.retrieval.sparse`. This file must point at the module that OWNS them:
# `_load_bm25_from_disk` reads `sparse`'s globals through its `global` statement,
# so patching a re-exported name on the `mao.rag.retriever` facade would rebind a
# name the loader never reads — the loader would run against the real corpus path
# and these assertions would inspect a stale reference. Green, and worthless.
# The source-text guards below have the same problem: the facade contains neither
# string, so they would pass trivially. Aliased so every assertion is unchanged.
from mao.rag.retrieval import sparse as retriever


@pytest.fixture()
def fresh_loader(monkeypatch, tmp_path):
    """Reset the module-level BM25 state so each test starts unloaded.

    W3.2 added a third source above the two legacy ones: a sparse corpus derived
    from the pinned Corpus V1 artifact. `_SPARSE_CORPUS_PATH` is redirected here
    for the same reason the other two paths are redirected in every test below —
    left alone it points into `mao/data/`, so "no corpus on disk" would silently
    become "no corpus unless a developer has run the materialization script", and
    these tests would report on whatever that developer happened to build. That is
    the exact class of defect this file exists to catch.
    """
    monkeypatch.setattr(
        retriever, "_SPARSE_CORPUS_PATH", tmp_path / "no-derived-corpus.json", raising=False
    )
    # F1(b): pin the artifact cache to an empty directory so the no-network
    # guarantee below cannot be satisfied by a machine whose real cache is already
    # warm. `resolve()` on an already-materialized artifact re-verifies from disk
    # and returns WITHOUT fetching, so on such a box "no hub download" is true for
    # the wrong reason. Cold cache means a fetch is the only way to succeed.
    monkeypatch.setenv("MAO_ARTIFACT_CACHE", str(tmp_path / "cold-artifact-cache"))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(retriever, "_bm25_loaded", False, raising=False)
    monkeypatch.setattr(retriever, "_bm25_index", None, raising=False)
    monkeypatch.setattr(retriever, "_bm25_corpus", [], raising=False)
    monkeypatch.setattr(retriever, "_bm25_chunk_ids", [], raising=False)
    monkeypatch.setattr(retriever, "_bm25_metadata", [], raising=False)
    monkeypatch.delenv("MAO_DISABLE_BM25", raising=False)
    return retriever


class TestDegradesWithoutACorpus:
    """V2: a fresh clone has no corpus on disk. That must not be fatal."""

    def test_loading_without_a_corpus_does_not_raise(self, fresh_loader, tmp_path) -> None:
        monkey_path = tmp_path / "absent.json"
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_BM25_JSON_PATH", monkey_path)
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()

    def test_loading_without_a_corpus_marks_the_attempt_complete(
        self, fresh_loader, tmp_path
    ) -> None:
        """``_bm25_loaded`` must be set, or every query retries the load."""
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()
        assert retriever._bm25_loaded is True

    def test_bm25_stays_disabled_rather_than_half_built(self, fresh_loader, tmp_path) -> None:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()
        assert retriever._bm25_index is None
        assert retriever._bm25_corpus == []


class TestNoNetworkFromTheLoader:
    def test_a_missing_corpus_triggers_no_hub_download(self, fresh_loader, tmp_path) -> None:
        """The floating, unverified download must be gone, not merely unused."""
        import huggingface_hub

        # Record rather than raise: the loader catches broadly, so an exception
        # here would be swallowed and the test would pass without proving anything.
        calls: list[dict] = []

        def record(*args: object, **kwargs: object) -> str:
            calls.append({"args": args, "kwargs": kwargs})
            return ""

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(huggingface_hub, "hf_hub_download", record)
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()

        assert calls == [], "the BM25 loader fetched an artifact; R6 forbids an unpinned fetch here"


class TestNoPosixOnlyCachePath:
    def test_the_module_hardcodes_no_tmp_directory(self) -> None:
        """``local_dir="/tmp"`` was POSIX-only and broke on this Windows box."""
        source = Path(retriever.__file__).read_text(encoding="utf-8")
        assert '"/tmp"' not in source
        assert "'/tmp'" not in source

    def test_the_module_no_longer_references_a_floating_hub_repo(self) -> None:
        source = Path(retriever.__file__).read_text(encoding="utf-8")
        assert "BM25_HF_REPO" not in source


class TestExplicitDisable:
    def test_disable_flag_skips_loading_entirely(self, fresh_loader, monkeypatch) -> None:
        monkeypatch.setenv("MAO_DISABLE_BM25", "1")
        retriever._load_bm25_from_disk()
        assert retriever._bm25_loaded is True
        assert retriever._bm25_index is None


class TestLoadsARealCorpusFromDisk:
    def test_a_local_corpus_is_still_loaded(self, fresh_loader, tmp_path) -> None:
        """Removing the download must not break the supported local path."""
        pytest.importorskip("rank_bm25")
        import json

        corpus_path = tmp_path / "bm25_corpus.json"
        corpus_path.write_text(
            json.dumps(
                {
                    "corpus": ["alpha beta gamma", "delta epsilon"],
                    "chunk_ids": ["c1", "c2"],
                    "metadata": [{"source": "a"}, {"source": "b"}],
                }
            ),
            encoding="utf-8",
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_BM25_JSON_PATH", corpus_path)
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()
        assert retriever._bm25_corpus == ["alpha beta gamma", "delta epsilon"]
        assert retriever._bm25_index is not None


CORPUS_REVISION = "5a74767a457d2c07fdb116d0070f3ffe65d84338"

LEGACY_CORPUS = {
    "corpus": ["legacy unverified text"],
    "chunk_ids": ["legacy-1"],
    "metadata": [{"source": "legacy"}],
}

#: Shaped like what `build_sparse_corpus` actually emits, including the
#: provenance keys F3 requires the loader to carry through.
DERIVED_CORPUS = {
    "schema": "mao.rag.retrieval.sparse_corpus/0.1.0",
    "chunker_id": "whole-document@1.0.0",
    "corpus_revision": CORPUS_REVISION,
    "corpus": ["verified pinned text about amyloid"],
    "chunk_ids": ["mao.chunk.v1:" + "a" * 64],
    "metadata": [{"source": "pinned", "doc_id": "PMC0000001"}],
}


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


def _write_derived(tmp_path, payload=None) -> Path:
    """A derived corpus plus the descriptor recorded when it was 'built'."""
    path = tmp_path / "corpus_v1_sparse.json"
    path.write_text(json.dumps(payload or DERIVED_CORPUS), encoding="utf-8")
    write_descriptor(path, source=_pin())
    return path


class TestTheDerivedCorpusIsVerifiedNotFetched:
    """The W3.2 branch: verify a local artifact, never acquire one."""

    def test_a_verified_derived_corpus_is_loaded(self, fresh_loader, tmp_path) -> None:
        pytest.importorskip("rank_bm25")
        derived = _write_derived(tmp_path)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", derived)
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()
        assert retriever._bm25_corpus == DERIVED_CORPUS["corpus"]
        assert retriever._bm25_index is not None

    def test_it_is_preferred_over_the_unverified_legacy_corpus(
        self, fresh_loader, tmp_path
    ) -> None:
        """Both present: the one carrying a checksum wins."""
        pytest.importorskip("rank_bm25")
        derived = _write_derived(tmp_path)
        legacy = tmp_path / "bm25_corpus.json"
        legacy.write_text(json.dumps(LEGACY_CORPUS), encoding="utf-8")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", derived)
            mp.setattr(retriever, "_BM25_JSON_PATH", legacy)
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()
        assert retriever._bm25_corpus == DERIVED_CORPUS["corpus"]

    def test_a_tampered_derived_corpus_disables_bm25(self, fresh_loader, tmp_path) -> None:
        derived = _write_derived(tmp_path)
        derived.write_text(
            json.dumps({"corpus": ["injected"], "chunk_ids": ["x"], "metadata": [{}]}),
            encoding="utf-8",
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", derived)
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()
        assert retriever._bm25_index is None
        assert retriever._bm25_loaded is True

    def test_a_tampered_derived_corpus_does_not_fall_back_to_an_unverified_one(
        self, fresh_loader, tmp_path
    ) -> None:
        """Falling back would make a checksum failure indistinguishable from
        having no pinned corpus at all, which is how the verification stops
        meaning anything."""
        pytest.importorskip("rank_bm25")
        derived = _write_derived(tmp_path)
        derived.write_text(json.dumps({"corpus": ["injected"], "chunk_ids": ["x"]}), "utf-8")
        legacy = tmp_path / "bm25_corpus.json"
        legacy.write_text(json.dumps(LEGACY_CORPUS), encoding="utf-8")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", derived)
            mp.setattr(retriever, "_BM25_JSON_PATH", legacy)
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()
        assert retriever._bm25_corpus != LEGACY_CORPUS["corpus"]
        assert retriever._bm25_index is None

    def test_a_refusal_is_logged_loudly(self, fresh_loader, tmp_path, caplog) -> None:
        derived = _write_derived(tmp_path)
        derived.write_text(json.dumps({"corpus": ["injected"], "chunk_ids": ["x"]}), "utf-8")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", derived)
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            with caplog.at_level("ERROR", logger=retriever.__name__):
                retriever._load_bm25_from_disk()
        assert "failed verification" in caplog.text

    def test_a_refusal_raises_nothing_on_the_query_path(self, fresh_loader, tmp_path) -> None:
        """`_bm25_search` is called from `retrieve()`; it must degrade, not raise."""
        derived = _write_derived(tmp_path)
        derived.write_text(json.dumps({"corpus": ["injected"], "chunk_ids": ["x"]}), "utf-8")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", derived)
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            assert retriever._bm25_search("amyloid") == []

    def test_a_derived_corpus_without_a_descriptor_is_ignored(
        self, fresh_loader, tmp_path
    ) -> None:
        """Unrecorded bytes are not a pinned artifact; the legacy path still runs."""
        pytest.importorskip("rank_bm25")
        orphan = tmp_path / "corpus_v1_sparse.json"
        orphan.write_text(json.dumps(DERIVED_CORPUS), encoding="utf-8")
        legacy = tmp_path / "bm25_corpus.json"
        legacy.write_text(json.dumps(LEGACY_CORPUS), encoding="utf-8")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", orphan)
            mp.setattr(retriever, "_BM25_JSON_PATH", legacy)
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()
        assert retriever._bm25_corpus == LEGACY_CORPUS["corpus"]

    def test_loading_a_verified_corpus_triggers_no_hub_download(
        self, fresh_loader, tmp_path
    ) -> None:
        """The verified branch is new code on the query path; it gets the same guard."""
        pytest.importorskip("rank_bm25")
        import huggingface_hub

        calls: list[dict] = []

        def record(*args: object, **kwargs: object) -> str:
            calls.append({"args": args, "kwargs": kwargs})
            return ""

        derived = _write_derived(tmp_path)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(huggingface_hub, "hf_hub_download", record)
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", derived)
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            retriever._load_bm25_from_disk()

        assert calls == [], "the verified load path fetched an artifact; R-18 forbids it"


class TestUnverifiedDataIsNeverQuiet:
    """F2 / 00_RULES "Never hide failures".

    Loading the legacy corpus is still allowed — that is deliberate and unchanged.
    What is not allowed is loading it quietly: a benchmark that measures whatever
    happens to be on disk and reports it as a result is precisely the condition B2
    exists to make impossible, and an INFO line saying "rebuilt from JSON corpus"
    does not tell anyone that the data has no pin behind it.
    """

    def _legacy_on_disk(self, tmp_path) -> Path:
        legacy = tmp_path / "bm25_corpus.json"
        legacy.write_text(json.dumps(LEGACY_CORPUS), encoding="utf-8")
        return legacy

    def test_the_legacy_json_load_warns_that_the_data_is_unverified(
        self, fresh_loader, tmp_path, caplog
    ) -> None:
        pytest.importorskip("rank_bm25")
        legacy = self._legacy_on_disk(tmp_path)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_BM25_JSON_PATH", legacy)
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            with caplog.at_level("WARNING", logger=retriever.__name__):
                retriever._load_bm25_from_disk()

        assert retriever._bm25_corpus == LEGACY_CORPUS["corpus"], "must still load"
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert warnings, "an unverified corpus loaded with no WARNING at all"
        text = caplog.text
        assert "UNVERIFIED" in text
        assert "NO checksum" in text
        assert "NOT reproducible" in text

    def test_the_legacy_pickle_load_warns_the_same_way(
        self, fresh_loader, tmp_path, caplog
    ) -> None:
        pytest.importorskip("rank_bm25")
        import pickle

        pkl = tmp_path / "bm25_index.pkl"
        pkl.write_bytes(pickle.dumps(LEGACY_CORPUS))
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", pkl)
            with caplog.at_level("WARNING", logger=retriever.__name__):
                retriever._load_bm25_from_disk()

        assert retriever._bm25_corpus == LEGACY_CORPUS["corpus"]
        assert "UNVERIFIED" in caplog.text

    def test_the_verified_load_is_not_smeared_with_the_same_warning(
        self, fresh_loader, tmp_path, caplog
    ) -> None:
        """A warning on every load would train operators to ignore it."""
        pytest.importorskip("rank_bm25")
        derived = _write_derived(tmp_path)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", derived)
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            with caplog.at_level("INFO", logger=retriever.__name__):
                retriever._load_bm25_from_disk()
        assert "UNVERIFIED" not in caplog.text
        assert "VERIFIED" in caplog.text


class TestTheLoaderRecordsWhatItActuallyLoaded:
    """F3: Task 9's §5.4 run record must name the pin THIS PROCESS measured."""

    def test_a_verified_load_reports_its_corpus_revision(
        self, fresh_loader, tmp_path
    ) -> None:
        pytest.importorskip("rank_bm25")
        derived = _write_derived(tmp_path)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", derived)
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            provenance = retriever.bm25_corpus_provenance()

        assert provenance["verified"] is True
        assert provenance["corpus_revision"] == CORPUS_REVISION
        assert provenance["schema"] == "mao.rag.retrieval.sparse_corpus/0.1.0"
        assert provenance["documents"] == len(DERIVED_CORPUS["corpus"])

    def test_an_unverified_load_reports_no_revision_at_all(
        self, fresh_loader, tmp_path
    ) -> None:
        """`None` is the honest answer, and it is what stops a §5.4 record
        claiming a pin the run never had."""
        pytest.importorskip("rank_bm25")
        legacy = tmp_path / "bm25_corpus.json"
        legacy.write_text(json.dumps(LEGACY_CORPUS), encoding="utf-8")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_BM25_JSON_PATH", legacy)
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            provenance = retriever.bm25_corpus_provenance()

        assert provenance["verified"] is False
        assert provenance["corpus_revision"] is None

    def test_provenance_comes_from_the_artifact_not_the_manifest_on_disk(
        self, fresh_loader, tmp_path
    ) -> None:
        """The whole point of F3: after a re-pin, the manifest and the running
        process disagree, and the run record must follow the process."""
        pytest.importorskip("rank_bm25")
        other = "0" * 39 + "1"
        payload = dict(DERIVED_CORPUS, corpus_revision=other)
        derived = _write_derived(tmp_path, payload)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(retriever, "_SPARSE_CORPUS_PATH", derived)
            mp.setattr(retriever, "_BM25_JSON_PATH", tmp_path / "absent.json")
            mp.setattr(retriever, "_BM25_PICKLE_PATH", tmp_path / "absent.pkl")
            provenance = retriever.bm25_corpus_provenance()

        assert provenance["corpus_revision"] == other
        assert provenance["corpus_revision"] != CORPUS_REVISION


def test_env_is_not_leaked_between_tests() -> None:
    assert os.getenv("MAO_DISABLE_BM25") in (None, "0")
