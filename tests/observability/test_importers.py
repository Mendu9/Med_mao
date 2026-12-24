"""O1X: the tracked W4-W7S1 run records and checkpoints import into RE-1 and render (on the tracked files)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from mao.observability import adapters, explorer, importers
from mao.observability.importers import ImportedRun
from mao.observability.reader import load_runs
from mao.observability.writer import write_run

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def imported() -> list[ImportedRun]:
    return importers.import_all(REPO)


def _by(imported: list[ImportedRun], source_id: str, label: str | None = None) -> ImportedRun:
    return next(i for i in imported if i.source_id == source_id and (label is None or i.label == label))


def _jsonl(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (REPO / path).read_text(encoding="utf-8").splitlines() if line.strip()]


class TestEveryCataloguedRecordImports:
    def test_every_wave_w4_to_w7s1_is_represented(self, imported: list[ImportedRun]) -> None:
        assert {"W4", "W6", "W7", "W7S1"} <= {i.wave for i in imported}
        assert {s.source_id for s in importers.SOURCES} == {i.source_id for i in imported}

    def test_the_counts_match_the_records(self, imported: list[ImportedRun]) -> None:
        arms = {i.source_id: 0 for i in imported}
        for i in imported:
            arms[i.source_id] += 1
        assert arms["w4.graph_ablation"] == 5 and arms["w4.graph_ablation_noise"] == 2
        assert arms["w7s1.ablation_lists"] == 14 and arms["w7.incumbent_rerank"] == 1

    def test_each_run_writes_reads_back_and_validates(self, imported: list[ImportedRun], tmp_path: Path) -> None:
        for item in imported:
            write_run(tmp_path, item.run)
        runs, refused = load_runs(tmp_path)
        assert refused == [] and sorted(r.run_id for r in runs) == sorted(i.run.run_id for i in imported)

    def test_run_ids_are_unique_and_deterministic(self, imported: list[ImportedRun]) -> None:
        ids = [i.run.run_id for i in imported]
        assert len(ids) == len(set(ids))
        assert ids == [i.run.run_id for i in importers.import_all(REPO)]

    def test_the_committed_index_is_what_the_import_produces(self, imported: list[ImportedRun]) -> None:
        from scripts.w10_import_runs import INDEX_PATH, build_index

        assert json.loads(INDEX_PATH.read_text(encoding="utf-8")) == json.loads(
            json.dumps(build_index(imported), sort_keys=True))

    def test_every_measuring_run_carries_its_pinned_threads(self, imported: list[ImportedRun]) -> None:
        assert all(i.run.header.environment["torch_num_threads"] >= 1 for i in imported)


class TestTheProjectionIsFaithful:
    @pytest.mark.parametrize("source_id, arm", [("w4.graph_ablation", "graph_1hop"), ("w7.incumbent_fusion", "incumbent"),
                                                ("w4.graph_ablation_noise", "no_graph")])
    def test_an_ablation_arm_keeps_every_mapped_checkpoint_field(self, imported: list[ImportedRun], source_id: str,
                                                                 arm: str) -> None:
        source = next(s for s in importers.SOURCES if s.source_id == source_id)
        record = json.loads((REPO / source.path).read_text(encoding="utf-8"))
        path = importers._checkpoint_path(REPO, source.path, record["results"][arm]["checkpoint"])
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        run = _by(imported, source_id, arm).run
        assert adapters.run_to_checkpoint_fields(run) == adapters.checkpoint_mapped_fields(lines)
        assert run.header.code == adapters.split_git_sha(record["provenance"]["git_sha"])
        assert explorer.terminal_state(run)["state"] == "SUCCEEDED"

    def test_the_baseline_goes_through_the_o1a_adapter(self, imported: list[ImportedRun]) -> None:
        run = _by(imported, "baseline").run
        lines = _jsonl("reports/baseline.checkpoint.jsonl")
        assert adapters.run_to_checkpoint_fields(run) == adapters.checkpoint_mapped_fields(lines)

    def test_the_incumbent_rerank_keeps_lists_scores_and_the_pinned_reranker(self, imported: list[ImportedRun]) -> None:
        record = json.loads((REPO / "reports/w7/incumbent/rerank/incumbent_rerank.json").read_text(encoding="utf-8"))
        run = _by(imported, "w7.incumbent_rerank").run
        tables = explorer.rank_tables(run)
        first = record["queries"][0]
        fusion = next(t for t in tables if t["stage_id"] == "u0001.fusion")
        rerank = next(t for t in tables if t["stage_id"] == "u0001.rerank")
        assert [r["doc_id"] for r in fusion["rows"]] == first["fusion_docs"]
        assert [(r["doc_id"], r["score"]) for r in rerank["rows"]] == list(zip(first["rerank_docs"],
                                                                                first["rerank_scores"], strict=True))
        assert run.header.identities["models"] == [
            "model:hf/BAAI/bge-reranker-v2-m3@953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"]

    def test_w7s1_arm_a_keeps_its_scores_and_c_its_graph_counts(self, imported: list[ImportedRun]) -> None:
        record = json.loads((REPO / "reports/w7s1/ablation/lists.json").read_text(encoding="utf-8"))
        qid, lists = sorted(record["questions"].items())[0]
        arm_a = explorer.rank_tables(_by(imported, "w7s1.ablation_lists", "A").run)[0]
        assert [(r["doc_id"], r["raw_score"]) for r in arm_a["rows"]] == list(zip(lists["A"], lists["A_scores"], strict=True))
        graph = explorer.graph_contribution(_by(imported, "w7s1.ablation_lists", "C@0.25").run)[0]
        assert graph["kind"] == "graph" and graph["n_entities"] == len(lists["seeds"])
        assert graph["n_documents_contributed"] == len(lists["graph"]["C"]["documents"])
        assert explorer.graph_contribution(_by(imported, "w7s1.ablation_lists", "B").run)[0]["kind"] == "ontology"

    def test_w7s1_records_never_claim_a_clean_tree(self, imported: list[ImportedRun]) -> None:
        for item in imported:
            if item.wave == "W7S1":
                assert item.run.header.code["dirty"] is True

    def test_w7s1_served_keeps_lists_latency_and_the_label(self, imported: list[ImportedRun]) -> None:
        record = json.loads((REPO / "reports/w7s1/sufficiency/served.json").read_text(encoding="utf-8"))
        run = _by(imported, "w7s1.sufficiency_served").run
        ver = explorer.verification(run)
        assert ver["n_passed"] == sum(1 for q in record["questions"].values() if q["sufficient"])
        assert ver["n_passed"] + ver["n_failed"] == len(record["questions"])
        assert explorer.latency(run)["run_ms"] == pytest.approx(sum(q["local_ms"] for q in record["questions"].values()))


class TestNothingButIdentifiersIsImported:
    def test_query_derived_text_never_reaches_a_run(self, imported: list[ImportedRun]) -> None:
        record = json.loads((REPO / "reports/w7s1/ablation/lists.json").read_text(encoding="utf-8"))
        terms = {q["normalisation_terms"] for q in record["questions"].values() if q["normalisation_terms"]}
        text = "\n".join(json.dumps(e.as_dict()) for i in imported if i.wave == "W7S1" for e in i.run.events)
        assert terms and not any(term in text for term in terms)

    def test_the_history_is_not_changed(self, tmp_path: Path) -> None:
        source = next(s for s in importers.SOURCES if s.source_id == "w7.incumbent_rerank")
        before = (REPO / source.path).read_bytes()
        record = json.loads(before)
        snapshot = copy.deepcopy(record)
        importers.import_source(REPO, source)
        assert (REPO / source.path).read_bytes() == before and record == snapshot

    def test_a_record_without_a_code_identity_is_refused_not_guessed(self) -> None:
        source = importers.HistoricalSource("x", "W7S1", "w7s1_served", "reports/w7s1/sufficiency/served.json",
                                            tracked_at_utc="2026-09-26T21:11:57Z")
        with pytest.raises(ValueError, match="names no code"):
            importers.import_source(REPO, source)


class TestTheImportScript:
    def test_write_is_append_only(self, imported: list[ImportedRun], tmp_path: Path) -> None:
        from scripts.w10_import_runs import write_runs

        subset = imported[:3]
        assert write_runs(subset, tmp_path) == (3, 0)
        assert write_runs(subset, tmp_path) == (0, 3)
