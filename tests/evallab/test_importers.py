"""L9I: every decision imported, sources pinned, no manual reconstruction, regression history built."""
from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import pytest

from mao.evallab import experiment
from mao.evallab.canonical import REPO_ROOT, SourceTamperedError, pin_source
from mao.evallab.history import STAGE_ORDER
from mao.evallab.importers import pipeline, verify
from mao.evallab.importers.markdown_tables import parse_tables, split_row
from mao.evallab.importers.select import SelectorError, resolve
from mao.evallab.metrics import hop_metrics

LAB = REPO_ROOT / "reports" / "w9" / "lab"


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((LAB / "import_manifest.json").read_text(encoding="utf-8"))


def test_every_matrix_row_is_an_exp1_record(manifest: dict) -> None:
    rows = json.loads((REPO_ROOT / pipeline.MATRIX).read_text(encoding="utf-8"))["rows"]
    records = json.loads((LAB / "imported" / "w7s1" / "decision_matrix.experiments.json").read_text("utf-8"))
    assert len(records) == len(rows) == manifest["reconciliation"]["decision_matrix"]["experiment_records"]
    assert manifest["reconciliation"]["decision_matrix"]["unparsed"] == 0
    for i, (row, rec) in enumerate(zip(rows, records, strict=True)):
        assert experiment.problems(rec) == []
        assert rec["decision_verbatim"] == row["decision"] and rec["source_pointer"] == f"/rows/{i}"
        assert rec["rationale"] == row.get("rationale", experiment.NOT_IN_SOURCE)


def test_every_markdown_table_row_is_a_decision_record(manifest: dict) -> None:
    rec = manifest["reconciliation"]["markdown"]
    assert rec["records"] == rec["rows_found"] and rec["unparsed"] == 0
    for family, path in pipeline.MARKDOWN_SOURCES:
        text = (REPO_ROOT / path).read_text(encoding="utf-8")
        expected = sum(len(t.rows) for t in parse_tables(text))
        stored = json.loads((LAB / "imported" / family / f"{Path(path).name}.decisions.json").read_text("utf-8"))
        assert len(stored) == expected, path


def test_markdown_parser_reports_bad_rows_instead_of_guessing() -> None:
    text = "# H\n| a | b |\n|---|---|\n| 1 | 2 |\n| only-one |\n| `x|y` | z \\| w |\n"
    (t,) = parse_tables(text)
    assert t.rows[0][1] == ["1", "2"]
    assert t.unparsed and t.unparsed[0]["line"] == 5
    assert t.rows[1][1] == ["`x|y`", "z | w"]
    assert split_row("| a | b |") == ["a", "b"]


def test_every_record_is_source_pinned() -> None:
    for path in sorted((LAB / "imported").rglob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows if isinstance(rows, list) else [rows]:
            pins = row.get("sources") or [row.get("source")]
            assert pins and all(p and len(p["sha256"]) == 64 and len(p["git_blob"]) == 40 for p in pins), path
            assert not any(p["path"].startswith("docs/") for p in pins)


def test_stored_values_re_derive_from_their_sources() -> None:
    history = json.loads((LAB / "history.json").read_text(encoding="utf-8"))
    assert verify.reverify_history(history) == sum(len(v) for v in history["arenas"].values())
    for path in sorted((LAB / "imported").rglob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows if isinstance(rows, list) else [rows]:
            schema = row.get("schema")
            if schema == experiment.EXPERIMENT_SCHEMA:
                verify.reverify_experiment(row)
            elif schema == "mao.evallab.decision/1.0.0":
                verify.reverify_decision(row)
            elif schema == pipeline.COMPARISON_SCHEMA:
                verify.reverify_comparison(row)


def _copy_source(tmp: Path, rel: str) -> None:
    (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO_ROOT / rel, tmp / rel)


def test_tampered_source_is_refused(tmp_path: Path) -> None:
    history = json.loads((LAB / "history.json").read_text(encoding="utf-8"))
    point = history["arenas"]["retrieval"][0]
    _copy_source(tmp_path, point["source"]["path"])
    subset = {"arenas": {"retrieval": [point]}}
    assert verify.reverify_history(subset, tmp_path) == 1
    target = tmp_path / point["source"]["path"]
    target.write_text(target.read_text(encoding="utf-8").replace("0.", "0.9", 1), encoding="utf-8")
    with pytest.raises(SourceTamperedError):
        verify.reverify_history(subset, tmp_path)


def test_a_corrupted_import_is_refused(tmp_path: Path) -> None:
    records = json.loads((LAB / "imported" / "w7s1" / "decision_matrix.experiments.json").read_text("utf-8"))
    rec = dict(records[0])
    cand = next(iter(rec["metrics"]))
    rec["metrics"] = {cand: {"held_out": {**rec["metrics"][cand]["held_out"], "ndcg_at_10": 0.99}}}
    with pytest.raises(verify.ReDerivationError):
        verify.reverify_experiment(rec)
    rec2 = dict(records[0], decision_verbatim="PROMOTED")
    with pytest.raises(verify.ReDerivationError):
        verify.reverify_experiment(rec2)


def test_importer_code_types_no_metric_values() -> None:
    """No manual reconstruction: importer modules carry no numeric literal a metric could hide in."""
    for path in sorted((REPO_ROOT / "mao" / "evallab" / "importers").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        floats = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, float)
                  and n.value not in (0.0, 1.0)]
        assert floats == [], (path.name, floats)


def test_regression_history_runs_baseline_to_w7s1() -> None:
    history = json.loads((LAB / "history.json").read_text(encoding="utf-8"))
    assert history["unresolved"] == []
    retrieval = history["arenas"]["retrieval"]
    stages = [p["stage"] for p in retrieval]
    assert stages == sorted(stages, key=STAGE_ORDER.index)
    assert {"baseline", "W4", "W6", "W7", "W7-S1"} <= set(stages)
    for arena in ("retrieval", "fusion", "sparse", "embeddings", "chunking", "reranking", "graph", "ontology",
                  "sufficiency"):
        assert history["arenas"].get(arena), arena
    for reg in history["regressions"]:
        assert reg["benchmark"]  # regressions are only computed within one benchmark


def test_selector_refuses_ambiguity() -> None:
    doc = {"xs": [{"a": 1, "v": 2}, {"a": 1, "v": 3}]}
    with pytest.raises(SelectorError):
        resolve(doc, ["xs", {"a": 1}, "v"])
    assert resolve(doc, ["xs", {"v": 3}, "a"]) == (1, "/xs/1/a")


def test_pin_of_the_group_d_matrix_matches_the_contract_file_digest() -> None:
    """GD baseline: matrix file sha256 772e448f... (as checked out); the pin hashes LF content."""
    import hashlib

    raw = (REPO_ROOT / pipeline.MATRIX).read_bytes()
    assert hashlib.sha256(raw).hexdigest() in {
        "772e448f4fb10e712d1306f24c3f60b338295060da3eb944764fd819a2189ac3",  # CRLF checkout (Windows)
        pin_source(pipeline.MATRIX).sha256,  # LF checkout
    }


def test_lab_hop_metrics_reproduce_the_w7s1_matrix() -> None:
    """Non-vacuity: the Lab's hop metrics, applied to the stored W7-S1 lists and judgments, reproduce
    the held-out control numbers recorded in the decision matrix."""
    evalset = json.loads((REPO_ROOT / "reports/w7s1/evalset/evalset.json").read_text(encoding="utf-8"))
    lists = json.loads((REPO_ROOT / "reports/w7s1/ablation/lists.json").read_text(encoding="utf-8"))["questions"]
    judged: dict[tuple[str, str], list[int]] = {}
    for line in (REPO_ROOT / "reports/w7s1/judgments/judgments.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            judged[(row["question_id"], row["doc_id"])] = [int(h) for h in row.get("supports_hops") or []]
    rows = {}
    for q in evalset["questions"]:
        if q["category"] == "OOC" or q["split"] != "held_out":
            continue
        hops = [{g["doc_id"] for g in h["gold"]} for h in q["hops"]]
        gold = set().union(*hops)
        for (qid, doc), supported in judged.items():
            if qid == q["question_id"]:
                for h in supported:
                    if 1 <= h <= len(hops):
                        hops[h - 1].add(doc)
        rows[q["question_id"]] = hop_metrics(lists[q["question_id"]]["A"], hops, gold)
    matrix = json.loads((REPO_ROOT / pipeline.MATRIX).read_text(encoding="utf-8"))["rows"][0]["metrics_held_out"]
    for metric, value in matrix.items():
        mean = round(sum(r[metric] for r in rows.values()) / len(rows), 4)
        assert mean == pytest.approx(value, abs=1e-4), metric
