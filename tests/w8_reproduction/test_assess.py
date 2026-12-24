"""The evaluation and verdict stage (Gate-1 L-11), deterministic: synthetic ledgers and reproduction files built from
the committed canonical records; no model, no network, no Qdrant. Covers verdicts, every NOT_MEASURABLE route that
precedes the measures (refusals, interruption, incompleteness, exhausted resumptions, run stop, preflight,
guards, freshness, provider findings, ledger integrity), numeric attempt ordering, the 35-cell coverage report and
accounting that never sums ``aggregate_after_unit``."""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from scripts.w8_repro import ledger as L
from scripts.w8_repro.assess import HOSTED_MODELS, Cell, assess, attempts, matrix
from scripts.w8_repro.compare import canonical_record
from scripts.w8_repro.runner import Paths

LOCAL = Cell("ROUTE", "SLM_LOCAL_MINICPM", "tuning", 40)
HOSTED = Cell("ROUTE", "LLM", "held_out", 112)
HOSTED_RW = Cell("REWRITE", "LLM", "held_out", 26)


class FakeCommitter:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self, paths: Sequence[Path], message: str) -> str:
        self.n += 1
        return f"{self.n:040x}"


class Run:
    """A synthetic reproduction namespace with its ledger and anchors."""

    def __init__(self, root: Path) -> None:
        self.paths = Paths(root / "w8" / "reproduction")
        self.ledger = L.Ledger(self.paths.ledger)
        self.anchors_file = root / "tracked" / "anchors.jsonl"
        self.anchors = L.Anchors(self.anchors_file, FakeCommitter())

    def anchor(self) -> None:
        self.anchors.anchor(self.ledger)

    def report(self) -> dict[str, Any]:
        self.anchor()
        return assess(self.paths, self.anchors_file)

    def end(self, unit: str, charged: str, *, outcome: str = "completed", failures: Sequence[dict[str, Any]] = (),
            attempt: int = 1, **extra: Any) -> None:
        level1 = [f for f in failures if f.get("level") == 1]
        self.ledger.append("END", {"unit": unit, "charged_cell": charged, "outcome": outcome, "attempt": attempt,
                                   "failures": list(failures), "cell_not_measurable": bool(level1),
                                   "stops_run": any(f.get("stops_run") for f in level1),
                                   "consumes_resumption": bool(failures) and not level1,
                                   "totals": {"local_cpu_wall_hours": 0.0}, "files": {}, **extra})

    def complete(self, cell: Cell, *, attempt: int = 1, mutate: Callable[[list[dict[str, Any]]], None] | None = None,
                 weights: bool = True, model: str | None = None, id_prefix: str = "chatcmpl",
                 extra_raw: int = 0, hours: float = 0.0, totals_extra: dict[str, Any] | None = None) -> None:
        """One clean completed model pass of ``cell`` whose fresh records equal the recorded ones (then mutated)."""
        recorded = canonical_record(cell.role, cell.arm, cell.split)
        fresh = [dict(r) for r in recorded]
        if mutate is not None:
            mutate(fresh)
        unit = cell.unit
        self.ledger.append("START", {"unit": unit.name, "attempt": attempt, "files": {}})
        if weights and not cell.hosted:
            self.ledger.append("CHECKPOINT", {"unit": unit.name, "index": 0, "phase": "weights_verified",
                                              "weights_verified": True})
        run_dir = self.paths.runs_dir / cell.role.lower() / cell.arm.lower() / cell.split
        run_dir.mkdir(parents=True, exist_ok=True)
        run_name = f"run-{attempt}.jsonl"
        model_items = [r for r in fresh if r.get("floor") is None]
        events = [{"schema": "w8.run/1", "run_id": f"{unit.name}-{attempt}"}] + [
            {"type": "model.called", "attrs": {"item_id": r["item_id"], "resumed": False, "provider_ok": True}}
            for r in model_items]
        (run_dir / run_name).write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        raw = self.paths.raw(unit)
        raw.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"item_id": r["item_id"], "raw": f"text {r['item_id']}", "record": {"provider_ok": True}}
                for r in model_items] + [{"item_id": "stray", "raw": "x", "record": {}}] * extra_raw
        with raw.open("a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(r) + "\n" for r in rows))
        if cell.hosted:
            cap = self.paths.capture(unit)
            cap.parent.mkdir(parents=True, exist_ok=True)
            with cap.open("a", encoding="utf-8") as handle:
                for r in model_items:
                    handle.write(json.dumps({"record": "outcome", "status": 200, "item_id": r["item_id"],
                                             "id": f"{id_prefix}-{r['item_id']}",
                                             "model": model or HOSTED_MODELS[cell.arm],
                                             "system_fingerprint": "fp_1"}) + "\n")
        result = self.paths.result(unit, attempt)
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(json.dumps({"items": fresh}), encoding="utf-8")
        self.end(unit.name, cell.name, attempt=attempt, run_files=[run_name],
                 files={"result": L.file_state(result).to_json()},
                 totals={"local_cpu_wall_hours": hours, **(totals_extra or {})})


@pytest.fixture()
def run(tmp_path: Path) -> Run:
    return Run(tmp_path)


def _cell(report: dict[str, Any], cell: Cell) -> dict[str, Any]:
    return report["cells"][cell.name]


def _reasons(report: dict[str, Any], cell: Cell) -> str:
    return " | ".join(_cell(report, cell).get("reasons", []))


# --------------------------------------------------------------------------- coverage


def test_the_matrix_is_33_pending_and_2_verified() -> None:
    pending, verified = matrix()
    assert len(pending) == 33 and len(verified) == 2
    assert {c.name for c in verified} == {"cell:ROUTE:SLM_HOSTED_QWEN:held_out",
                                          "cell:EVIDENCE:SLM_HOSTED_QWEN:held_out"}


def test_an_empty_run_reports_35_cells_and_infers_nothing(run: Run) -> None:
    report = run.report()
    assert len(report["cells"]) == 35 and report["pending"] == 33 and report["verified"] == 2
    assert report["counts"] == {"NOT_MEASURABLE": 33, "VERIFIED (Join, 244/244)": 2}
    assert report["p2_prereq_w8_fresh_reexecution"] == "NOT MET"
    assert "not run" in _reasons(report, LOCAL) and _cell(report, LOCAL)["measures"] is None
    verified = [row for row in report["cells"].values() if row["verdict"].startswith("VERIFIED")]
    assert len(verified) == 2 and all(row["re_executed"] is False for row in verified)


# --------------------------------------------------------------------------- verdicts


def test_a_local_cell_with_identical_values_is_parsed_value_exact(run: Run) -> None:
    run.complete(LOCAL)
    cell = _cell(run.report(), LOCAL)
    assert cell["verdict"] == "REPRODUCED" and cell["exactness"] == "parsed-value exact"
    assert [a["attempt"] for a in cell["attempts"]] == [1] and cell["resumptions_used"] == 0


def test_a_local_cell_differing_on_one_item_is_not_reproduced(run: Run) -> None:
    def flip(fresh: list[dict[str, Any]]) -> None:
        item = next(r for r in fresh if r.get("floor") is None)
        item["value"] = "__different__"

    run.complete(LOCAL, mutate=flip)
    cell = _cell(run.report(), LOCAL)
    assert cell["verdict"] == "NOT_REPRODUCED" and len(cell["differing_items"]) == 1


def test_a_hosted_cell_is_reproduced_within_the_margin_never_exact(run: Run) -> None:
    run.complete(HOSTED)
    cell = _cell(run.report(), HOSTED)
    assert cell["verdict"] == "REPRODUCED" and cell["agreement"] == 1.0
    assert cell["tost"]["equivalent"] and cell["tost"]["point_difference"] == 0.0
    assert cell["wording"] == "reproduced within the declared equivalence margin" and "exactness" not in cell
    assert cell["provider"]["PROVIDER_FINGERPRINT_CHANGED"] is False


def test_provider_drift_makes_a_hosted_cell_not_measurable(run: Run) -> None:
    run.complete(HOSTED, model="openai/gpt-oss-20b")
    report = run.report()
    assert _cell(report, HOSTED)["verdict"] == "NOT_MEASURABLE" and "PROVIDER_DRIFT" in _reasons(report, HOSTED)


def test_a_response_id_repeated_across_cells_is_provenance_missing_for_both(run: Run) -> None:
    other = Cell("VERIFY", "LLM", "held_out", 71)
    run.complete(HOSTED, id_prefix="same")
    run.complete(other, id_prefix="same")
    # the two cells' item ids differ, so make one id collide explicitly
    cap = run.paths.capture(other.unit)
    rows = [json.loads(x) for x in cap.read_text(encoding="utf-8").splitlines()]
    first_hosted = json.loads(run.paths.capture(HOSTED.unit).read_text(encoding="utf-8").splitlines()[0])
    rows[0]["id"] = first_hosted["id"]
    cap.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    report = run.report()
    assert "PROVENANCE_MISSING" in _reasons(report, HOSTED) and "PROVENANCE_MISSING" in _reasons(report, other)


# --------------------------------------------------------------------------- NOT_MEASURABLE before any measure


def test_an_unreconciled_interruption_is_not_measurable(run: Run) -> None:
    run.ledger.append("START", {"unit": LOCAL.name, "attempt": 1, "files": {}})
    report = run.report()
    assert "not reconciled" in _reasons(report, LOCAL) and _cell(report, LOCAL)["measures"] is None


def test_refusals_before_work_are_not_passes(run: Run) -> None:
    run.ledger.append("START", {"unit": LOCAL.name, "attempt": 1, "files": {}})
    run.end(LOCAL.name, LOCAL.name, outcome="refused_before_work", refusal="environment")
    report = run.report()
    assert "not run (1 attempt(s) refused before work)" in _reasons(report, LOCAL)
    assert _cell(report, LOCAL)["attempts"][0]["outcome"] == "refused_before_work"


def test_an_incomplete_pass_with_resumptions_left_is_not_measurable_not_inferred(run: Run) -> None:
    run.ledger.append("START", {"unit": HOSTED.name, "attempt": 1, "files": {}})
    run.end(HOSTED.name, HOSTED.name, outcome="completed_with_failures",
            failures=[{"kind": "rate_limit", "level": 2, "stops_run": False}])
    report = run.report()
    assert "incomplete (last pass completed_with_failures: rate_limit)" in _reasons(report, HOSTED)
    assert _cell(report, HOSTED)["resumptions_used"] == 1


def test_exhausted_resumptions_are_reported_as_f10(run: Run) -> None:
    for attempt in (1, 2, 3):
        run.ledger.append("START", {"unit": HOSTED.name, "attempt": attempt, "files": {}})
        run.end(HOSTED.name, HOSTED.name, outcome="interrupted", attempt=attempt,
                failures=[{"kind": "process_crash", "level": 2, "stops_run": False}])
    report = run.report()
    assert "resumption budget exhausted (F10)" in _reasons(report, HOSTED)
    assert [a["attempt"] for a in _cell(report, HOSTED)["attempts"]] == [1, 2, 3]


def test_a_level_1_failure_is_named(run: Run) -> None:
    run.ledger.append("START", {"unit": LOCAL.name, "attempt": 1, "files": {}})
    run.end(LOCAL.name, LOCAL.name, outcome="refused_before_work",
            failures=[{"kind": "weight_mismatch", "level": 1, "stops_run": False}])
    assert "level 1 in cell:ROUTE:SLM_LOCAL_MINICPM:tuning: weight_mismatch" in _reasons(run.report(), LOCAL)


def test_a_run_stop_names_the_stopping_failure_and_keeps_earlier_verdicts(run: Run) -> None:
    run.complete(LOCAL)
    run.ledger.append("START", {"unit": HOSTED.name, "attempt": 1, "files": {}})
    run.end(HOSTED.name, HOSTED.name, outcome="failed",
            failures=[{"kind": "ceiling", "level": 1, "stops_run": True}])
    report = run.report()
    assert report["run_stop"] == "cell:ROUTE:LLM:held_out: ceiling"
    assert _cell(report, LOCAL)["verdict"] == "REPRODUCED"
    untouched = Cell("VERIFY", "LLM", "held_out", 71)
    assert _reasons(report, untouched) == "run stopped: cell:ROUTE:LLM:held_out: ceiling"


def test_the_completed_attempt_is_chosen_by_its_number(run: Run) -> None:
    def flip(fresh: list[dict[str, Any]]) -> None:
        for r in fresh:
            r["value"] = "__stale__"

    stale = run.paths.result(LOCAL.unit, 3)
    stale.parent.mkdir(parents=True, exist_ok=True)
    rec = [dict(r) for r in canonical_record(LOCAL.role, LOCAL.arm, LOCAL.split)]
    flip(rec)
    stale.write_text(json.dumps({"items": rec}), encoding="utf-8")
    run.complete(LOCAL, attempt=10)
    assert _cell(run.report(), LOCAL)["verdict"] == "REPRODUCED"
    entries = [{"kind": "START", "unit": "u", "attempt": 10}, {"kind": "START", "unit": "u", "attempt": 3}]
    assert [a["attempt"] for a in attempts(entries, "u")] == [3, 10]


# --------------------------------------------------------------------------- freshness


def test_a_raw_row_without_its_event_is_not_measurable(run: Run) -> None:
    run.complete(LOCAL, extra_raw=1)
    report = run.report()
    assert "resumed:false events" in _reasons(report, LOCAL)
    assert _cell(report, LOCAL)["measures"] is None                     # P-7: no measure for a blocked cell


def test_an_edited_result_file_is_an_integrity_failure_not_a_verdict(run: Run) -> None:
    """P-2: flipping a value in the result file after END would turn NOT_REPRODUCED into REPRODUCED."""
    run.complete(LOCAL)
    path = run.paths.result(LOCAL.unit, 1)
    body = json.loads(path.read_text(encoding="utf-8"))
    body["items"][0]["value"] = "__edited__"
    path.write_text(json.dumps(body), encoding="utf-8")
    report = run.report()
    assert _cell(report, LOCAL)["verdict"] == "NOT_MEASURABLE"
    assert "result file differs from the digest its END recorded" in _reasons(report, LOCAL)


def test_a_result_file_not_digested_by_end_is_not_trusted(run: Run) -> None:
    run.complete(LOCAL)
    lines = run.paths.ledger.read_text(encoding="utf-8").splitlines()
    run.paths.ledger.unlink()
    for line in lines:                                                   # rebuild the chain without the digest
        entry = json.loads(line)
        entry.pop("prev")
        kind = entry.pop("kind")
        if kind == "END":
            entry["files"] = {}
        run.ledger.append(kind, entry)
    assert "does not digest its result file" in _reasons(run.report(), LOCAL)


def test_a_local_pass_without_weight_verification_is_not_measurable(run: Run) -> None:
    run.complete(LOCAL, weights=False)
    assert "did not verify weights first" in _reasons(run.report(), LOCAL)


def test_a_recorded_run_file_that_is_missing_is_not_measurable(run: Run) -> None:
    run.complete(LOCAL)
    (run.paths.runs_dir / "route" / "slm_local_minicpm" / "tuning" / "run-1.jsonl").unlink()
    assert "recorded run file missing" in _reasons(run.report(), LOCAL)


# --------------------------------------------------------------------------- hosted REWRITE units


def _rewrite_units(run: Run, *, comparable: bool = True, close: bool = True, scored: int = 26) -> None:
    per_q = {r["item_id"]: {"hop_recall_at_10": 0.5}
             for r in canonical_record("REWRITE", "LLM", "held_out")[:scored]}
    for unit, extra in (("guard:open:LLM", {}),
                        ("preflight:LLM", {"preflight": {"comparable": comparable}}),
                        ("scoring:LLM", {"per_question": per_q}),
                        ("guard:close:LLM", {})):
        if unit == "scoring:LLM" and not comparable:
            break
        if unit == "guard:close:LLM" and not close:
            break
        run.ledger.append("START", {"unit": unit, "attempt": 1, "files": {}})
        if unit == "preflight:LLM" and not comparable:
            run.ledger.append("END", {"unit": unit, "charged_cell": HOSTED_RW.name, "outcome": "completed",
                                      "attempt": 1, "failures": [], "cell_not_measurable": True,
                                      "stops_run": False, **extra})
        else:
            run.end(unit, HOSTED_RW.name, **extra)


def test_a_non_comparable_preflight_makes_the_rewrite_cell_not_measurable(run: Run) -> None:
    _rewrite_units(run, comparable=False)
    run.complete(HOSTED_RW)
    report = run.report()
    assert "preflight:LLM: preflight not comparable" in _reasons(report, HOSTED_RW)
    assert report["preflight"]["LLM"]["comparable"] is False and _cell(report, HOSTED_RW)["measures"] is None


def test_a_rewrite_cell_needs_its_closing_guard(run: Run) -> None:
    _rewrite_units(run, close=False)
    run.complete(HOSTED_RW)
    assert "closing package guard: not run" in _reasons(run.report(), HOSTED_RW)


def test_a_scoring_pass_missing_questions_is_not_measurable(run: Run) -> None:
    _rewrite_units(run, scored=25)
    run.complete(HOSTED_RW)
    assert "does not hold every question" in _reasons(run.report(), HOSTED_RW)


def test_a_graph_identity_failure_blocks_every_arm_not_yet_scored(run: Run) -> None:
    """P-3: the failure in one arm's preflight makes NOT_MEASURABLE every hosted REWRITE cell whose preflight or
    scoring had not completed before it, including other arms."""
    qwen = Cell("REWRITE", "SLM_HOSTED_QWEN", "held_out", 26)
    run.ledger.append("START", {"unit": "preflight:LLM", "attempt": 1, "files": {}})
    run.end("preflight:LLM", HOSTED_RW.name, outcome="failed",
            failures=[{"kind": "graph_identity", "level": 1, "stops_run": False}])
    report = run.report()
    assert "graph identity failed in preflight:LLM" in _reasons(report, qwen)
    assert "graph identity failed in preflight:LLM" in _reasons(report, HOSTED_RW)


def test_a_bracketed_rewrite_cell_gets_a_tost_on_hop_recall(run: Run) -> None:
    _rewrite_units(run)
    run.complete(HOSTED_RW)
    cell = _cell(run.report(), HOSTED_RW)
    assert cell["verdict"] in ("REPRODUCED", "NOT_REPRODUCED") and "tost" in cell
    assert cell["agreement"] == 1.0


# --------------------------------------------------------------------------- integrity and accounting


def test_a_tampered_ledger_makes_every_pending_cell_not_measurable(run: Run) -> None:
    run.complete(LOCAL)
    run.anchor()
    lines = run.paths.ledger.read_bytes().split(b"\n")
    lines[0] = lines[0].replace(b'"attempt":1', b'"attempt":7')
    run.paths.ledger.write_bytes(b"\n".join(lines))
    report = assess(run.paths, run.anchors_file)
    assert report["ledger"]["integrity_problems"] and report["counts"]["NOT_MEASURABLE"] == 33
    assert _reasons(report, LOCAL).startswith("ledger integrity:")


def test_an_unanchored_last_end_is_an_integrity_problem(run: Run) -> None:
    run.complete(LOCAL)
    report = assess(run.paths, run.anchors_file)
    assert "is not anchored" in report["ledger"]["integrity_problems"][0]


def test_accounting_never_sums_aggregate_snapshots(run: Run) -> None:
    run.complete(LOCAL, hours=0.25)
    run.complete(HOSTED, totals_extra={"aggregate_after_unit": {"local_cpu_wall_hours": 99.0}})
    acct = run.report()["accounting"]
    assert acct["local_cpu_wall_hours"] == pytest.approx(0.25)
    assert acct["observed_tokens"] == 0 and acct["bounded_unknown_tokens"] == 0
    assert acct["ceilings"]["local_cpu_wall_hours"] == 15.42
