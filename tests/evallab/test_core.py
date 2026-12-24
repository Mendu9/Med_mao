"""L90: Lab core components - datasets, benchmark registry, metrics, comparison, Pareto, EXP-1,
promotion proposals, regression history, RE-1 writer, runner - with non-vacuity and mutation controls."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import pytest

from mao.eval import comparison as eval_comparison
from mao.evallab import compare, experiment, history, metrics, pareto, promotion, runs
from mao.evallab.canonical import SourcePin, SourceTamperedError, git_blob_id, pin_source, read_pinned
from mao.evallab.datasets import DatasetError, DatasetRecord, DatasetRegistry
from mao.evallab.identity import PROMOTED_PACKAGE
from mao.evallab.registry import BenchmarkEntry, BenchmarkRegistry, BenchmarkRegistryError
from mao.evallab.runner import Runner

HEX40 = "a" * 40
HEX64 = "b" * 64
DATASET = f"dataset:toy@1.0.0#{HEX64}"
RUN = "run:" + "c" * 32


# --------------------------------------------------------------------------- canonical / pins


def test_pin_is_line_ending_free_and_matches_git_blob(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"x\r\ny\r\n")
    (tmp_path / "b.txt").write_bytes(b"x\ny\n")
    a, b = pin_source("a.txt", tmp_path), pin_source("b.txt", tmp_path)
    assert a.sha256 == b.sha256 and a.git_blob == b.git_blob == git_blob_id(b"x\ny\n")


def test_pin_matches_git_for_a_tracked_file() -> None:
    import subprocess

    from mao.evallab.canonical import REPO_ROOT

    pin = pin_source("reports/w7/promotion/retrieval_decision_matrix.json")
    blob = subprocess.run(["git", "rev-parse", "e653825:reports/w7/promotion/retrieval_decision_matrix.json"],
                          cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    assert pin.git_blob == blob


def test_tampered_source_is_refused(tmp_path: Path) -> None:
    (tmp_path / "s.json").write_text('{"v": 1}', encoding="utf-8")
    pin = pin_source("s.json", tmp_path)
    assert read_pinned(pin, tmp_path) == b'{"v": 1}'
    (tmp_path / "s.json").write_text('{"v": 2}', encoding="utf-8")
    with pytest.raises(SourceTamperedError):
        read_pinned(pin, tmp_path)
    forged = SourcePin(pin.path, "0" * 64, pin.git_blob, pin.size)
    with pytest.raises(SourceTamperedError):
        read_pinned(forged, tmp_path)


# --------------------------------------------------------------------------- datasets / registry


def _dataset(sha: str = HEX64, version: str = "1.0.0") -> DatasetRecord:
    return DatasetRecord(dataset_id="toy", version=version, sha256=sha, kind="evaluation", digest_rule="toy rule",
                         provenance="unit test", licence="n/a (synthetic)",
                         sources=(SourcePin("x.json", HEX64, "d" * 40, 1),), splits={"tuning": 1, "held_out": 1})


def test_dataset_versions_are_immutable() -> None:
    reg = DatasetRegistry([_dataset()])
    assert reg.get(DATASET + "/held_out").dataset_id == "toy"
    with pytest.raises(DatasetError):
        reg.register(_dataset(sha="e" * 64))
    reg.register(_dataset(sha="e" * 64, version="1.1.0"))
    with pytest.raises(DatasetError):
        reg.get(DATASET + "/nosuchsplit")
    record = _dataset()
    assert DatasetRecord.from_dict(record.as_dict()) == record
    tampered = record.as_dict() | {"sha256": "f" * 64}
    with pytest.raises(DatasetError):
        DatasetRecord.from_dict(tampered)


def test_dataset_record_requires_provenance_and_sources() -> None:
    with pytest.raises(DatasetError):
        DatasetRecord("toy", "1.0.0", HEX64, "evaluation", "rule", "", "lic", (SourcePin("x", HEX64, "d" * 40, 1),))
    with pytest.raises(DatasetError):
        DatasetRecord("toy", "1.0.0", HEX64, "evaluation", "rule", "prov", "lic", ())


def test_benchmark_registry_fingerprints_the_entry() -> None:
    entry = BenchmarkEntry("toy-bench", DATASET, "hop", ("hop.ndcg_at_10",), "held_out", "w7s1-metrics", ("retrieval",))
    reg = BenchmarkRegistry([entry])
    ident = entry.identity()
    assert reg.get(ident) is entry
    changed = BenchmarkEntry("toy-bench", DATASET, "hop", ("hop.ndcg_at_10", "hop.mrr_at_10"), "held_out",
                             "w7s1-metrics", ("retrieval",))
    with pytest.raises(BenchmarkRegistryError):
        reg.register(changed)
    with pytest.raises(BenchmarkRegistryError):
        BenchmarkRegistry([BenchmarkEntry("x", DATASET, "hop", ("c5.ndcg_at_10",), "held_out", "p", ())])


# --------------------------------------------------------------------------- metrics


def test_metric_registry_reuses_mao_eval() -> None:
    reg = metrics.default_registry()
    assert reg.get("c5.ndcg_at_10").implementation == "mao.eval.benchmark_metrics.ndcg_at_k"
    assert all(reg.get(n).implementation.startswith("mao.eval.") for n in reg.names("c5"))
    with pytest.raises(metrics.MetricRegistryError):
        reg.register(reg.get("c5.ndcg_at_10"))


def test_hop_metrics_hand_example() -> None:
    hops = [{"D1"}, {"D2", "D3"}]
    m = metrics.hop_metrics(["X", "D1", "Y", "Y2", "Y3", "D3"], hops, gold={"D1", "D2"})
    assert m["hop_recall_at_5"] == 0.5 and m["hop_recall_at_10"] == 1.0
    assert m["multihop_success_at_5"] == 0.0 and m["multihop_success_at_10"] == 1.0
    assert m["mrr_at_10"] == 0.5
    assert m["recall_at_10"] == pytest.approx(2 / 3)
    perfect = metrics.hop_metrics(["D1", "D2", "D3"], hops, gold={"D1", "D2"})
    assert perfect["ndcg_at_10"] == pytest.approx(1.0)


def test_wilson_and_rate() -> None:
    low, high = metrics.wilson(0, 22)
    assert low == pytest.approx(0.0, abs=1e-12) and 0.14 < high < 0.16
    assert metrics.wilson(0, 0) == (0.0, 1.0)
    assert metrics.rate(1, 22)["rate"] == 0.0455
    with pytest.raises(metrics.MetricRegistryError):
        metrics.wilson(3, 2)


def _toy_questions(n: int = 40, n_docs: int = 200, seed: int = 7) -> tuple[list[dict], list[str]]:
    rng = random.Random(seed)
    docs = [f"D{i:03d}" for i in range(n_docs)]
    qs = []
    for i in range(n):
        gold = rng.sample(docs, 2)
        qs.append({"question_id": f"Q{i:02d}", "hops": [{gold[0]}, {gold[1]}], "gold": set(gold),
                   "split": "held_out" if i % 2 else "tuning"})
    return qs, docs


def test_constant_arm_scores_as_chance() -> None:
    """Non-vacuity: an arm that returns the same list for every question scores like a random arm,
    and far below an oracle; the metric cannot be satisfied by an uninformative arm."""
    qs, docs = _toy_questions()
    constant = docs[:10]
    const = [metrics.hop_metrics(constant, q["hops"], q["gold"])["hop_recall_at_10"] for q in qs]
    rng = random.Random(1)
    rand = [metrics.hop_metrics(rng.sample(docs, 10), q["hops"], q["gold"])["hop_recall_at_10"] for q in qs]
    oracle = [metrics.hop_metrics(sorted(q["gold"]), q["hops"], q["gold"])["hop_recall_at_10"] for q in qs]
    chance = 10 / len(docs)
    assert abs(sum(const) / len(const) - chance) < 0.06
    assert abs(sum(rand) / len(rand) - chance) < 0.06
    assert sum(oracle) / len(oracle) == 1.0


# --------------------------------------------------------------------------- comparison


def _rows(values: dict[str, float], metric: str = "m") -> dict[str, dict[str, float]]:
    return {q: {metric: v} for q, v in values.items()}


def test_comparison_reuses_mao_eval_semantics() -> None:
    qids = [f"q{i}" for i in range(30)]
    base = _rows({q: 0.2 for q in qids})
    better = _rows({q: 0.6 for q in qids})
    same = _rows({q: 0.2 for q in qids})
    d = compare.paired_delta(base, better, "m", qids, "held_out")
    assert isinstance(d, eval_comparison.MetricDelta)
    assert d.verdict == eval_comparison.BETTER and d.mean_delta == pytest.approx(0.4)
    assert compare.paired_delta(base, same, "m", qids, "held_out").verdict == eval_comparison.INCONCLUSIVE
    assert compare.paired_delta(better, base, "m", qids, "held_out").verdict == eval_comparison.WORSE
    with pytest.raises(eval_comparison.ComparisonError):
        compare.paired_delta(base, _rows({"q0": 1.0}), "m", qids, "held_out")


def test_constant_arm_is_not_better_than_a_real_arm() -> None:
    qs, docs = _toy_questions()
    ids = [q["question_id"] for q in qs]
    real = {q["question_id"]: metrics.hop_metrics(sorted(q["gold"]) + docs[:8], q["hops"], q["gold"]) for q in qs}
    const = {q["question_id"]: metrics.hop_metrics(docs[:10], q["hops"], q["gold"]) for q in qs}
    deltas = compare.compare_arms(real, const, ["hop_recall_at_10"], {"held_out": ids})
    assert compare.summary_verdict(deltas, ["hop_recall_at_10"]) == eval_comparison.WORSE


def test_summary_verdict_worse_dominates() -> None:
    mk = lambda metric, lo, hi: eval_comparison.MetricDelta(metric, "held_out", 10, 0, 0, 0, lo, hi, 0, 0, 0)  # noqa: E731
    assert compare.summary_verdict([mk("a", 0.1, 0.2), mk("b", -0.2, -0.1)], ["a", "b"]) == "worse"
    assert compare.summary_verdict([mk("a", 0.1, 0.2), mk("b", -0.1, 0.1)], ["a", "b"]) == "better"
    assert compare.summary_verdict([mk("a", 0.1, 0.2)], ["b"]) == "inconclusive"


# --------------------------------------------------------------------------- Pareto


def test_pareto_front_is_deterministic() -> None:
    objs = (pareto.Objective("ndcg", "higher"), pareto.Objective("p50_s", "lower"))
    points = {"A": {"ndcg": 0.5, "p50_s": 0.8}, "B": {"ndcg": 0.7, "p50_s": 200.0},
              "C": {"ndcg": 0.45, "p50_s": 0.9}, "D": {"ndcg": 0.7, "p50_s": 3.0}}
    out = pareto.pareto(points, objs)
    assert out["front"] == ["A", "D"]
    assert out["dominated_by"]["B"] == ["D"] and out["dominated_by"]["C"] == ["A"]
    shuffled = dict(reversed(list(points.items())))
    assert pareto.pareto(shuffled, objs) == out
    with pytest.raises(pareto.ParetoError):
        pareto.pareto({"A": {"ndcg": 0.5}}, objs)


# --------------------------------------------------------------------------- EXP-1


def _record(**over: object) -> dict:
    base = {
        "schema": experiment.EXPERIMENT_SCHEMA, "origin": "native", "experiment_id": "exp:retrieval/toy@1",
        "arena": "retrieval", "question": "does X beat A?", "dataset": DATASET + "/held_out",
        "candidates": [PROMOTED_PACKAGE, "component:reranker/toy@1.0.0#0123456789ab"],
        "manifests": {"package": PROMOTED_PACKAGE, "combined": "c" * 64}, "code_sha": HEX40,
        "environment": {"device": "cpu", "omp_num_threads": "4", "torch_num_threads": 4, "python": "3.10.0",
                        "platform": "win32", "host_class": "win-cpu-12c"},
        "metrics": {"A": {"held_out": {"ndcg_at_10": {"mean": 0.5, "ci95": [0.4, 0.6], "n": 30}}}},
        "latency_resources_cost": {"status": "DEFERRED_TO_JOIN_MEASUREMENT_WINDOW"},
        "decision": "REJECT", "rationale": "rule not met", "limitations": ["small n"],
        "residual_destination": "P2-14 follow-up", "run_refs": [RUN], "selection_rule_declared_at": HEX40,
    }
    base.update(over)
    return base


def test_valid_record_passes() -> None:
    assert experiment.problems(_record()) == []


@pytest.mark.parametrize("field", experiment.REQUIRED)
def test_missing_required_field_is_refused(field: str) -> None:
    rec = _record()
    del rec[field]
    with pytest.raises(experiment.ExperimentError):
        experiment.validate(rec)


@pytest.mark.parametrize("over", [
    {"dataset": "dataset:toy@1.0.0"},  # floating
    {"dataset": DATASET},  # no split
    {"candidates": ["mao-retrieval"]},  # not IDENT-1
    {"code_sha": "abc"},
    {"environment": {"device": "cpu"}},
    {"metrics": {"A": {"held_out": {"ndcg_at_10": 0.5}}}},  # no uncertainty
    {"decision": "PROMOTE-PROPOSED"},
    {"limitations": []},
    {"run_refs": ["run:xyz"]},
    {"selection_rule_declared_at": "yesterday"},
    {"arena": "reranking"},  # arena mismatch with experiment_id
    {"code_sha": experiment.NOT_IN_SOURCE},  # a native record cannot mark a field absent
])
def test_malformed_record_is_refused(over: dict) -> None:
    assert experiment.problems(_record(**over))


def _promotion_block(**over: object) -> dict:
    block = {"state": "PROPOSED", "candidate": "component:reranker/toy@1.0.0#0123456789ab",
             "held_out_evidence": [{"metric": "ndcg_at_10", "split": "held_out", "verdict": "better"}],
             "pareto": {"front": ["component:reranker/toy@1.0.0#0123456789ab"]}, "rollback": PROMOTED_PACKAGE,
             "trust_safety_regression_green": True, "replicated": True}
    block.update(over)
    return block


def test_promote_requires_the_promotion_rules() -> None:
    assert experiment.problems(_record(decision="PROMOTE", promotion=_promotion_block())) == []
    assert experiment.problems(_record(decision="PROMOTE"))  # no block at all
    for over in ({"state": "APPLIED"}, {"held_out_evidence": []},
                 {"held_out_evidence": [{"metric": "x", "split": "held_out", "verdict": "inconclusive"}]},
                 {"held_out_evidence": [{"metric": "x", "split": "held_out", "verdict": "better"},
                                        {"metric": "y", "split": "held_out", "verdict": "worse"}]},
                 {"held_out_evidence": [{"metric": "x", "split": "tuning", "verdict": "better"}]},
                 {"pareto": {"front": []}}, {"pareto": {"front": ["someone-else"]}}, {"rollback": None},
                 {"trust_safety_regression_green": False}, {"replicated": False}):
        assert experiment.problems(_record(decision="PROMOTE", promotion=_promotion_block(**over))), over


def test_imported_record_may_mark_absent_fields_but_must_be_pinned() -> None:
    rec = _record(origin="import", code_sha=experiment.NOT_IN_SOURCE, environment=experiment.NOT_IN_SOURCE,
                  run_refs=experiment.NOT_IN_SOURCE, selection_rule_declared_at=experiment.NOT_IN_SOURCE,
                  candidates=["mao-retrieval@1.0.0 (verbatim label)"],
                  metrics={"A": {"held_out": {"ndcg_at_10": 0.5}}})
    assert experiment.problems(rec) == ["an imported record must carry its pinned sources"]
    rec["sources"] = [{"path": "x", "sha256": HEX64, "git_blob": HEX40, "size": 1}]
    assert experiment.problems(rec) == []
    assert experiment.problems(dict(rec, decision=experiment.NOT_IN_SOURCE))
    assert experiment.problems(dict(rec, rationale=experiment.NOT_IN_SOURCE))


# --------------------------------------------------------------------------- promotion proposals


def _evidence() -> dict[str, str]:
    return {r: f"evidence for {r}" for r, _ in promotion.PROMOTION_RULES}


def test_proposal_needs_every_rule_and_has_no_apply() -> None:
    kwargs = {"record_id": "decision:w9/toy", "experiment_id": "exp:retrieval/toy@1", "arena": "retrieval",
              "role": "retrieval-package", "candidate": "component:package/mao-retrieval@1.1.0#0123456789ab",
              "incumbent": PROMOTED_PACKAGE, "rationale": "held-out BETTER"}
    prop = promotion.build_proposal(evidence=_evidence(), **kwargs)
    stored = prop.as_dict()
    assert stored["state"] == "PROPOSED" and stored["rollback"] == PROMOTED_PACKAGE
    assert promotion.check_stored(stored) == []
    assert not hasattr(promotion, "apply") and not hasattr(prop, "apply")
    ev = _evidence()
    del ev["rollback_path"]
    with pytest.raises(promotion.PromotionError):
        promotion.build_proposal(evidence=ev, **kwargs)
    assert promotion.check_stored(dict(stored, state="APPLIED"))
    suff = promotion.build_proposal(evidence=_evidence(), **dict(kwargs, arena="sufficiency"))
    assert suff.escalation and "owner decision" in suff.escalation


# --------------------------------------------------------------------------- history


def test_history_orders_and_detects_regressions_within_one_benchmark() -> None:
    src = {"path": "x", "sha256": HEX64}
    pts = [history.HistoryPoint("retrieval", "W7", "P1", "b1", "ndcg", 0.7, src, "/a"),
           history.HistoryPoint("retrieval", "baseline", "P0", "b1", "ndcg", 0.8, src, "/a"),
           history.HistoryPoint("retrieval", "W7-S1", "P1", "b2", "ndcg", 0.5, src, "/a")]
    assert [p.stage for p in history.ordered(pts)] == ["baseline", "W7", "W7-S1"]
    regs = history.regressions(pts)
    assert len(regs) == 1 and regs[0]["from"] == "baseline" and regs[0]["benchmark"] == "b1"
    with pytest.raises(history.HistoryError):
        history.HistoryPoint("retrieval", "W11", "P", "b", "m", 0.0, src, "/a")
    with pytest.raises(history.HistoryError):
        history.HistoryPoint("retrieval", "W7", "P", "b", "m", 0.0, {"path": "x"}, "/a")
    assert history.resolve_pointer({"a": [{"b/c": 3}]}, "/a/0/b~1c") == 3


# --------------------------------------------------------------------------- RE-1 writer / runner


def _writer(tmp_path: Path, **over: object) -> runs.RunWriter:
    kwargs: dict = {"kind": "evaluation", "workflow": "retrieval_eval", "git_sha": HEX40, "dirty": False,
                    "identities": {"package": PROMOTED_PACKAGE, "dataset": DATASET},
                    "environment_block": runs.environment()}
    kwargs.update(over)
    return runs.RunWriter(tmp_path / "r.jsonl", **kwargs)


def test_run_writer_conforms_and_refuses_free_text(tmp_path: Path) -> None:
    w = _writer(tmp_path)
    w.event("retrieval.completed", {"question_id": "AB-AB1-01", "retriever_id": "A", "n_results": 2,
                                    "results": runs.ranked_results(["PMC1", "PMC2"], [0.9, 0.5])})
    with pytest.raises(runs.ContentRuleError):
        w.event("retrieval.completed", {"query": "what is the dose of donepezil?"})
    with pytest.raises(runs.ContentRuleError):
        w.event("evidence.selected", {"passages": [{"text": "free text passage here."}]})
    with pytest.raises(runs.RunFileError):
        w.event("answer.ready", {})
    ref = w.complete()
    header, events = runs.read_run(tmp_path / "r.jsonl")
    assert header["schema"] == runs.RE1_SCHEMA and ref == f"run:{header['run_id']}"
    assert [e["seq"] for e in events] == [1, 2, 3]
    assert events[-1]["attrs"]["timing_valid"] is False
    lines = (tmp_path / "r.jsonl").read_text(encoding="utf-8").splitlines()
    assert all(line == json.dumps(json.loads(line), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
               for line in lines)
    with pytest.raises(runs.RunFileError):
        _writer(tmp_path)  # append-only: never overwritten


def test_run_writer_refuses_bad_headers(tmp_path: Path) -> None:
    with pytest.raises(runs.RunFileError):
        _writer(tmp_path, identities={"package": "mao-retrieval"})
    with pytest.raises(runs.RunFileError):
        _writer(tmp_path, kind="adhoc")
    with pytest.raises(runs.RunFileError):
        _writer(tmp_path, environment_block={"device": "cpu"})


def test_read_run_detects_a_gap(tmp_path: Path) -> None:
    w = _writer(tmp_path)
    w.complete()
    lines = (tmp_path / "r.jsonl").read_text(encoding="utf-8").splitlines()
    (tmp_path / "gap.jsonl").write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    with pytest.raises(runs.RunFileError):
        runs.read_run(tmp_path / "gap.jsonl")


def test_runner_scores_and_records(tmp_path: Path) -> None:
    qs, docs = _toy_questions(6)
    runner = Runner(tmp_path, git=(HEX40, False))
    result = runner.evaluate(
        experiment_id="exp:retrieval/toy@1", arm_label="oracle",
        arm=lambda q: (sorted(q["gold"]), [1.0, 0.5]),
        scorer=lambda docs_, q: metrics.hop_metrics(docs_, q["hops"], q["gold"]),
        questions=qs, identities={"package": PROMOTED_PACKAGE})
    assert all(m["multihop_success_at_10"] == 1.0 for m in result.per_question.values())
    files = list(tmp_path.glob("*.jsonl"))
    header, events = runs.read_run(files[0])
    assert result.run_ref == f"run:{header['run_id']}"
    assert header["experiment_id"] == "exp:retrieval/toy@1"
    assert sum(e["type"] == "retrieval.completed" for e in events) == 6
    assert "question" not in json.dumps(events).replace("question_id", "")


def test_records_are_copied_not_shared() -> None:
    rec = _record()
    before = copy.deepcopy(rec)
    experiment.problems(rec)
    assert rec == before
